import asyncio
import csv
import json
import os
import time
import cv2
import numpy as np
import websockets

from floorplan_mapper import FloorplanMapper
from rssi_heatmap import WifiHeatmapOptimizer
from path_planner import ShortestPathPlanner

PC_HOST = "0.0.0.0"
PC_PORT = 8765
PICAR_WS_URI = "ws://192.168.10.2:8766"  # Replace with your PiCar-X IP
WINDOW_NAME = "Overhead Floorplan Feed"

ROOM_WIDTH_M = 3.0
ROOM_HEIGHT_M = 2.8
HEATMAP_LOG_CSV = "heatmap_log.csv"


class HostOrchestrator:
    def __init__(self, heatmap_log_path: str = HEATMAP_LOG_CSV):
        self.mapper = FloorplanMapper(ROOM_WIDTH_M, ROOM_HEIGHT_M, grid_res_m=0.10)
        self.optimizer = WifiHeatmapOptimizer(self.mapper, idw_power=2.0)
        self.planner = ShortestPathPlanner(self.mapper)

        self.latest_frame = None
        self.latest_poses = {}
        self.latest_rssi = {}
        self.last_rssi_time = 0.0
        self.phase = "idle"  # "idle" | "surveying" | "navigating_to_optimal" | "completed"
        self.survey_waypoints = []
        self.active_path = []
        self.top_placements = []
        self.optimal_spot = None
        self.dwell_until = 0.0
        self.picar_ws = None
        self.should_terminate = False
        self.heatmap_log_path = heatmap_log_path

        os.makedirs("snapshots", exist_ok=True)
        self._reset_heatmap_csv()

    @property
    def survey_active(self) -> bool:
        return self.phase in ("surveying", "navigating_to_optimal")

    def _on_mouse_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.mapper.clicked_corners_px) < 4:
            self.mapper.clicked_corners_px.append((float(x), float(y)))
            print(f"Corner {len(self.mapper.clicked_corners_px)}/4 set at ({x}, {y})")
            if len(self.mapper.clicked_corners_px) == 4 and self.latest_frame is not None:
                ok = self.mapper.calibrate_homography(self.latest_frame)
                print(f"Floorplan calibration: {'SUCCESS' if ok else 'FAILED'}")

    def _reset_heatmap_csv(self):
        parent = os.path.dirname(self.heatmap_log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.heatmap_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "phase", "x_m", "y_m", "zone", "rssi_dbm"])

    def _record_measurement(self, x_m: float, y_m: float, rssi_dict: dict):
        if not rssi_dict:
            return
        sample = dict(rssi_dict)
        self.optimizer.add_measurement(x_m, y_m, sample)
        ts = round(time.time(), 3)
        with open(self.heatmap_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for zone, dbm in sorted(sample.items()):
                writer.writerow([ts, self.phase, round(float(x_m), 3), round(float(y_m), 3), zone, dbm])
            f.flush()

    def _ingest_rssi(self, rssi_dict: dict):
        if not rssi_dict:
            return
        self.latest_rssi.update(rssi_dict)
        self.last_rssi_time = time.time()
        if "pi_car_1" in self.latest_poses:
            x_m, y_m, _ = self.latest_poses["pi_car_1"]
            self._record_measurement(x_m, y_m, self.latest_rssi)

    async def _start_survey(self):
        self._reset_heatmap_csv()
        self.survey_waypoints = self.planner.generate_survey_waypoints(spacing_m=0.60)
        self.active_path = []
        self.top_placements = []
        self.optimal_spot = None
        self.dwell_until = 0.0
        self.phase = "surveying"
        await self.send_picar({"type": "set_mode", "mode": "auto"})
        print(f"Survey started with {len(self.survey_waypoints)} grid points (tracing to {self.heatmap_log_path})")

    async def _stop_and_terminate(self, reason: str):
        self.phase = "completed"
        self.active_path = []
        await self.send_picar({"type": "emergency_stop"})
        await self.send_picar({"type": "set_mode", "mode": "manual"})
        if self.latest_frame is not None:
            fname = f"snapshots/optimal_result_{int(time.time())}.jpg"
            cv2.imwrite(fname, self.latest_frame)
            print(f"Saved final frame to {fname}")
        print(reason)
        self.should_terminate = True

    async def _begin_drive_to_optimal(self, pose: tuple[float, float, float]):
        self.top_placements = self.optimizer.rank_top_locations(top_k=3)

        if not self.top_placements:
            await self._stop_and_terminate("No RSSI samples collected; stopping rover and terminating.")
            return

        chosen_spot = None
        chosen_path = []
        for candidate in self.top_placements:
            path = self.planner.astar_meters((pose[0], pose[1]), (candidate["x_m"], candidate["y_m"]))
            if path:
                chosen_spot = candidate
                chosen_path = path
                break

        if chosen_spot is None or not chosen_path:
            await self._stop_and_terminate("Optimal location unreachable via A*; stopping rover and terminating.")
            return

        self.optimal_spot = chosen_spot
        self.active_path = chosen_path
        self.phase = "navigating_to_optimal"
        print(f"Best router location confirmed: ({chosen_spot['x_m']}, {chosen_spot['y_m']})")

        if self.picar_ws is None:
            await self._stop_and_terminate(
                "PiCar WebSocket is not connected; cannot auto-drive to optimal spot. Terminating."
            )

    async def connect_picar(self):
        """Maintains outgoing WebSocket link to PiCar-X (:8766) for autonomous navigation."""
        while not self.should_terminate:
            try:
                async with websockets.connect(PICAR_WS_URI) as ws:
                    self.picar_ws = ws
                    print(f"Connected to PiCar-X at {PICAR_WS_URI}")
                    async for msg in ws:
                        if self.should_terminate:
                            break
                        data = json.loads(msg)

                        if data.get("rssi_dbm"):
                            self._ingest_rssi(data["rssi_dbm"])

                        reached_target = data.get("reached_target")
                        if data.get("waypoint_reached") and reached_target and self.active_path:
                            tx, ty = self.active_path[0]
                            if np.hypot(reached_target[0] - tx, reached_target[1] - ty) < 1e-3:
                                self.active_path.pop(0)
                                if not self.active_path and self.phase == "surveying" and self.survey_waypoints:
                                    self.survey_waypoints.pop(0)
                                    self.dwell_until = time.time() + 2.5
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"PiCar-X disconnected ({e}) — retrying in 2s...")
                self.picar_ws = None
                if not self.should_terminate:
                    await asyncio.sleep(2.0)

    async def send_picar(self, payload: dict):
        if self.picar_ws is not None:
            try:
                await self.picar_ws.send(json.dumps(payload))
            except Exception:
                self.picar_ws = None

    async def android_handler(self, websocket):
        """Handles incoming binary JPEG frames and JSON control/RSSI packets on :8765."""
        print("Android client connected to Host PC")
        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    arr = np.frombuffer(message, np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        self.latest_frame = frame
                        self.latest_poses = self.mapper.get_rover_poses(frame)
                    continue

                data = json.loads(message)
                action = data.get("action") or data.get("type")

                if action == "calibrate_floorplan" and self.latest_frame is not None:
                    ok = self.mapper.calibrate_homography(self.latest_frame)
                    print(f"Floorplan calibration: {'SUCCESS' if ok else 'FAILED (click 4 corners first)'}")

                elif action == "floorplan_snapshot" and self.latest_frame is not None:
                    fname = f"snapshots/floorplan_{int(time.time())}.jpg"
                    cv2.imwrite(fname, self.latest_frame)
                    print(f"Saved {fname}")

                elif action == "start_survey":
                    await self._start_survey()

                elif action == "pause_survey":
                    self.phase = "idle"
                    await self.send_picar({"type": "set_mode", "mode": "manual"})
                    print("Survey paused")

                elif action == "emergency_stop":
                    self.phase = "idle"
                    self.active_path = []
                    await self.send_picar({"type": "emergency_stop"})
                    print("EMERGENCY STOP triggered")

                elif "rssi_dbm" in data:
                    self._ingest_rssi(data["rssi_dbm"])

        except websockets.ConnectionClosed:
            print("Android client disconnected")

    async def step_navigation_tick(self):
        """Advances one survey/navigation state tick and streams nav_update to PiCar-X."""
        pose = self.latest_poses.get("pi_car_1")

        if self.phase == "surveying" and pose is not None:
            if time.time() < self.dwell_until:
                if self.latest_rssi and (time.time() - self.last_rssi_time < 3.0):
                    self._record_measurement(pose[0], pose[1], self.latest_rssi)
            elif not self.active_path and self.survey_waypoints:
                path = self.planner.astar_meters((pose[0], pose[1]), self.survey_waypoints[0])
                if path:
                    self.active_path = path
                else:
                    skipped = self.survey_waypoints.pop(0)
                    print(f"Skipping unreachable waypoint: {skipped}")
            elif not self.survey_waypoints and not self.active_path:
                await self._begin_drive_to_optimal(pose)

        elif self.phase == "navigating_to_optimal":
            if not self.active_path:
                coords = (
                    f"({self.optimal_spot['x_m']}, {self.optimal_spot['y_m']})"
                    if self.optimal_spot
                    else "(unknown)"
                )
                await self._stop_and_terminate(
                    f"Best router position confirmed at {coords}. Rover stopped. Terminating."
                )
                return

        target = (
            self.active_path[0]
            if (self.survey_active and self.active_path and time.time() >= self.dwell_until)
            else None
        )
        await self.send_picar({
            "type": "nav_update",
            "pose": list(pose) if pose else None,
            "target": list(target) if target else None,
        })

    async def navigation_and_ui_loop(self):
        """Plans A* paths, streams poses to PiCar-X, and renders live floorplan/results."""
        window_ready = False

        while not self.should_terminate:
            await self.step_navigation_tick()
            if self.should_terminate:
                break

            pose = self.latest_poses.get("pi_car_1")
            if self.latest_frame is not None:
                if not window_ready:
                    cv2.namedWindow(WINDOW_NAME)
                    cv2.setMouseCallback(WINDOW_NAME, self._on_mouse_click)
                    window_ready = True

                vis = self.latest_frame.copy()
                for idx, (cx, cy) in enumerate(self.mapper.clicked_corners_px):
                    cv2.circle(vis, (int(cx), int(cy)), 6, (0, 0, 255), -1)
                    cv2.putText(vis, f"C{idx}", (int(cx) + 8, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                status = (
                    f"Phase={self.phase} | H_OK={self.mapper.H is not None} | "
                    f"Pose={tuple(round(v, 2) for v in pose) if pose else None} | "
                    f"Samples={len(self.optimizer.samples)}"
                )
                cv2.putText(vis, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                cv2.imshow(WINDOW_NAME, vis)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    self.should_terminate = True
                    break
                elif key == ord("r"):
                    self.mapper.clicked_corners_px.clear()
                    self.mapper.H = None
                    print("Corners reset — click 4 corners again.")
                elif key == ord("g"):
                    await self._start_survey()
                elif key == ord(" "):
                    self.phase = "idle"
                    self.active_path = []
                    await self.send_picar({"type": "emergency_stop"})
                elif key == ord("w"):
                    await self.send_picar({"type": "forward"})
                elif key == ord("s"):
                    await self.send_picar({"type": "backward"})
                elif key == ord("a"):
                    await self.send_picar({"type": "left"})
                elif key == ord("d"):
                    await self.send_picar({"type": "right"})
                elif key == ord("c"):
                    await self.send_picar({"type": "center"})

            await asyncio.sleep(0.05)

        if window_ready:
            cv2.destroyAllWindows()

    async def run(self):
        async with websockets.serve(self.android_handler, PC_HOST, PC_PORT, max_size=2**22):
            print(f"Host PC WebSocket server listening on ws://{PC_HOST}:{PC_PORT}")
            picar_task = asyncio.create_task(self.connect_picar())
            try:
                await self.navigation_and_ui_loop()
            finally:
                self.should_terminate = True
                picar_task.cancel()
                await asyncio.gather(picar_task, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(HostOrchestrator().run())
