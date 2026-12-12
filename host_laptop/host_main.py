import asyncio
import csv
import json
import os
import time
from pathlib import Path
import cv2
import numpy as np
import websockets

from floorplan_mapper import FloorplanMapper
from rssi_heatmap import WifiHeatmapOptimizer
from path_planner import ShortestPathPlanner
from plot_heatmap import generate_post_run_heatmap

PC_HOST = "0.0.0.0"
PC_PORT = 8765
PICAR_WS_URI = "ws://192.168.10.2:8766"  # Replace with your PiCar-X IP
WINDOW_NAME = "Overhead Floorplan Feed"

ROOM_WIDTH_M = 3.0
ROOM_HEIGHT_M = 2.8
HEATMAP_LOG_CSV = "heatmap_log.csv"


class HostOrchestrator:
    def __init__(self, heatmap_log_path: str = HEATMAP_LOG_CSV, show_heatmap_on_exit: bool = True):
        self.mapper = FloorplanMapper(ROOM_WIDTH_M, ROOM_HEIGHT_M, grid_res_m=0.10)
        self.optimizer = WifiHeatmapOptimizer(self.mapper, idw_power=2.0)
        self.planner = ShortestPathPlanner(self.mapper)
        self.show_heatmap_on_exit = show_heatmap_on_exit
        self.last_heatmap_path = None

        self.latest_frame = None
        self.latest_poses = {}
        self.latest_rssi = {}
        self.latest_ultrasonic_cm = None
        self.latest_drive_dir = 0
        self.last_rssi_time = 0.0
        self.in_boundary = None
        self.phase = "idle"  # "idle" | "surveying" | "paused" | "navigating_to_optimal" | "completed"
        self.paused_from_phase = None
        self.survey_waypoints = []
        self.active_path = []
        self.top_placements = []
        self.optimal_spot = None
        self.dwell_until = 0.0
        self.waypoint_started_at = 0.0
        self.waypoint_timeout_s = 30.0
        self.picar_ws = None
        self.should_terminate = False
        self.heatmap_log_path = heatmap_log_path
        self._sample_seq = 0
        self._cached_feasibility = None

        os.makedirs("snapshots", exist_ok=True)
        self._reset_heatmap_csv()

    @property
    def survey_active(self) -> bool:
        return self.phase in ("surveying", "navigating_to_optimal")

    def _on_mouse_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(self.mapper.clicked_corners_px) < 4:
            self.mapper.clicked_corners_px.append((float(x), float(y)))
            print(f"Corner {len(self.mapper.clicked_corners_px)}/4 set at ({x}, {y})")
            if len(self.mapper.clicked_corners_px) == 4 and self.latest_frame is not None:
                ok = self.mapper.calibrate_homography(self.latest_frame)
                print(
                    f"Floorplan calibration: {'SUCCESS — now click point 5 on the car!' if ok else 'FAILED'}"
                )
        elif not self.mapper.car_hint_set:
            self.mapper.set_car_hint((float(x), float(y)), self.latest_frame)
            print(f"5/5 Car hint set at ({x}, {y}) — local tracking active!")

    def _reset_heatmap_csv(self):
        parent = os.path.dirname(self.heatmap_log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._sample_seq = 0
        self._cached_feasibility = None
        with open(self.heatmap_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "sample_id",
                "timestamp",
                "phase",
                "x_m",
                "y_m",
                "heading_rad",
                "in_boundary",
                "target_x_m",
                "target_y_m",
                "ultrasonic_cm",
                "feasibility_label",
                "feasibility_penalty_db",
                "zone",
                "rssi_dbm",
                "mclp_zone_cov_prob",
            ])

    def _update_boundary_state(self, pose: tuple[float, float, float] | None):
        if pose is None:
            self.in_boundary = None
            return
        new_state = self.mapper.is_in_boundary(pose[0], pose[1])
        if new_state != self.in_boundary:
            if new_state is False:
                print(f"WARNING: Rover left calibrated boundary at ({pose[0]:.2f}, {pose[1]:.2f}) m")
            elif new_state is True and self.in_boundary is False:
                print(f"Rover re-entered boundary at ({pose[0]:.2f}, {pose[1]:.2f}) m")
            self.in_boundary = new_state

    def _record_measurement(self, pose: tuple[float, float, float], rssi_dict: dict):
        if not rssi_dict:
            return
        x_m, y_m, heading = pose
        in_bound = self.mapper.is_in_boundary(x_m, y_m)
        sample = dict(rssi_dict)

        if in_bound:
            self.optimizer.add_measurement(x_m, y_m, sample)

        if self._cached_feasibility is None:
            self._cached_feasibility = self.optimizer._build_feasibility_penalty()

        if in_bound:
            r, c = self.mapper.meters_to_grid(x_m, y_m)
            feas_db = float(self._cached_feasibility[r, c])
            if not np.isfinite(feas_db):
                feas_label = "blocked"
            elif feas_db == 0.0:
                feas_label = "wall_or_shelf"
            else:
                feas_label = "open_floor"
        else:
            feas_db = float("-inf")
            feas_label = "out_of_boundary"

        target = self.active_path[0] if self.active_path else None
        tx = round(float(target[0]), 3) if target else ""
        ty = round(float(target[1]), 3) if target else ""
        us_cm = round(float(self.latest_ultrasonic_cm), 1) if self.latest_ultrasonic_cm is not None else ""

        self._sample_seq += 1
        ts = round(time.time(), 3)
        with open(self.heatmap_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for zone, dbm in sorted(sample.items()):
                logit = float(np.clip((float(dbm) - (-65.0)) / 4.0, -40.0, 40.0))
                cov_prob = round(1.0 / (1.0 + float(np.exp(-logit))), 4)
                writer.writerow([
                    self._sample_seq,
                    ts,
                    self.phase,
                    round(float(x_m), 3),
                    round(float(y_m), 3),
                    round(float(heading), 3),
                    in_bound,
                    tx,
                    ty,
                    us_cm,
                    feas_label,
                    round(feas_db, 2) if np.isfinite(feas_db) else "-inf",
                    zone,
                    dbm,
                    cov_prob,
                ])
            f.flush()

    def _ingest_rssi(self, rssi_dict: dict):
        if not rssi_dict:
            return
        self.latest_rssi.update(rssi_dict)
        self.last_rssi_time = time.time()
        if "pi_car_1" in self.latest_poses:
            self._record_measurement(self.latest_poses["pi_car_1"], self.latest_rssi)

    def _plan_leg(self, start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> list[tuple[float, float]]:
        """Plans A* waypoints and drops the current cell if the rover is already inside it."""
        path = self.planner.astar_meters(start_xy, goal_xy)
        if len(path) > 1 and np.hypot(path[0][0] - start_xy[0], path[0][1] - start_xy[1]) <= 0.12:
            path.pop(0)
        return path

    async def _start_survey(self, mode: str = "corners"):
        self._reset_heatmap_csv()
        pose = self.latest_poses.get("pi_car_1")
        start_xy = (pose[0], pose[1]) if pose is not None else None
        if mode == "grid":
            self.survey_waypoints = self.planner.generate_survey_waypoints(spacing_m=0.60)
        else:
            self.survey_waypoints = self.planner.generate_corner_survey_waypoints(
                margin_m=0.50, include_center=True, start_xy=start_xy
            )
        self.paused_from_phase = None
        self.active_path = []
        self.top_placements = []
        self.optimal_spot = None
        self.dwell_until = 0.0
        self.waypoint_started_at = 0.0
        self.phase = "surveying"
        await self.send_picar({"type": "set_mode", "mode": "auto"})
        print(f"Survey started ({mode}) with {len(self.survey_waypoints)} points: {self.survey_waypoints}")
        if self.mapper.H is None:
            print("WARNING: Homography not calibrated (click 4 corners in the OpenCV window first).")
        if "pi_car_1" not in self.latest_poses:
            print("WARNING: PiCar pose is None (template similarity below threshold or car out of view).")
        if self.picar_ws is None:
            print(f"WARNING: PiCar not connected at {PICAR_WS_URI} — car will not move until connected.")

    async def _pause_survey(self, reason: str = "EMERGENCY STOP — survey paused. Drive car in bounds and press G to resume."):
        if self.phase in ("surveying", "navigating_to_optimal"):
            self.paused_from_phase = self.phase
            self.phase = "paused"
        self.active_path = []
        self.waypoint_started_at = 0.0
        self.dwell_until = 0.0
        await self.send_picar({"type": "emergency_stop"})
        if self.phase == "paused":
            print(f"{reason} (remaining waypoints: {len(self.survey_waypoints)})")
        else:
            print("EMERGENCY STOP triggered")

    async def _resume_or_start_survey(self, mode: str = "corners"):
        if self.phase == "paused" and self.paused_from_phase is not None:
            resumed_phase = self.paused_from_phase
            self.paused_from_phase = None
            self.active_path = []
            self.waypoint_started_at = 0.0
            self.dwell_until = 0.0
            self.phase = resumed_phase

            if resumed_phase == "navigating_to_optimal" and self.optimal_spot is not None:
                pose = self.latest_poses.get("pi_car_1")
                goal = (self.optimal_spot["x_m"], self.optimal_spot["y_m"])
                self.active_path = (
                    self._plan_leg((pose[0], pose[1]), goal) or [goal]
                    if pose is not None
                    else [goal]
                )

            await self.send_picar({"type": "set_mode", "mode": "auto"})
            print(f"Resumed survey ({resumed_phase}) with {len(self.survey_waypoints)} remaining waypoints.")
            return

        await self._start_survey(mode=mode)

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

        heatmap_out = Path(self.heatmap_log_path).parent / "snapshots" / f"heatmap_2d_{int(time.time())}.png"
        try:
            if self.show_heatmap_on_exit:
                try:
                    cv2.destroyWindow(WINDOW_NAME)
                except Exception:
                    pass
            out_path, _ = generate_post_run_heatmap(
                csv_path=self.heatmap_log_path,
                output_path=heatmap_out,
                width_m=self.mapper.width_m,
                height_m=self.mapper.height_m,
                placements=self.top_placements or None,
                show=self.show_heatmap_on_exit,
                wait_ms=0,
            )
            self.last_heatmap_path = str(out_path)
            print(f"Saved 2D heatmap plot to {out_path}")
        except Exception as exc:
            print(f"Skipped 2D heatmap plot: {exc}")

        self.should_terminate = True

    async def _begin_drive_to_optimal(self, pose: tuple[float, float, float]):
        self.top_placements = self.optimizer.rank_top_locations(top_k=3)

        if not self.top_placements:
            await self._stop_and_terminate("No RSSI samples collected; stopping rover and terminating.")
            return

        chosen_spot = None
        chosen_path = []
        for candidate in self.top_placements:
            path = self._plan_leg((pose[0], pose[1]), (candidate["x_m"], candidate["y_m"]))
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

                        if data.get("ultrasonic_cm") is not None:
                            self.latest_ultrasonic_cm = float(data["ultrasonic_cm"])
                        if data.get("drive_dir") is not None:
                            self.latest_drive_dir = int(data["drive_dir"])

                        if data.get("rssi_dbm"):
                            self._ingest_rssi(data["rssi_dbm"])

                        reached_target = data.get("reached_target")
                        if data.get("waypoint_reached") and reached_target and self.active_path:
                            tx, ty = self.active_path[0]
                            if np.hypot(reached_target[0] - tx, reached_target[1] - ty) < 1e-3:
                                self.active_path.pop(0)
                                self.waypoint_started_at = time.time() if self.active_path else 0.0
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
                        self.latest_poses = self.mapper.get_rover_poses(
                            frame, is_reversing=(self.latest_drive_dir == -1)
                        )
                        self._update_boundary_state(self.latest_poses.get("pi_car_1"))
                    continue

                data = json.loads(message)
                action = data.get("action") or data.get("type")

                if action == "calibrate_floorplan" and self.latest_frame is not None:
                    ok = self.mapper.calibrate_homography(self.latest_frame)
                    print(f"Floorplan calibration: {'SUCCESS' if ok else 'FAILED (click 4 corners + car hint first)'}")

                elif action == "floorplan_snapshot" and self.latest_frame is not None:
                    fname = f"snapshots/floorplan_{int(time.time())}.jpg"
                    cv2.imwrite(fname, self.latest_frame)
                    print(f"Saved {fname}")

                elif action == "start_survey":
                    await self._resume_or_start_survey()

                elif action == "pause_survey":
                    await self._pause_survey("Survey paused — drive car manually and press G to resume.")

                elif action == "emergency_stop":
                    await self._pause_survey("EMERGENCY STOP — survey paused. Move car in bounds and press G to resume.")

                elif "rssi_dbm" in data:
                    self._ingest_rssi(data["rssi_dbm"])

        except websockets.ConnectionClosed:
            print("Android client disconnected")

    async def step_navigation_tick(self):
        """Advances one survey/navigation state tick and streams nav_update to PiCar-X."""
        pose = self.latest_poses.get("pi_car_1")
        self._update_boundary_state(pose)

        if self.phase == "surveying" and pose is not None:
            if time.time() < self.dwell_until:
                if self.latest_rssi and (time.time() - self.last_rssi_time < 3.0):
                    self._record_measurement(pose, self.latest_rssi)
            elif self.active_path and self.waypoint_started_at > 0 and (time.time() - self.waypoint_started_at > self.waypoint_timeout_s):
                skipped = self.survey_waypoints.pop(0) if self.survey_waypoints else None
                self.active_path = []
                self.waypoint_started_at = 0.0
                print(f"Waypoint timed out / blocked — skipping {skipped}")
            elif not self.active_path and self.survey_waypoints:
                path = self._plan_leg((pose[0], pose[1]), self.survey_waypoints[0])
                if path:
                    self.active_path = path
                    self.waypoint_started_at = time.time()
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
                if len(self.mapper.clicked_corners_px) == 4:
                    poly = np.array(self.mapper.clicked_corners_px, dtype=np.int32)
                    cv2.polylines(vis, [poly], True, (0, 255, 255), 2)
                for idx, (cx, cy) in enumerate(self.mapper.clicked_corners_px):
                    cv2.circle(vis, (int(cx), int(cy)), 6, (0, 0, 255), -1)
                    cv2.putText(vis, f"C{idx}", (int(cx) + 8, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                if self.mapper.H is None:
                    step_hint = f"Click 4 corners ({len(self.mapper.clicked_corners_px)}/4)"
                elif not self.mapper.car_hint_set:
                    step_hint = "Click 5th point on CAR"
                else:
                    step_hint = f"InBound={self.in_boundary}"

                roi_box = self.mapper.get_search_window(vis.shape)
                if roi_box is not None and self.mapper.car_hint_set:
                    cv2.rectangle(vis, (roi_box[0], roi_box[1]), (roi_box[2], roi_box[3]), (255, 255, 0), 1)

                if self.mapper.last_rover_bbox is not None:
                    x0, y0, x1, y1 = self.mapper.last_rover_bbox
                    view_tag = f" {self.mapper.last_matched_view}" if self.mapper.last_matched_view else ""
                    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 0, 255), 2)
                    cv2.putText(
                        vis,
                        f"sim={self.mapper.last_match_score:.2f}{view_tag}",
                        (x0, max(15, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 255),
                        2,
                    )
                if self.mapper.last_rover_px is not None:
                    rx, ry = int(self.mapper.last_rover_px[0]), int(self.mapper.last_rover_px[1])
                    dot_color = (0, 255, 0) if self.in_boundary else (0, 0, 255)
                    cv2.circle(vis, (rx, ry), 6, dot_color, -1)
                    cv2.line(vis, (rx - 10, ry), (rx + 10, ry), dot_color, 2)
                    cv2.line(vis, (rx, ry - 10), (rx, ry + 10), dot_color, 2)

                if self.mapper.H is not None and self.active_path:
                    try:
                        H_inv = np.linalg.inv(self.mapper.H)
                        tx_m, ty_m = self.active_path[0]
                        t_px = cv2.perspectiveTransform(
                            np.array([[[tx_m, ty_m]]], dtype=np.float32), H_inv
                        )[0][0]
                        tx_px, ty_px = int(round(t_px[0])), int(round(t_px[1]))
                        cv2.circle(vis, (tx_px, ty_px), 8, (255, 160, 0), 2)
                        cv2.putText(vis, "TGT", (tx_px + 8, ty_px), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 2)
                    except Exception:
                        pass

                jump_tag = " JUMP_REJ!" if self.mapper.last_jump_rejected else ""
                status = (
                    f"Phase={self.phase} | PiCar={'OK' if self.picar_ws else 'OFF'} | "
                    f"H_OK={self.mapper.H is not None} | {step_hint} | "
                    f"Sim={self.mapper.last_match_score:.2f}(C:{self.mapper.last_color_score:.2f},T:{self.mapper.last_template_score:.2f}){jump_tag} | "
                    f"Pose={tuple(round(v, 2) for v in pose) if pose else None} | "
                    f"Samples={len(self.optimizer.samples)}"
                )
                cv2.putText(vis, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2)
                cv2.imshow(WINDOW_NAME, vis)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    self.should_terminate = True
                    break
                elif key in (ord("r"), ord("R")):
                    self.mapper.reset_calibration()
                    self.in_boundary = None
                    print("Reset all 5 points — click 4 corners then 5th point on car.")
                elif key in (ord("h"), ord("H")):
                    self.mapper.car_hint_set = False
                    self.mapper.last_rover_px = None
                    self.mapper.last_rover_bbox = None
                    print("Car hint cleared — click directly on the car to re-lock.")
                elif key in (ord("t"), ord("T")):
                    roi = cv2.selectROI(WINDOW_NAME, self.latest_frame, fromCenter=False, showCrosshair=True)
                    rx, ry, rw, rh = [int(v) for v in roi]
                    if rw >= 16 and rh >= 16:
                        crop = self.latest_frame[ry:ry + rh, rx:rx + rw]
                        self.mapper.set_template(crop)
                        print(f"Updated car template from live ROI: {rw}x{rh}")
                elif key in (ord("g"), ord("G")):
                    await self._resume_or_start_survey(mode="corners")
                elif key == ord(" "):
                    await self._pause_survey("EMERGENCY STOP — survey paused. Use WASD/phone to put car in bounds, then press G to resume.")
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
