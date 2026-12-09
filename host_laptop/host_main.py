import asyncio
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
PICAR_WS_URI = "ws://192.168.1.150:8766"  # Replace with your PiCar-X IP

# Tape-measured living room + hallway bounding box in meters
ROOM_WIDTH_M = 4.0
ROOM_HEIGHT_M = 3.0

class HostOrchestrator:
    def __init__(self):
        self.mapper = FloorplanMapper(ROOM_WIDTH_M, ROOM_HEIGHT_M, grid_res_m=0.10)
        self.optimizer = WifiHeatmapOptimizer(self.mapper, idw_power=2.0)
        self.planner = ShortestPathPlanner(self.mapper)

        self.latest_frame = None
        self.latest_poses = {}
        self.latest_rssi = {}          # Merged latest {zone: dbm} across phones
        self.survey_active = False
        self.survey_waypoints = []
        self.active_path = []
        self.dwell_until = 0.0
        self.picar_ws = None

        os.makedirs("snapshots", exist_ok=True)

    async def connect_picar(self):
        """Maintains outgoing WebSocket link to PiCar-X (:8766) for autonomous navigation."""
        while True:
            try:
                async with websockets.connect(PICAR_WS_URI) as ws:
                    self.picar_ws = ws
                    print(f"Connected to PiCar-X at {PICAR_WS_URI}")
                    async for msg in ws:
                        data = json.loads(msg)
                        if data.get("waypoint_reached") and self.active_path:
                            self.active_path.pop(0)
                            if not self.active_path and self.survey_waypoints:
                                # Reached survey grid point: pause 2.5s to log clean RSSI
                                self.survey_waypoints.pop(0)
                                self.dwell_until = time.time() + 2.5
            except Exception as e:
                self.picar_ws = None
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
                # 1. Binary message = CameraX JPEG frame
                if isinstance(message, bytes):
                    arr = np.frombuffer(message, np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        self.latest_frame = frame
                        self.latest_poses = self.mapper.get_rover_poses(frame)
                    continue

                # 2. Text message = Control action or Option A RSSI JSON
                data = json.loads(message)
                action = data.get("action") or data.get("type")

                if action == "calibrate_floorplan" and self.latest_frame is not None:
                    ok = self.mapper.calibrate_homography(self.latest_frame)
                    print(f"Floorplan calibration: {'SUCCESS' if ok else 'FAILED (check 4 markers)'}")

                elif action == "floorplan_snapshot" and self.latest_frame is not None:
                    fname = f"snapshots/floorplan_{int(time.time())}.jpg"
                    cv2.imwrite(fname, self.latest_frame)
                    print(f"Saved {fname}")

                elif action == "start_survey":
                    self.survey_waypoints = self.planner.generate_survey_waypoints(spacing_m=0.60)
                    self.active_path = []
                    self.survey_active = True
                    await self.send_picar({"type": "set_mode", "mode": "auto"})
                    print(f"Survey started with {len(self.survey_waypoints)} grid points")

                elif action == "pause_survey":
                    self.survey_active = False
                    await self.send_picar({"type": "set_mode", "mode": "manual"})
                    print("Survey paused")

                elif action == "emergency_stop":
                    self.survey_active = False
                    self.active_path = []
                    await self.send_picar({"type": "emergency_stop"})
                    print("EMERGENCY STOP triggered")

                elif "rssi_dbm" in data:
                    # Option A JSON: {"zone": "work_desk", "rssi_dbm": {"work_desk": -54}}
                    self.latest_rssi.update(data["rssi_dbm"])
                    if "pi_car_1" in self.latest_poses:
                        x_m, y_m, _ = self.latest_poses["pi_car_1"]
                        self.optimizer.add_measurement(x_m, y_m, dict(self.latest_rssi))

        except websockets.ConnectionClosed:
            print("Android client disconnected")

    async def navigation_and_ui_loop(self):
        """Plans A* paths, streams poses to PiCar-X, and renders live floorplan/results."""
        while True:
            pose = self.latest_poses.get("pi_car_1")

            if self.survey_active and pose is not None:
                if time.time() < self.dwell_until:
                    # Dwelling at survey point to collect stationary RSSI samples
                    if self.latest_rssi:
                        self.optimizer.add_measurement(pose[0], pose[1], dict(self.latest_rssi))
                elif not self.active_path and self.survey_waypoints:
                    # Compute A* shortest path to next survey waypoint
                    self.active_path = self.planner.astar_meters((pose[0], pose[1]), self.survey_waypoints[0])
                elif not self.survey_waypoints and not self.active_path:
                    # Survey complete! Compute top 3 router spots
                    self.survey_active = False
                    await self.send_picar({"type": "set_mode", "mode": "manual"})
                    top_spots = self.optimizer.rank_top_locations(top_k=3)
                    print("\n=== TOP 3 RECOMMENDED ROUTER LOCATIONS ===")
                    for spot in top_spots:
                        print(spot)

            target = self.active_path[0] if (self.survey_active and self.active_path and time.time() >= self.dwell_until) else None
            await self.send_picar({
                "type": "nav_update",
                "pose": list(pose) if pose else None,
                "target": list(target) if target else None,
            })

            # Live OpenCV debug preview
            if self.latest_frame is not None:
                vis = self.latest_frame.copy()
                status = f"H_OK={self.mapper.H is not None} | Pose={tuple(round(v, 2) for v in pose) if pose else None} | Samples={len(self.optimizer.samples)}"
                cv2.putText(vis, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.imshow("Overhead ArUco Feed", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            await asyncio.sleep(0.05)  # 20 Hz pose & UI tick

    async def run(self):
        async with websockets.serve(self.android_handler, PC_HOST, PC_PORT, max_size=2**22):
            print(f"Host PC WebSocket server listening on ws://{PC_HOST}:{PC_PORT}")
            await asyncio.gather(
                self.connect_picar(),
                self.navigation_and_ui_loop(),
            )
            
    def _on_mouse_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.mapper.clicked_corners_px) < 4:
            self.mapper.clicked_corners_px.append((float(x), float(y)))
            print(f"Corner {len(self.mapper.clicked_corners_px)}/4 set at ({x}, {y})")
            if len(self.mapper.clicked_corners_px) == 4:
                ok = self.mapper.calibrate_homography(self.latest_frame)
                print(f"Floorplan calibration: {'SUCCESS' if ok else 'FAILED'}")

if __name__ == "__main__":
    asyncio.run(HostOrchestrator().run())