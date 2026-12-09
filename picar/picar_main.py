import asyncio
import json
import websockets
from picar_navigator import PiCarNavigator

HOST = "0.0.0.0"
PORT = 8766

class PiCarServer:
    def __init__(self):
        self.nav = PiCarNavigator(drive_speed=35, goal_tolerance_m=0.12)
        self.mode = "manual"  # "manual" or "auto"
        self.latest_pose = None       # (x_m, y_m, heading_rad) from Host PC
        self.current_target = None    # (tx_m, ty_m) from Host PC
        self.clients = set()

    def handle_manual_drive(self, cmd: str, speed: int = 35):
        if cmd == "forward":
            self.nav.px.set_dir_servo_angle(0)
            self.nav.px.forward(speed)
        elif cmd == "backward":
            self.nav.px.set_dir_servo_angle(0)
            self.nav.px.backward(speed)
        elif cmd == "left":
            self.nav.px.set_dir_servo_angle(-25)
            self.nav.px.forward(speed)
        elif cmd == "right":
            self.nav.px.set_dir_servo_angle(25)
            self.nav.px.forward(speed)
        elif cmd in ("stop", "emergency_stop"):
            self.nav.stop()

    async def ws_handler(self, websocket):
        self.clients.add(websocket)
        try:
            async for raw_msg in websocket:
                data = json.loads(raw_msg)
                msg_type = data.get("type") or data.get("action") or data.get("command")

                if msg_type == "emergency_stop":
                    self.mode = "manual"
                    self.current_target = None
                    self.nav.stop()

                elif msg_type == "set_mode" or "mode" in data:
                    new_mode = data.get("mode")
                    if new_mode in ("manual", "auto"):
                        self.mode = new_mode
                        if self.mode == "manual":
                            self.nav.stop()

                elif msg_type in ("forward", "backward", "left", "right", "stop"):
                    if self.mode == "manual":
                        self.handle_manual_drive(msg_type, data.get("speed", 35))

                elif msg_type == "nav_update":
                    # Sent by Host PC with latest ArUco pose and active waypoint
                    if data.get("pose") is not None:
                        self.latest_pose = tuple(data["pose"])
                    self.current_target = tuple(data["target"]) if data.get("target") else None

        except websockets.ConnectionClosed:
            pass
        finally:
            self.clients.discard(websocket)
            if not self.clients:
                self.nav.stop()

    async def control_and_telemetry_loop(self):
        while True:
            ultrasonic_cm = round(float(self.nav.px.ultrasonic.read()), 1)
            reached = False

            if self.mode == "auto" and self.latest_pose and self.current_target:
                reached = self.nav.step_toward_waypoint(self.latest_pose, self.current_target)
                if reached:
                    self.current_target = None

            telemetry = json.dumps({
                "type": "picar_telemetry",
                "mode": self.mode,
                "ultrasonic_cm": ultrasonic_cm,
                "waypoint_reached": reached,
            })
            if self.clients:
                await asyncio.gather(
                    *(client.send(telemetry) for client in list(self.clients)),
                    return_exceptions=True,
                )
            await asyncio.sleep(0.1)  # 10 Hz control & telemetry tick

    async def run(self):
        async with websockets.serve(self.ws_handler, HOST, PORT):
            print(f"PiCar-X WebSocket server listening on ws://{HOST}:{PORT}")
            await self.control_and_telemetry_loop()

if __name__ == "__main__":
    asyncio.run(PiCarServer().run())