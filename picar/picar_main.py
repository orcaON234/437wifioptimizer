import asyncio
import json
import re
import subprocess
import websockets
from picar_navigator import PiCarNavigator

HOST = "0.0.0.0"
PORT = 8766

IPHONE_HOTSPOT_SSID = "Dale's iPhone"  # Match your iPhone's exact Personal Hotspot name
USAGE_ZONE_NAME = "living_room_couch"  # Label for where you placed the iPhone


class PiCarServer:
    def __init__(self):
        self.nav = PiCarNavigator(drive_speed=35, goal_tolerance_m=0.12)
        self.mode = "manual"
        self.latest_pose = None
        self.current_target = None
        self.latest_rssi = {}
        self.clients = set()

    def scan_iphone_rssi(self) -> dict[str, float]:
        """Reads the stationary iPhone hotspot's signal strength without dropping home Wi-Fi."""
        try:
            output = subprocess.check_output(
                ["sudo", "iw", "dev", "wlan0", "scan"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except subprocess.CalledProcessError:
            return {}

        current_sig = None
        for line in output.splitlines():
            line = line.strip()
            sig_m = re.match(r"^signal:\s*(-?\d+(?:\.\d+)?)\s*dBm", line)
            if sig_m:
                current_sig = float(sig_m.group(1))
                continue
            ssid_m = re.match(r"^SSID:\s*(.+)$", line)
            if ssid_m and current_sig is not None:
                if ssid_m.group(1).strip() == IPHONE_HOTSPOT_SSID:
                    return {USAGE_ZONE_NAME: current_sig}
                current_sig = None
        return {}

    async def rssi_scan_loop(self):
        """Runs blocking `iw scan` off the event loop at 1 Hz."""
        while True:
            self.latest_rssi = await asyncio.to_thread(self.scan_iphone_rssi)
            await asyncio.sleep(1.0)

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
            reached_target = None

            if self.mode == "auto" and self.latest_pose and self.current_target:
                active_target = self.current_target
                reached = self.nav.step_toward_waypoint(self.latest_pose, active_target, ultrasonic_cm)
                if reached:
                    reached_target = list(active_target)
                    self.current_target = None

            telemetry = json.dumps({
                "type": "picar_telemetry",
                "mode": self.mode,
                "ultrasonic_cm": ultrasonic_cm,
                "waypoint_reached": reached,
                "reached_target": reached_target,
                "rssi_dbm": self.latest_rssi,
            })
            if self.clients:
                await asyncio.gather(
                    *(client.send(telemetry) for client in list(self.clients)),
                    return_exceptions=True,
                )
            await asyncio.sleep(0.1)

    async def run(self):
        async with websockets.serve(self.ws_handler, HOST, PORT):
            print(f"PiCar-X WebSocket server listening on ws://{HOST}:{PORT}")
            await asyncio.gather(
                self.control_and_telemetry_loop(),
                self.rssi_scan_loop(),
            )


if __name__ == "__main__":
    asyncio.run(PiCarServer().run())