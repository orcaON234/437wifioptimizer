import asyncio
import json
import re
import subprocess
import time
import websockets

INTERFACE = "wlan1"
LAPTOP_WS_URI = "ws://192.168.1.100:8765"  # Replace with your host laptop IP

# Map your 2-3 static usage-zone phones' MAC addresses to friendly names
DEVICE_MAP = {
    "aa:bb:cc:11:22:33": "living_room_couch",
    "aa:bb:cc:44:55:66": "tv_stand",
    "aa:bb:cc:77:88:99": "hallway",
}

def poll_iw_stations(interface: str = INTERFACE) -> dict[str, float]:
    """Parses `iw dev wlan1 station dump` and returns {zone_or_mac: rssi_dbm}."""
    try:
        output = subprocess.check_output(
            ["iw", "dev", interface, "station", "dump"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except subprocess.CalledProcessError:
        return {}

    readings = {}
    current_mac = None
    for line in output.splitlines():
        station_match = re.match(r"^Station\s+([0-9a-f:]{17})", line.strip(), re.I)
        if station_match:
            current_mac = station_match.group(1).lower()
            continue

        # Matches "signal: -54 [-56, -58] dBm" or "signal avg: -55 dBm"
        signal_match = re.search(
            r"signal(?:\s+avg)?:\s*(-?\d+(?:\.\d+)?)(?:\s*\[[^\]]+\])?\s*dBm",
            line,
        )
        if signal_match and current_mac:
            label = DEVICE_MAP.get(current_mac, current_mac)
            readings[label] = float(signal_match.group(1))
    return readings

async def stream_telemetry():
    while True:
        try:
            async with websockets.connect(LAPTOP_WS_URI) as ws:
                while True:
                    payload = {
                        "timestamp": time.time(),
                        "source": "pi_car_1",
                        "rssi_dbm": poll_iw_stations(),
                    }
                    await ws.send(json.dumps(payload))
                    await asyncio.sleep(1.0)  # 1 Hz logging checkpoint
        except Exception as e:
            print(f"Telemetry connection lost ({e}), retrying in 2s...")
            await asyncio.sleep(2.0)

if __name__ == "__main__":
    asyncio.run(stream_telemetry())