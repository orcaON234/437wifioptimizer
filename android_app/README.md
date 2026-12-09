# Wi-Fi Optimizer Android App

Unified Android companion app for the CS 437 Wi-Fi Optimizer project (`437wifioptimizer`).

## Features
1. **Network Connections (PC + PiCar)**
   - **Host PC (`ws://<pc-ip>:8765`)**: Receives Camera JPEG frames and Option A Wi-Fi RSSI telemetry; accepts control actions (`calibrate_floorplan`, `start_survey`, `pause_survey`, `floorplan_snapshot`, `emergency_stop`).
   - **PiCar-X (`ws://<picar-ip>:8766`)**: Sends manual D-pad drive commands (`forward`, `backward`, `left`, `right`, `stop`), mode changes (`manual`, `auto`), and `emergency_stop`; displays live ultrasonic distance and mode telemetry.
2. **Camera Source Mode (`ON / OFF`)**
   - Uses CameraX (`480p` / `720p`, `5–15 FPS`, configurable JPEG quality) with an optional ArUco framing guide.
   - Streams raw binary JPEG frames over the PC WebSocket (`cv2.imdecode(np.frombuffer(msg, np.uint8), cv2.IMREAD_COLOR)`) plus a `Snap Floorplan` button.
3. **Wi-Fi Source Mode — Option A (`ON / OFF`)**
   - **Zone RSSI Reporter**: Reads connected `WifiInfo.getRssi()` at 1 Hz and streams JSON (`timestamp`, `source`, `zone`, `ssid`, `bssid`, `rssi_dbm: {<zone>: <dbm>}`) to the PC.
   - **Hotspot AP (PiCar)**: Starts an Android `LocalOnlyHotspot` (showing generated SSID & password) or opens Android's System Mobile Hotspot settings for a static SSID.

## Build & Install
From `437wifioptimizer/android_app`:
```powershell
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
.\gradlew.bat assembleDebug
```
Install via ADB (`%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe`):
```powershell
adb install -r app\build\outputs\apk\debug\app-debug.apk
```
