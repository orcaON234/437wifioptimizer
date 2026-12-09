package com.wifioptimizer.app.model

enum class ConnectionStatus {
    DISCONNECTED,
    CONNECTING,
    CONNECTED,
    ERROR,
}

enum class WifiModeRole(val label: String) {
    ZONE_REPORTER("Option A: Zone RSSI Reporter"),
    HOTSPOT_AP("Option A: PiCar Hotspot AP"),
}

enum class CameraResolution(val label: String, val width: Int, val height: Int) {
    SD_480P("640x480", 640, 480),
    HD_720P("1280x720", 1280, 720),
}

enum class CameraOrientationMode(val label: String) {
    AUTO("Auto"),
    PORTRAIT("Portrait"),
    LANDSCAPE("Landscape"),
}

data class PcLinkState(
    val host: String = "192.168.1.100",
    val port: Int = 8765,
    val portInput: String = "8765",
    val status: ConnectionStatus = ConnectionStatus.DISCONNECTED,
    val lastError: String? = null,
    val framesSent: Long = 0L,
    val rssiPacketsSent: Long = 0L,
    val lastPcMessage: String = "Idle",
)

data class PicarLinkState(
    val host: String = "192.168.1.101",
    val port: Int = 8766,
    val portInput: String = "8766",
    val status: ConnectionStatus = ConnectionStatus.DISCONNECTED,
    val lastError: String? = null,
    val roverMode: String = "UNKNOWN",
    val ultrasonicCm: Float? = null,
    val lastCommandAck: String = "None",
)

data class CameraModeState(
    val enabled: Boolean = false,
    val resolution: CameraResolution = CameraResolution.SD_480P,
    val orientationMode: CameraOrientationMode = CameraOrientationMode.AUTO,
    val extraRotationDeg: Int = 0,
    val targetFps: Int = 10,
    val jpegQuality: Int = 75,
    val showArucoGuide: Boolean = true,
    val previewAspectRatio: Float = 3f / 4f,
    val actualFps: Float = 0f,
    val lastFrameBytes: Int = 0,
)

data class WifiModeState(
    val enabled: Boolean = false,
    val role: WifiModeRole = WifiModeRole.ZONE_REPORTER,
    val zoneName: String = "living_room_couch",
    val currentRssiDbm: Int? = null,
    val connectedSsid: String = "Not connected",
    val connectedBssid: String = "--",
    val linkSpeedMbps: Int? = null,
    val hotspotActive: Boolean = false,
    val hotspotSsid: String = "",
    val hotspotPassword: String = "",
    val hotspotStatusNote: String = "Off",
)

data class AppUiState(
    val pc: PcLinkState = PcLinkState(),
    val picar: PicarLinkState = PicarLinkState(),
    val camera: CameraModeState = CameraModeState(),
    val wifi: WifiModeState = WifiModeState(),
    val missingPermissions: List<String> = emptyList(),
    val statusBanner: String? = null,
)
