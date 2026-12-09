package com.wifioptimizer.app

import android.Manifest
import android.app.Application
import android.content.pm.PackageManager
import android.os.Build
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.viewModelScope
import com.wifioptimizer.app.camera.FloorplanCameraController
import com.wifioptimizer.app.data.SettingsStore
import com.wifioptimizer.app.model.AppUiState
import com.wifioptimizer.app.model.CameraModeState
import com.wifioptimizer.app.model.CameraOrientationMode
import com.wifioptimizer.app.model.CameraResolution
import com.wifioptimizer.app.model.ConnectionStatus
import com.wifioptimizer.app.model.PcLinkState
import com.wifioptimizer.app.model.PicarLinkState
import com.wifioptimizer.app.model.WifiModeRole
import com.wifioptimizer.app.model.WifiModeState
import com.wifioptimizer.app.network.PcWebSocketClient
import com.wifioptimizer.app.network.PicarWebSocketClient
import com.wifioptimizer.app.service.NodeForegroundService
import com.wifioptimizer.app.wifi.WifiOptionAController
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val appContext = application.applicationContext
    private val settings = SettingsStore(appContext)

    private val _uiState = MutableStateFlow(
        AppUiState(
            pc = PcLinkState(
                host = settings.pcHost,
                port = settings.pcPort,
                portInput = settings.pcPort.toString(),
            ),
            picar = PicarLinkState(
                host = settings.picarHost,
                port = settings.picarPort,
                portInput = settings.picarPort.toString(),
            ),
            camera = CameraModeState(
                resolution = settings.cameraResolution,
                orientationMode = settings.orientationMode,
                extraRotationDeg = settings.extraRotationDeg,
                targetFps = settings.targetFps,
                jpegQuality = settings.jpegQuality,
                previewAspectRatio = settings.cameraResolution.height.toFloat() /
                    settings.cameraResolution.width.toFloat(),
            ),
            wifi = WifiModeState(
                role = settings.wifiRole,
                zoneName = settings.zoneName,
            ),
        )
    )
    val uiState: StateFlow<AppUiState> = _uiState.asStateFlow()

    private val pcClient = PcWebSocketClient(
        scope = viewModelScope,
        onStatusChanged = { status, err ->
            _uiState.update { state ->
                state.copy(pc = state.pc.copy(status = status, lastError = err))
            }
        },
        onMessageReceived = { msg ->
            _uiState.update { state ->
                state.copy(pc = state.pc.copy(lastPcMessage = msg))
            }
        },
    )

    private val picarClient = PicarWebSocketClient(
        scope = viewModelScope,
        onStatusChanged = { status, err ->
            _uiState.update { state ->
                state.copy(picar = state.picar.copy(status = status, lastError = err))
            }
        },
        onTelemetryReceived = { telemetry ->
            _uiState.update { state ->
                state.copy(
                    picar = state.picar.copy(
                        roverMode = telemetry.roverMode,
                        ultrasonicCm = telemetry.ultrasonicCm,
                        lastCommandAck = telemetry.ack,
                    )
                )
            }
        },
    )

    private val cameraController = FloorplanCameraController(
        context = appContext,
        onFrameEncoded = { jpegBytes, fps, uprightAspectRatio ->
            val sent = pcClient.sendCameraFrame(jpegBytes)
            _uiState.update { state ->
                state.copy(
                    camera = state.camera.copy(
                        actualFps = fps,
                        lastFrameBytes = jpegBytes.size,
                        previewAspectRatio = uprightAspectRatio,
                    ),
                    pc = if (sent) state.pc.copy(framesSent = state.pc.framesSent + 1) else state.pc,
                )
            }
        },
        onSnapshotCaptured = { jpegBytes ->
            val sent = pcClient.sendCameraFrame(jpegBytes)
            if (sent) {
                pcClient.sendControlAction("floorplan_snapshot")
            }
            _uiState.update { it.copy(statusBanner = "Captured floorplan snapshot (${jpegBytes.size / 1024} KB)") }
        },
        onError = { err ->
            _uiState.update { it.copy(statusBanner = err) }
        },
    )

    private val wifiController = WifiOptionAController(
        context = appContext,
        scope = viewModelScope,
        onRssiSample = { sample ->
            if (sample == null) {
                _uiState.update { state ->
                    state.copy(
                        wifi = state.wifi.copy(
                            currentRssiDbm = null,
                            connectedSsid = "No Wi-Fi connection",
                            connectedBssid = "--",
                            linkSpeedMbps = null,
                        )
                    )
                }
            } else {
                val zone = _uiState.value.wifi.zoneName.ifBlank { "zone_1" }
                val sent = if (_uiState.value.wifi.enabled &&
                    _uiState.value.wifi.role == WifiModeRole.ZONE_REPORTER
                ) {
                    pcClient.sendRssiTelemetry(
                        zone = zone,
                        rssiDbm = sample.rssiDbm,
                        ssid = sample.ssid,
                        bssid = sample.bssid,
                    )
                } else {
                    false
                }

                _uiState.update { state ->
                    state.copy(
                        wifi = state.wifi.copy(
                            currentRssiDbm = sample.rssiDbm,
                            connectedSsid = sample.ssid,
                            connectedBssid = sample.bssid,
                            linkSpeedMbps = sample.linkSpeedMbps,
                        ),
                        pc = if (sent) state.pc.copy(rssiPacketsSent = state.pc.rssiPacketsSent + 1) else state.pc,
                    )
                }
            }
        },
        onHotspotState = { active, ssid, password, note ->
            _uiState.update { state ->
                state.copy(
                    wifi = state.wifi.copy(
                        hotspotActive = active,
                        hotspotSsid = ssid,
                        hotspotPassword = password,
                        hotspotStatusNote = note,
                    )
                )
            }
        },
    )

    private var boundPreviewView: PreviewView? = null
    private var boundLifecycleOwner: LifecycleOwner? = null

    init {
        refreshMissingPermissions()
        cameraController.updateStreamParams(settings.targetFps, settings.jpegQuality)
        cameraController.updateExtraRotation(settings.extraRotationDeg)
    }

    fun refreshMissingPermissions() {
        val required = mutableListOf(
            Manifest.permission.CAMERA,
            Manifest.permission.ACCESS_FINE_LOCATION,
        )
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            required.add(Manifest.permission.NEARBY_WIFI_DEVICES)
        }
        val missing = required.filter {
            ContextCompat.checkSelfPermission(appContext, it) != PackageManager.PERMISSION_GRANTED
        }
        _uiState.update { it.copy(missingPermissions = missing) }
    }

    fun updatePcEndpoint(host: String, portText: String) {
        val digitsOnly = portText.filter { it.isDigit() }.take(5)
        val parsed = digitsOnly.toIntOrNull()
        val validPort = parsed?.takeIf { it in 1..65535 } ?: _uiState.value.pc.port
        settings.pcHost = host.trim()
        if (parsed != null && parsed in 1..65535) {
            settings.pcPort = validPort
        }
        _uiState.update { state ->
            state.copy(pc = state.pc.copy(host = host, port = validPort, portInput = digitsOnly))
        }
    }

    fun togglePcConnection() {
        val pc = _uiState.value.pc
        if (pc.status == ConnectionStatus.CONNECTED || pc.status == ConnectionStatus.CONNECTING) {
            pcClient.disconnect()
        } else {
            val port = pc.portInput.toIntOrNull()
            if (pc.host.trim().isEmpty() || port == null || port !in 1..65535) {
                _uiState.update { state ->
                    state.copy(pc = state.pc.copy(status = ConnectionStatus.ERROR, lastError = "Enter valid PC IP and port (1-65535)"))
                }
                return
            }
            settings.pcHost = pc.host.trim()
            settings.pcPort = port
            pcClient.connect(pc.host, port)
        }
    }

    fun updatePicarEndpoint(host: String, portText: String) {
        val digitsOnly = portText.filter { it.isDigit() }.take(5)
        val parsed = digitsOnly.toIntOrNull()
        val validPort = parsed?.takeIf { it in 1..65535 } ?: _uiState.value.picar.port
        settings.picarHost = host.trim()
        if (parsed != null && parsed in 1..65535) {
            settings.picarPort = validPort
        }
        _uiState.update { state ->
            state.copy(picar = state.picar.copy(host = host, port = validPort, portInput = digitsOnly))
        }
    }

    fun togglePicarConnection() {
        val picar = _uiState.value.picar
        if (picar.status == ConnectionStatus.CONNECTED || picar.status == ConnectionStatus.CONNECTING) {
            picarClient.disconnect()
        } else {
            val port = picar.portInput.toIntOrNull()
            if (picar.host.trim().isEmpty() || port == null || port !in 1..65535) {
                _uiState.update { state ->
                    state.copy(picar = state.picar.copy(status = ConnectionStatus.ERROR, lastError = "Enter valid PiCar IP and port (1-65535)"))
                }
                return
            }
            settings.picarHost = picar.host.trim()
            settings.picarPort = port
            picarClient.connect(picar.host, port)
        }
    }

    fun toggleCameraMode(enabled: Boolean) {
        if (enabled && ContextCompat.checkSelfPermission(appContext, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            _uiState.update { it.copy(statusBanner = "Grant Camera permission before enabling Camera Mode") }
            return
        }

        _uiState.update { state ->
            state.copy(camera = state.camera.copy(enabled = enabled))
        }
        if (enabled) {
            val owner = boundLifecycleOwner
            val preview = boundPreviewView
            if (owner != null && preview != null) {
                cameraController.start(owner, preview, _uiState.value.camera.resolution)
            }
        } else {
            cameraController.stop()
        }
        syncForegroundService()
    }

    fun bindCameraPreview(lifecycleOwner: LifecycleOwner, previewView: PreviewView) {
        boundLifecycleOwner = lifecycleOwner
        boundPreviewView = previewView
        if (_uiState.value.camera.enabled) {
            cameraController.start(lifecycleOwner, previewView, _uiState.value.camera.resolution)
        }
    }

    fun updateCameraResolution(resolution: CameraResolution) {
        settings.cameraResolution = resolution
        val defaultPortraitRatio = resolution.height.toFloat() / resolution.width.toFloat()
        _uiState.update { state ->
            state.copy(
                camera = state.camera.copy(
                    resolution = resolution,
                    previewAspectRatio = defaultPortraitRatio,
                )
            )
        }
        if (_uiState.value.camera.enabled) {
            val owner = boundLifecycleOwner
            val preview = boundPreviewView
            if (owner != null && preview != null) {
                cameraController.start(owner, preview, resolution)
            }
        }
    }

    fun updateCameraOrientationMode(mode: CameraOrientationMode) {
        settings.orientationMode = mode
        _uiState.update { state ->
            state.copy(camera = state.camera.copy(orientationMode = mode))
        }
    }

    fun cycleExtraRotation() {
        val next = (_uiState.value.camera.extraRotationDeg + 90) % 360
        settings.extraRotationDeg = next
        cameraController.updateExtraRotation(next)
        _uiState.update { state ->
            state.copy(camera = state.camera.copy(extraRotationDeg = next))
        }
    }

    fun updateCameraFps(fps: Int) {
        settings.targetFps = fps
        cameraController.updateStreamParams(fps, _uiState.value.camera.jpegQuality)
        _uiState.update { state ->
            state.copy(camera = state.camera.copy(targetFps = fps))
        }
    }

    fun updateJpegQuality(quality: Int) {
        settings.jpegQuality = quality
        cameraController.updateStreamParams(_uiState.value.camera.targetFps, quality)
        _uiState.update { state ->
            state.copy(camera = state.camera.copy(jpegQuality = quality))
        }
    }

    fun toggleArucoGuide() {
        _uiState.update { state ->
            state.copy(camera = state.camera.copy(showArucoGuide = !state.camera.showArucoGuide))
        }
    }

    fun requestFloorplanSnapshot() {
        if (!_uiState.value.camera.enabled) {
            _uiState.update { it.copy(statusBanner = "Turn ON Camera Mode to capture a floorplan snapshot") }
            return
        }
        cameraController.requestSnapshot()
    }

    fun toggleWifiMode(enabled: Boolean) {
        _uiState.update { state ->
            state.copy(wifi = state.wifi.copy(enabled = enabled))
        }
        if (enabled) {
            startActiveWifiRole()
        } else {
            wifiController.stopRssiPolling()
            wifiController.stopLocalHotspot()
        }
        syncForegroundService()
    }

    fun setWifiRole(role: WifiModeRole) {
        settings.wifiRole = role
        _uiState.update { state ->
            state.copy(wifi = state.wifi.copy(role = role))
        }
        if (_uiState.value.wifi.enabled) {
            wifiController.stopRssiPolling()
            wifiController.stopLocalHotspot()
            startActiveWifiRole()
        }
    }

    fun updateZoneName(zone: String) {
        settings.zoneName = zone
        _uiState.update { state ->
            state.copy(wifi = state.wifi.copy(zoneName = zone))
        }
    }

    fun openSystemHotspotSettings() {
        wifiController.openSystemHotspotSettings()
    }

    fun sendPicarDrive(action: String) {
        if (!picarClient.sendDriveCommand(action)) {
            _uiState.update { it.copy(statusBanner = "Connect to PiCar first to send drive commands") }
        }
    }

    fun sendPicarMode(mode: String) {
        if (!picarClient.sendRoverMode(mode)) {
            _uiState.update { it.copy(statusBanner = "Connect to PiCar first to change rover mode") }
        }
    }

    fun sendEmergencyStop() {
        val picarSent = picarClient.sendEmergencyStop()
        val pcSent = pcClient.sendControlAction("emergency_stop")
        val msg = when {
            picarSent && pcSent -> "EMERGENCY STOP sent to PiCar & PC"
            picarSent -> "EMERGENCY STOP sent to PiCar (PC offline)"
            pcSent -> "EMERGENCY STOP sent to PC (PiCar offline — check rover!)"
            else -> "EMERGENCY STOP failed: both PiCar & PC offline!"
        }
        _uiState.update { it.copy(statusBanner = msg) }
    }

    fun sendPcControl(action: String) {
        if (!pcClient.sendControlAction(action)) {
            _uiState.update { it.copy(statusBanner = "Connect to PC first to send '$action'") }
        }
    }

    fun clearBanner() {
        _uiState.update { it.copy(statusBanner = null) }
    }

    private fun startActiveWifiRole() {
        when (_uiState.value.wifi.role) {
            WifiModeRole.ZONE_REPORTER -> wifiController.startRssiPolling(1000L)
            WifiModeRole.HOTSPOT_AP -> wifiController.startLocalHotspot()
        }
    }

    private fun syncForegroundService() {
        val state = _uiState.value
        NodeForegroundService.sync(appContext, state.camera.enabled, state.wifi.enabled)
    }

    override fun onCleared() {
        super.onCleared()
        cameraController.shutdown()
        wifiController.stopRssiPolling()
        wifiController.stopLocalHotspot()
        pcClient.shutdown()
        picarClient.shutdown()
        NodeForegroundService.sync(appContext, cameraOn = false, wifiOn = false)
    }
}
