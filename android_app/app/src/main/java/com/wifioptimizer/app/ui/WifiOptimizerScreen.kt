package com.wifioptimizer.app.ui

import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.ArrowForward
import androidx.compose.material.icons.filled.ArrowDownward
import androidx.compose.material.icons.filled.ArrowUpward
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.DirectionsCar
import androidx.compose.material.icons.filled.Laptop
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material.icons.filled.Wifi
import androidx.compose.material.icons.filled.WifiTethering
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.wifioptimizer.app.MainViewModel
import com.wifioptimizer.app.model.AppUiState
import com.wifioptimizer.app.model.CameraOrientationMode
import com.wifioptimizer.app.model.CameraResolution
import com.wifioptimizer.app.model.ConnectionStatus
import com.wifioptimizer.app.model.WifiModeRole

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun WifiOptimizerScreen(
    uiState: AppUiState,
    viewModel: MainViewModel,
    onRequestPermissions: () -> Unit,
) {
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(uiState.statusBanner) {
        val msg = uiState.statusBanner
        if (msg != null) {
            snackbarHostState.showSnackbar(msg)
            viewModel.clearBanner()
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("Wi-Fi Optimizer Node", fontWeight = FontWeight.Bold)
                        Text(
                            "Camera Source & Option A Wi-Fi Bridge",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            )
        },
        snackbarHost = { SnackbarHost(snackbarHostState) },
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (uiState.missingPermissions.isNotEmpty()) {
                PermissionWarningCard(
                    missingCount = uiState.missingPermissions.size,
                    onGrantClick = onRequestPermissions,
                )
            }

            ConnectionsCard(uiState = uiState, viewModel = viewModel)

            CameraModeCard(uiState = uiState, viewModel = viewModel)

            WifiModeCard(uiState = uiState, viewModel = viewModel)

            PicarControlCard(uiState = uiState, viewModel = viewModel)

            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
private fun PermissionWarningCard(
    missingCount: Int,
    onGrantClick: () -> Unit,
) {
    Card(
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.errorContainer,
        ),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.weight(1f),
            ) {
                Icon(Icons.Default.Warning, contentDescription = null)
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    "$missingCount permission(s) needed for Camera & Wi-Fi RSSI/Hotspot.",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            Spacer(modifier = Modifier.width(8.dp))
            Button(onClick = onGrantClick) {
                Text("Grant")
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ConnectionsCard(
    uiState: AppUiState,
    viewModel: MainViewModel,
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                "1. Network Connections (PC & PiCar)",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )

            // PC Connection Row
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Default.Laptop, contentDescription = null)
                Spacer(modifier = Modifier.width(6.dp))
                Text("Host PC", fontWeight = FontWeight.Medium)
                Spacer(modifier = Modifier.weight(1f))
                StatusPill(status = uiState.pc.status)
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedTextField(
                    value = uiState.pc.host,
                    onValueChange = { viewModel.updatePcEndpoint(it, uiState.pc.portInput) },
                    label = { Text("PC IP") },
                    singleLine = true,
                    modifier = Modifier.weight(1.8f),
                )
                OutlinedTextField(
                    value = uiState.pc.portInput,
                    onValueChange = { viewModel.updatePcEndpoint(uiState.pc.host, it) },
                    label = { Text("Port") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                    modifier = Modifier.weight(1f),
                )
                Button(onClick = { viewModel.togglePcConnection() }) {
                    val active = uiState.pc.status == ConnectionStatus.CONNECTED ||
                        uiState.pc.status == ConnectionStatus.CONNECTING
                    Text(if (active) "Stop" else "Link")
                }
            }
            Text(
                "Frames sent: ${uiState.pc.framesSent} | RSSI packets: ${uiState.pc.rssiPacketsSent} | PC: ${uiState.pc.lastPcMessage}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (uiState.pc.lastError != null) {
                Text(
                    "PC error: ${uiState.pc.lastError}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }

            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { viewModel.sendPcControl("calibrate_floorplan") }) {
                    Text("Calibrate ArUco")
                }
                OutlinedButton(onClick = { viewModel.sendPcControl("start_survey") }) {
                    Text("Start Survey")
                }
                OutlinedButton(onClick = { viewModel.sendPcControl("pause_survey") }) {
                    Text("Pause")
                }
            }

            HorizontalDivider()

            // PiCar Connection Row
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Default.DirectionsCar, contentDescription = null)
                Spacer(modifier = Modifier.width(6.dp))
                Text("PiCar-X Rover", fontWeight = FontWeight.Medium)
                Spacer(modifier = Modifier.weight(1f))
                StatusPill(status = uiState.picar.status)
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedTextField(
                    value = uiState.picar.host,
                    onValueChange = { viewModel.updatePicarEndpoint(it, uiState.picar.portInput) },
                    label = { Text("PiCar IP") },
                    singleLine = true,
                    modifier = Modifier.weight(1.8f),
                )
                OutlinedTextField(
                    value = uiState.picar.portInput,
                    onValueChange = { viewModel.updatePicarEndpoint(uiState.picar.host, it) },
                    label = { Text("Port") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                    modifier = Modifier.weight(1f),
                )
                Button(onClick = { viewModel.togglePicarConnection() }) {
                    val active = uiState.picar.status == ConnectionStatus.CONNECTED ||
                        uiState.picar.status == ConnectionStatus.CONNECTING
                    Text(if (active) "Stop" else "Link")
                }
            }
            val distText = uiState.picar.ultrasonicCm?.let { "%.1f cm".format(it) } ?: "--"
            Text(
                "Mode: ${uiState.picar.roverMode} | Ultrasonic: $distText | Ack: ${uiState.picar.lastCommandAck}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (uiState.picar.lastError != null) {
                Text(
                    "PiCar error: ${uiState.picar.lastError}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CameraModeCard(
    uiState: AppUiState,
    viewModel: MainViewModel,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cam = uiState.camera

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.CameraAlt, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    Column {
                        Text(
                            "2. Camera Source Mode",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            if (cam.enabled) "Streaming JPEG frames to PC" else "Off (idle)",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                Switch(
                    checked = cam.enabled,
                    onCheckedChange = { viewModel.toggleCameraMode(it) },
                )
            }

            if (cam.enabled) {
                val previewView = remember {
                    PreviewView(context).apply {
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                    }
                }

                LaunchedEffect(cam.enabled, cam.resolution) {
                    viewModel.bindCameraPreview(lifecycleOwner, previewView)
                }

                Box(
                    modifier = Modifier.fillMaxWidth(),
                    contentAlignment = Alignment.Center,
                ) {
                    Box(
                        modifier = Modifier
                            .heightIn(max = 420.dp)
                            .aspectRatio(cam.previewAspectRatio, matchHeightConstraintsFirst = false)
                            .clip(RoundedCornerShape(10.dp))
                            .background(Color.Black),
                    ) {
                        AndroidView(
                            factory = { previewView },
                            modifier = Modifier.fillMaxSize(),
                        )

                        if (cam.showArucoGuide) {
                            Canvas(modifier = Modifier.fillMaxSize()) {
                                val padX = size.width * 0.04f
                                val padY = size.height * 0.04f
                                drawRect(
                                    color = Color(0xCC00E676),
                                    topLeft = Offset(padX, padY),
                                    size = Size(size.width - 2 * padX, size.height - 2 * padY),
                                    style = Stroke(width = 4f),
                                )
                            }
                        }

                        Surface(
                            color = Color(0xAA000000),
                            shape = RoundedCornerShape(6.dp),
                            modifier = Modifier
                                .align(Alignment.TopStart)
                                .padding(8.dp),
                        ) {
                            Text(
                                "%.1f FPS | %d KB".format(cam.actualFps, cam.lastFrameBytes / 1024),
                                color = Color.White,
                                style = MaterialTheme.typography.labelSmall,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                            )
                        }
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Button(
                        onClick = { viewModel.requestFloorplanSnapshot() },
                        modifier = Modifier.weight(1f),
                    ) {
                        Icon(Icons.Default.PhotoCamera, contentDescription = null)
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Snap Floorplan")
                    }
                    OutlinedButton(onClick = { viewModel.toggleArucoGuide() }) {
                        Text(if (cam.showArucoGuide) "Hide Guide" else "Show Guide")
                    }
                }

                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    CameraResolution.entries.forEach { res ->
                        FilterChip(
                            selected = cam.resolution == res,
                            onClick = { viewModel.updateCameraResolution(res) },
                            label = { Text(res.label) },
                        )
                    }
                    listOf(5, 10, 15).forEach { fps ->
                        FilterChip(
                            selected = cam.targetFps == fps,
                            onClick = { viewModel.updateCameraFps(fps) },
                            label = { Text("${fps} FPS") },
                        )
                    }
                }

                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    CameraOrientationMode.entries.forEach { mode ->
                        FilterChip(
                            selected = cam.orientationMode == mode,
                            onClick = { viewModel.updateCameraOrientationMode(mode) },
                            label = { Text(mode.label) },
                        )
                    }
                    OutlinedButton(onClick = { viewModel.cycleExtraRotation() }) {
                        Text("PC Rot: +${cam.extraRotationDeg}°")
                    }
                }

                Text(
                    "JPEG Quality: ${cam.jpegQuality}%",
                    style = MaterialTheme.typography.bodySmall,
                )
                Slider(
                    value = cam.jpegQuality.toFloat(),
                    onValueChange = { viewModel.updateJpegQuality(it.toInt()) },
                    valueRange = 40f..95f,
                )
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun WifiModeCard(
    uiState: AppUiState,
    viewModel: MainViewModel,
) {
    val wifi = uiState.wifi
    val presetZones = listOf("living_room_couch", "tv_stand", "hallway", "desk")

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(
                        if (wifi.role == WifiModeRole.HOTSPOT_AP) Icons.Default.WifiTethering else Icons.Default.Wifi,
                        contentDescription = null,
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Column {
                        Text(
                            "3. Wi-Fi Source Mode (Option A)",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            if (wifi.enabled) wifi.role.label else "Off (idle)",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                Switch(
                    checked = wifi.enabled,
                    onCheckedChange = { viewModel.toggleWifiMode(it) },
                )
            }

            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                WifiModeRole.entries.forEach { role ->
                    FilterChip(
                        selected = wifi.role == role,
                        onClick = { viewModel.setWifiRole(role) },
                        label = {
                            Text(
                                if (role == WifiModeRole.ZONE_REPORTER) "Zone RSSI Reporter" else "Hotspot AP (PiCar)"
                            )
                        },
                    )
                }
            }

            if (wifi.role == WifiModeRole.ZONE_REPORTER) {
                OutlinedTextField(
                    value = wifi.zoneName,
                    onValueChange = { viewModel.updateZoneName(it) },
                    label = { Text("Usage Zone Label") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    presetZones.forEach { preset ->
                        FilterChip(
                            selected = wifi.zoneName == preset,
                            onClick = { viewModel.updateZoneName(preset) },
                            label = { Text(preset) },
                        )
                    }
                }

                Surface(
                    color = MaterialTheme.colorScheme.surfaceVariant,
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(10.dp)) {
                        val rssiText = wifi.currentRssiDbm?.let { "$it dBm" } ?: "-- dBm"
                        Text(
                            "Live RSSI: $rssiText",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                        )
                        Text(
                            "SSID: ${wifi.connectedSsid} | BSSID: ${wifi.connectedBssid}",
                            style = MaterialTheme.typography.bodySmall,
                        )
                        if (wifi.linkSpeedMbps != null) {
                            Text(
                                "Link speed: ${wifi.linkSpeedMbps} Mbps (1 Hz telemetry when ON)",
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }
                    }
                }
            } else {
                Surface(
                    color = MaterialTheme.colorScheme.surfaceVariant,
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Text(
                            "Hotspot Status: ${wifi.hotspotStatusNote}",
                            fontWeight = FontWeight.Medium,
                        )
                        if (wifi.hotspotActive) {
                            Text("SSID: ${wifi.hotspotSsid}", fontWeight = FontWeight.Bold)
                            Text("Password: ${wifi.hotspotPassword}", fontWeight = FontWeight.Bold)
                            Text(
                                "Connect PC, PiCar, and Zone Phones to this network.",
                                style = MaterialTheme.typography.bodySmall,
                            )
                        } else {
                            Text(
                                "Toggle Wi-Fi Mode ON to start Local-Only Hotspot, or open System Hotspot for a fixed SSID.",
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }
                    }
                }
                OutlinedButton(
                    onClick = { viewModel.openSystemHotspotSettings() },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Open System Mobile Hotspot Settings")
                }
            }
        }
    }
}

@Composable
private fun PicarControlCard(
    uiState: AppUiState,
    viewModel: MainViewModel,
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    "4. PiCar Teleop & Safety",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                )
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    FilterChip(
                        selected = uiState.picar.roverMode == "MANUAL",
                        onClick = { viewModel.sendPicarMode("manual") },
                        label = { Text("MANUAL") },
                    )
                    FilterChip(
                        selected = uiState.picar.roverMode == "AUTO",
                        onClick = { viewModel.sendPicarMode("auto") },
                        label = { Text("AUTO") },
                    )
                }
            }

            // D-Pad Controls
            Button(onClick = { viewModel.sendPicarDrive("forward") }) {
                Icon(Icons.Default.ArrowUpward, contentDescription = "Forward")
                Spacer(modifier = Modifier.width(4.dp))
                Text("FWD")
            }
            Row(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Button(onClick = { viewModel.sendPicarDrive("left") }) {
                    Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Left")
                    Spacer(modifier = Modifier.width(4.dp))
                    Text("LEFT")
                }
                OutlinedButton(onClick = { viewModel.sendPicarDrive("stop") }) {
                    Icon(Icons.Default.Stop, contentDescription = "Stop")
                    Spacer(modifier = Modifier.width(4.dp))
                    Text("STOP")
                }
                Button(onClick = { viewModel.sendPicarDrive("right") }) {
                    Text("RIGHT")
                    Spacer(modifier = Modifier.width(4.dp))
                    Icon(Icons.AutoMirrored.Filled.ArrowForward, contentDescription = "Right")
                }
            }
            Button(onClick = { viewModel.sendPicarDrive("backward") }) {
                Icon(Icons.Default.ArrowDownward, contentDescription = "Backward")
                Spacer(modifier = Modifier.width(4.dp))
                Text("BACK")
            }

            Button(
                onClick = { viewModel.sendEmergencyStop() },
                colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Icon(Icons.Default.Stop, contentDescription = null)
                Spacer(modifier = Modifier.width(6.dp))
                Text("EMERGENCY STOP (PiCar + PC)", fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
private fun StatusPill(status: ConnectionStatus) {
    val (color, label) = when (status) {
        ConnectionStatus.CONNECTED -> Color(0xFF2E7D32) to "Connected"
        ConnectionStatus.CONNECTING -> Color(0xFFEF6C00) to "Connecting"
        ConnectionStatus.ERROR -> Color(0xFFC62828) to "Error"
        ConnectionStatus.DISCONNECTED -> Color(0xFF616161) to "Offline"
    }
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .border(1.dp, color, RoundedCornerShape(50))
            .padding(horizontal = 8.dp, vertical = 3.dp),
    ) {
        Box(
            modifier = Modifier
                .size(8.dp)
                .clip(CircleShape)
                .background(color),
        )
        Spacer(modifier = Modifier.width(6.dp))
        Text(
            label,
            style = MaterialTheme.typography.labelSmall,
            color = color,
            fontWeight = FontWeight.SemiBold,
        )
    }
}
