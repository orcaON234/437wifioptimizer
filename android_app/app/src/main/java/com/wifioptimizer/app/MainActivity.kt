package com.wifioptimizer.app

import android.Manifest
import android.content.pm.ActivityInfo
import android.os.Build
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.wifioptimizer.app.model.CameraOrientationMode
import com.wifioptimizer.app.ui.WifiOptimizerScreen

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        setContent {
            val uiState by viewModel.uiState.collectAsStateWithLifecycle()

            LaunchedEffect(uiState.camera.orientationMode) {
                val targetOrientation = when (uiState.camera.orientationMode) {
                    CameraOrientationMode.AUTO -> ActivityInfo.SCREEN_ORIENTATION_SENSOR
                    CameraOrientationMode.PORTRAIT -> ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
                    CameraOrientationMode.LANDSCAPE -> ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
                }
                if (requestedOrientation != targetOrientation) {
                    requestedOrientation = targetOrientation
                }
            }

            LaunchedEffect(uiState.camera.enabled, uiState.wifi.enabled) {
                if (uiState.camera.enabled || uiState.wifi.enabled) {
                    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                } else {
                    window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                }
            }

            val permissionLauncher = rememberLauncherForActivityResult(
                contract = ActivityResultContracts.RequestMultiplePermissions(),
            ) {
                viewModel.refreshMissingPermissions()
            }

            fun requestNeededPermissions() {
                val perms = mutableListOf(
                    Manifest.permission.CAMERA,
                    Manifest.permission.ACCESS_FINE_LOCATION,
                )
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    perms.add(Manifest.permission.NEARBY_WIFI_DEVICES)
                    perms.add(Manifest.permission.POST_NOTIFICATIONS)
                }
                permissionLauncher.launch(perms.toTypedArray())
            }

            MaterialTheme {
                WifiOptimizerScreen(
                    uiState = uiState,
                    viewModel = viewModel,
                    onRequestPermissions = { requestNeededPermissions() },
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        viewModel.refreshMissingPermissions()
    }
}
