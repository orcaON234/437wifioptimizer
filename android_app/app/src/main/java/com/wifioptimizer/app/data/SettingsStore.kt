package com.wifioptimizer.app.data

import android.content.Context
import com.wifioptimizer.app.model.CameraOrientationMode
import com.wifioptimizer.app.model.CameraResolution
import com.wifioptimizer.app.model.WifiModeRole

class SettingsStore(context: Context) {
    private val prefs = context.getSharedPreferences("wifi_optimizer_prefs", Context.MODE_PRIVATE)

    var pcHost: String
        get() = prefs.getString("pc_host", "192.168.1.100") ?: "192.168.1.100"
        set(value) = prefs.edit().putString("pc_host", value).apply()

    var pcPort: Int
        get() = prefs.getInt("pc_port", 8765)
        set(value) = prefs.edit().putInt("pc_port", value).apply()

    var picarHost: String
        get() = prefs.getString("picar_host", "192.168.1.101") ?: "192.168.1.101"
        set(value) = prefs.edit().putString("picar_host", value).apply()

    var picarPort: Int
        get() = prefs.getInt("picar_port", 8766)
        set(value) = prefs.edit().putInt("picar_port", value).apply()

    var zoneName: String
        get() = prefs.getString("zone_name", "living_room_couch") ?: "living_room_couch"
        set(value) = prefs.edit().putString("zone_name", value).apply()

    var wifiRole: WifiModeRole
        get() {
            val saved = prefs.getString("wifi_role", WifiModeRole.ZONE_REPORTER.name)
            return runCatching { WifiModeRole.valueOf(saved ?: "") }
                .getOrDefault(WifiModeRole.ZONE_REPORTER)
        }
        set(value) = prefs.edit().putString("wifi_role", value.name).apply()

    var cameraResolution: CameraResolution
        get() {
            val saved = prefs.getString("cam_res", CameraResolution.SD_480P.name)
            return runCatching { CameraResolution.valueOf(saved ?: "") }
                .getOrDefault(CameraResolution.SD_480P)
        }
        set(value) = prefs.edit().putString("cam_res", value.name).apply()

    var targetFps: Int
        get() = prefs.getInt("cam_fps", 10)
        set(value) = prefs.edit().putInt("cam_fps", value).apply()

    var jpegQuality: Int
        get() = prefs.getInt("cam_quality", 75)
        set(value) = prefs.edit().putInt("cam_quality", value).apply()

    var orientationMode: CameraOrientationMode
        get() {
            val saved = prefs.getString("cam_orientation", CameraOrientationMode.AUTO.name)
            return runCatching { CameraOrientationMode.valueOf(saved ?: "") }
                .getOrDefault(CameraOrientationMode.AUTO)
        }
        set(value) = prefs.edit().putString("cam_orientation", value.name).apply()

    var extraRotationDeg: Int
        get() = prefs.getInt("cam_extra_rot", 0)
        set(value) = prefs.edit().putInt("cam_extra_rot", value).apply()
}
