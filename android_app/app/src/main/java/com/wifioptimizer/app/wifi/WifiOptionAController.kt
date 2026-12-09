package com.wifioptimizer.app.wifi

import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.net.wifi.WifiInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

data class WifiRssiSample(
    val rssiDbm: Int,
    val ssid: String,
    val bssid: String,
    val linkSpeedMbps: Int?,
)

class WifiOptionAController(
    private val context: Context,
    private val scope: CoroutineScope,
    private val onRssiSample: (WifiRssiSample?) -> Unit,
    private val onHotspotState: (active: Boolean, ssid: String, password: String, note: String) -> Unit,
) {
    private val wifiManager =
        context.applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
    private val connectivityManager =
        context.applicationContext.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager

    private var pollingJob: Job? = null
    private var networkCallback: ConnectivityManager.NetworkCallback? = null
    private var hotspotReservation: WifiManager.LocalOnlyHotspotReservation? = null

    @Volatile
    private var hotspotDesired: Boolean = false

    @Volatile
    private var hotspotStarting: Boolean = false

    @Volatile
    private var latestCallbackWifiInfo: WifiInfo? = null

    fun startRssiPolling(intervalMs: Long = 1000L) {
        stopRssiPolling()
        registerWifiNetworkCallback()
        pollingJob = scope.launch {
            while (isActive) {
                onRssiSample(readCurrentWifiInfo())
                delay(intervalMs)
            }
        }
    }

    fun stopRssiPolling() {
        pollingJob?.cancel()
        pollingJob = null
        unregisterWifiNetworkCallback()
        latestCallbackWifiInfo = null
    }

    @SuppressLint("MissingPermission")
    fun startLocalHotspot() {
        hotspotDesired = true
        if (hotspotReservation != null || hotspotStarting) {
            return
        }
        hotspotStarting = true
        onHotspotState(false, "", "", "Starting Local-Only Hotspot...")
        try {
            wifiManager.startLocalOnlyHotspot(
                object : WifiManager.LocalOnlyHotspotCallback() {
                    override fun onStarted(reservation: WifiManager.LocalOnlyHotspotReservation) {
                        hotspotStarting = false
                        if (!hotspotDesired) {
                            // User toggled OFF while hotspot startup was pending
                            reservation.close()
                            onHotspotState(false, "", "", "Off")
                            return
                        }
                        hotspotReservation = reservation
                        val (ssid, password) = extractCredentials(reservation)
                        onHotspotState(true, ssid, password, "Local-Only Hotspot running")
                    }

                    override fun onStopped() {
                        hotspotStarting = false
                        hotspotReservation = null
                        onHotspotState(false, "", "", "Hotspot stopped")
                    }

                    override fun onFailed(reason: Int) {
                        hotspotStarting = false
                        hotspotReservation = null
                        val reasonMsg = when (reason) {
                            ERROR_NO_CHANNEL -> "No Wi-Fi channel available"
                            ERROR_GENERIC -> "Generic hotspot error"
                            ERROR_INCOMPATIBLE_MODE -> "Incompatible Wi-Fi mode (turn off system hotspot first)"
                            ERROR_TETHERING_DISALLOWED -> "Hotspot disallowed by device policy"
                            else -> "Failed (code $reason)"
                        }
                        onHotspotState(false, "", "", reasonMsg)
                    }
                },
                Handler(Looper.getMainLooper()),
            )
        } catch (e: SecurityException) {
            hotspotStarting = false
            onHotspotState(false, "", "", "Location / Nearby Wi-Fi permission required")
        } catch (e: Exception) {
            hotspotStarting = false
            onHotspotState(false, "", "", "Hotspot error: ${e.message}")
        }
    }

    fun stopLocalHotspot() {
        hotspotDesired = false
        hotspotStarting = false
        hotspotReservation?.close()
        hotspotReservation = null
        onHotspotState(false, "", "", "Off")
    }

    fun openSystemHotspotSettings() {
        val tetherIntent = Intent("android.settings.TETHER_SETTINGS").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val fallbackIntent = Intent(Settings.ACTION_WIRELESS_SETTINGS).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        runCatching { context.startActivity(tetherIntent) }
            .onFailure { context.startActivity(fallbackIntent) }
    }

    @Suppress("DEPRECATION")
    private fun extractCredentials(
        reservation: WifiManager.LocalOnlyHotspotReservation,
    ): Pair<String, String> {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val config = reservation.softApConfiguration
            val ssid = config.ssid ?: "AndroidHotspot"
            val pass = config.passphrase ?: "(open)"
            ssid to pass
        } else {
            val config = reservation.wifiConfiguration
            val ssid = config?.SSID ?: "AndroidHotspot"
            val pass = config?.preSharedKey ?: "(open)"
            ssid to pass
        }
    }

    private fun registerWifiNetworkCallback() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
        val request = NetworkRequest.Builder()
            .addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
            .build()
        val cb = object : ConnectivityManager.NetworkCallback(FLAG_INCLUDE_LOCATION_INFO) {
            override fun onCapabilitiesChanged(network: Network, caps: NetworkCapabilities) {
                latestCallbackWifiInfo = caps.transportInfo as? WifiInfo
            }

            override fun onLost(network: Network) {
                latestCallbackWifiInfo = null
            }
        }
        networkCallback = cb
        runCatching { connectivityManager.registerNetworkCallback(request, cb) }
    }

    private fun unregisterWifiNetworkCallback() {
        val cb = networkCallback ?: return
        networkCallback = null
        runCatching { connectivityManager.unregisterNetworkCallback(cb) }
    }

    @Suppress("DEPRECATION")
    @SuppressLint("MissingPermission")
    private fun readCurrentWifiInfo(): WifiRssiSample? {
        val info: WifiInfo? = try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                latestCallbackWifiInfo ?: wifiManager.connectionInfo
            } else {
                wifiManager.connectionInfo
            }
        } catch (_: SecurityException) {
            null
        }
        if (info == null || info.networkId == -1 || info.rssi <= -127 || info.rssi >= 0) {
            return null
        }
        val rawSsid = info.ssid?.removePrefix("\"")?.removeSuffix("\"") ?: "Unknown"
        val cleanSsid = if (rawSsid == "<unknown ssid>") "Permission/Location Off" else rawSsid
        val bssid = info.bssid ?: "--"
        return WifiRssiSample(
            rssiDbm = info.rssi,
            ssid = cleanSsid,
            bssid = bssid,
            linkSpeedMbps = info.linkSpeed,
        )
    }
}
