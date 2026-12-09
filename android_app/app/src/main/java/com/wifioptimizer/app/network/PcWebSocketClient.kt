package com.wifioptimizer.app.network

import com.wifioptimizer.app.model.ConnectionStatus
import kotlinx.coroutines.CoroutineScope
import okio.ByteString.Companion.toByteString
import org.json.JSONObject

class PcWebSocketClient(
    scope: CoroutineScope,
    reconnectDelayMs: Long = 2500L,
    onStatusChanged: (ConnectionStatus, String?) -> Unit,
    onMessageReceived: (String) -> Unit,
) {
    private val socket = ManagedWebSocket(
        scope = scope,
        reconnectDelayMs = reconnectDelayMs,
        onStatusChanged = onStatusChanged,
        onOpenCallback = { ws ->
            val hello = JSONObject().apply {
                put("type", "hello")
                put("client", "android_phone")
                put("timestamp", System.currentTimeMillis() / 1000.0)
            }
            ws.sendText(hello.toString())
        },
        onTextMessage = { text ->
            val summary = runCatching {
                val obj = JSONObject(text)
                obj.optString("status", obj.optString("message", text))
            }.getOrDefault(text)
            onMessageReceived(summary)
        },
    )

    fun connect(host: String, port: Int) = socket.connect(host, port)

    fun disconnect() = socket.disconnect()

    fun shutdown() = socket.shutdown()

    fun isConnected(): Boolean = socket.isConnected()

    fun sendJson(payload: JSONObject): Boolean = socket.sendText(payload.toString())

    fun sendCameraFrame(jpegBytes: ByteArray): Boolean {
        if (jpegBytes.isEmpty()) return false
        return socket.sendBytes(jpegBytes.toByteString())
    }

    fun sendRssiTelemetry(
        zone: String,
        rssiDbm: Int,
        ssid: String,
        bssid: String,
    ): Boolean {
        val cleanZone = zone.trim().ifEmpty { "zone_1" }
        val payload = JSONObject().apply {
            put("type", "rssi_telemetry")
            put("timestamp", System.currentTimeMillis() / 1000.0)
            put("source", "phone_app")
            put("zone", cleanZone)
            put("ssid", ssid)
            put("bssid", bssid)
            put("rssi_dbm", JSONObject().apply {
                put(cleanZone, rssiDbm)
            })
        }
        return sendJson(payload)
    }

    fun sendControlAction(action: String): Boolean {
        val payload = JSONObject().apply {
            put("type", "control")
            put("action", action)
            put("timestamp", System.currentTimeMillis() / 1000.0)
        }
        return sendJson(payload)
    }
}
