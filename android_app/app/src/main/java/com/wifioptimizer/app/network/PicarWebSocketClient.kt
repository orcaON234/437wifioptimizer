package com.wifioptimizer.app.network

import com.wifioptimizer.app.model.ConnectionStatus
import kotlinx.coroutines.CoroutineScope
import org.json.JSONObject

data class PicarTelemetry(
    val roverMode: String,
    val ultrasonicCm: Float?,
    val ack: String,
)

class PicarWebSocketClient(
    scope: CoroutineScope,
    reconnectDelayMs: Long = 2500L,
    onStatusChanged: (ConnectionStatus, String?) -> Unit,
    onTelemetryReceived: (PicarTelemetry) -> Unit,
) {
    private val socket = ManagedWebSocket(
        scope = scope,
        reconnectDelayMs = reconnectDelayMs,
        onStatusChanged = onStatusChanged,
        onOpenCallback = { ws ->
            ws.sendText(
                JSONObject().apply {
                    put("type", "hello")
                    put("client", "android_phone")
                }.toString()
            )
        },
        onTextMessage = { text ->
            runCatching {
                val obj = JSONObject(text)
                val mode = obj.optString("mode", "READY").trim().uppercase().ifBlank { "READY" }
                val ultrasonic = if (obj.has("ultrasonic_cm") && !obj.isNull("ultrasonic_cm")) {
                    val value = obj.getDouble("ultrasonic_cm").toFloat()
                    if (value.isFinite() && value >= 0f) value else null
                } else {
                    null
                }
                val ack = obj.optString("ack", "Heartbeat")
                onTelemetryReceived(PicarTelemetry(mode, ultrasonic, ack))
            }
        },
    )

    fun connect(host: String, port: Int) = socket.connect(host, port)

    fun disconnect() = socket.disconnect()

    fun shutdown() = socket.shutdown()

    fun isConnected(): Boolean = socket.isConnected()

    fun sendDriveCommand(action: String, speed: Int = 35): Boolean {
        val payload = JSONObject().apply {
            put("type", "manual_drive")
            put("action", action.trim().lowercase())
            put("speed", speed.coerceIn(0, 100))
            put("timestamp", System.currentTimeMillis() / 1000.0)
        }
        return socket.sendText(payload.toString())
    }

    fun sendEmergencyStop(): Boolean {
        val payload = JSONObject().apply {
            put("type", "emergency_stop")
            put("timestamp", System.currentTimeMillis() / 1000.0)
        }
        return socket.sendText(payload.toString())
    }

    fun sendRoverMode(mode: String): Boolean {
        val payload = JSONObject().apply {
            put("type", "set_mode")
            put("mode", mode.trim().lowercase())
            put("timestamp", System.currentTimeMillis() / 1000.0)
        }
        return socket.sendText(payload.toString())
    }
}
