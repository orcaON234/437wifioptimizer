package com.wifioptimizer.app.network

import com.wifioptimizer.app.model.ConnectionStatus
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Thread-safe WebSocket wrapper with monotonic connection-generation guards so
 * rapid connect/disconnect transitions and stale callbacks cannot race or leak sockets.
 */
class ManagedWebSocket(
    private val scope: CoroutineScope,
    private val reconnectDelayMs: Long = 2500L,
    private val onStatusChanged: (ConnectionStatus, String?) -> Unit,
    private val onOpenCallback: (ManagedWebSocket) -> Unit = {},
    private val onTextMessage: (String) -> Unit = {},
) {
    private val client = OkHttpClient.Builder()
        .pingInterval(10, TimeUnit.SECONDS)
        .connectTimeout(4, TimeUnit.SECONDS)
        .build()

    private val generation = AtomicLong(0L)
    private val isOpen = AtomicBoolean(false)

    @Volatile
    private var activeSocket: WebSocket? = null

    @Volatile
    private var shouldConnect = false

    @Volatile
    private var targetUri: String = ""

    private var reconnectJob: Job? = null

    fun connect(host: String, port: Int) {
        val cleanHost = host.trim()
        if (cleanHost.isEmpty() || cleanHost.any { it.isWhitespace() } || port !in 1..65535) {
            shouldConnect = false
            generation.incrementAndGet()
            reconnectJob?.cancel()
            activeSocket?.cancel()
            activeSocket = null
            isOpen.set(false)
            onStatusChanged(ConnectionStatus.ERROR, "Invalid host or port ($cleanHost:$port)")
            return
        }

        targetUri = "ws://$cleanHost:$port"
        shouldConnect = true
        reconnectJob?.cancel()
        openSocket()
    }

    fun disconnect() {
        shouldConnect = false
        generation.incrementAndGet()
        reconnectJob?.cancel()
        reconnectJob = null
        val wasOpen = isOpen.getAndSet(false)
        val socket = activeSocket
        activeSocket = null
        if (wasOpen) {
            // Send a graceful RFC 6455 close frame without truncating the stream
            socket?.close(1000, "User disconnected")
        } else {
            // Still in handshake: cancel immediately so onOpen cannot fire later
            socket?.cancel()
        }
        onStatusChanged(ConnectionStatus.DISCONNECTED, null)
    }

    fun shutdown() {
        disconnect()
        client.dispatcher.executorService.shutdown()
        client.connectionPool.evictAll()
    }

    fun isConnected(): Boolean = isOpen.get() && activeSocket != null

    fun sendText(text: String): Boolean {
        val ws = activeSocket ?: return false
        if (!isOpen.get()) return false
        return ws.send(text)
    }

    fun sendBytes(bytes: ByteString, maxQueueBytes: Long = 1_500_000L): Boolean {
        val ws = activeSocket ?: return false
        if (!isOpen.get()) return false
        if (ws.queueSize() > maxQueueBytes) {
            return false
        }
        return ws.send(bytes)
    }

    private fun openSocket() {
        val gen = generation.incrementAndGet()
        isOpen.set(false)
        activeSocket?.cancel()
        activeSocket = null

        val request = try {
            Request.Builder().url(targetUri).build()
        } catch (e: IllegalArgumentException) {
            shouldConnect = false
            onStatusChanged(ConnectionStatus.ERROR, "Invalid URL: ${e.message}")
            return
        }

        onStatusChanged(ConnectionStatus.CONNECTING, null)

        val socket = client.newWebSocket(request, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                if (generation.get() != gen || !shouldConnect) {
                    webSocket.close(1000, "Stale connection")
                    return
                }
                activeSocket = webSocket
                isOpen.set(true)
                onStatusChanged(ConnectionStatus.CONNECTED, null)
                onOpenCallback(this@ManagedWebSocket)
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                if (generation.get() != gen) return
                onTextMessage(text)
            }

            override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                if (generation.get() != gen) return
                isOpen.set(false)
                webSocket.close(1000, null)
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                if (generation.get() != gen) return
                isOpen.set(false)
                if (activeSocket === webSocket) activeSocket = null
                if (shouldConnect) {
                    scheduleReconnect(gen, "Closed: ${reason.ifBlank { "code $code" }}")
                } else {
                    onStatusChanged(ConnectionStatus.DISCONNECTED, null)
                }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                if (generation.get() != gen) return
                isOpen.set(false)
                if (activeSocket === webSocket) activeSocket = null
                if (shouldConnect) {
                    scheduleReconnect(gen, t.message ?: "Connection failed")
                } else {
                    onStatusChanged(ConnectionStatus.DISCONNECTED, null)
                }
            }
        })

        // Store immediately so disconnect() during CONNECTING cancels the handshake
        if (generation.get() == gen && shouldConnect) {
            activeSocket = socket
        } else {
            socket.cancel()
        }
    }

    private fun scheduleReconnect(gen: Long, error: String) {
        onStatusChanged(ConnectionStatus.ERROR, error)
        if (reconnectJob?.isActive == true) return
        reconnectJob = scope.launch {
            delay(reconnectDelayMs)
            if (shouldConnect && generation.get() == gen) {
                openSocket()
            }
        }
    }
}
