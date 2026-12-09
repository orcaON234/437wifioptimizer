package com.wifioptimizer.app.network

import com.wifioptimizer.app.model.ConnectionStatus
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

class PicarWebSocketClientTest {

    private lateinit var server: MockWebServer
    private lateinit var scope: CoroutineScope

    @Before
    fun setup() {
        server = MockWebServer()
        server.start()
        scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    }

    @After
    fun teardown() {
        scope.cancel()
        runCatching { server.shutdown() }
    }

    @Test
    fun driveCommandsEmergencyStopAndTelemetryEdgeCases() {
        val received = LinkedBlockingQueue<String>()
        val telemetryOut = LinkedBlockingQueue<PicarTelemetry>()
        val connectedLatch = CountDownLatch(1)

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    // Valid telemetry
                    webSocket.send(
                        JSONObject()
                            .put("mode", "AUTO")
                            .put("ultrasonic_cm", 28.5)
                            .put("ack", "Waypoint 2")
                            .toString()
                    )
                    // Negative ultrasonic & blank mode edge case
                    webSocket.send(
                        JSONObject()
                            .put("mode", "")
                            .put("ultrasonic_cm", -1.0)
                            .put("ack", "No echo")
                            .toString()
                    )
                    // Malformed JSON should be safely ignored
                    webSocket.send("not-valid-json{{{")
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    received.put(text)
                }
            })
        )

        val client = PicarWebSocketClient(
            scope = scope,
            reconnectDelayMs = 150L,
            onStatusChanged = { status, _ ->
                if (status == ConnectionStatus.CONNECTED) connectedLatch.countDown()
            },
            onTelemetryReceived = { telemetryOut.put(it) },
        )

        client.connect(server.hostName, server.port)
        assertTrue(connectedLatch.await(5, TimeUnit.SECONDS))

        val hello = JSONObject(received.poll(3, TimeUnit.SECONDS)!!)
        assertEquals("hello", hello.getString("type"))

        val t1 = telemetryOut.poll(3, TimeUnit.SECONDS)!!
        assertEquals("AUTO", t1.roverMode)
        assertEquals(28.5f, t1.ultrasonicCm!!, 0.01f)
        assertEquals("Waypoint 2", t1.ack)

        val t2 = telemetryOut.poll(3, TimeUnit.SECONDS)!!
        assertEquals("READY", t2.roverMode)
        assertNull(t2.ultrasonicCm)
        assertEquals("No echo", t2.ack)

        // Drive command normalization and speed clamping
        assertTrue(client.sendDriveCommand(" LEFT ", speed = 150))
        val driveMsg = JSONObject(received.poll(3, TimeUnit.SECONDS)!!)
        assertEquals("manual_drive", driveMsg.getString("type"))
        assertEquals("left", driveMsg.getString("action"))
        assertEquals(100, driveMsg.getInt("speed"))

        assertTrue(client.sendEmergencyStop())
        val estopMsg = JSONObject(received.poll(3, TimeUnit.SECONDS)!!)
        assertEquals("emergency_stop", estopMsg.getString("type"))

        assertTrue(client.sendRoverMode(" AUTO "))
        val modeMsg = JSONObject(received.poll(3, TimeUnit.SECONDS)!!)
        assertEquals("set_mode", modeMsg.getString("type"))
        assertEquals("auto", modeMsg.getString("mode"))

        client.shutdown()
        assertFalse(client.isConnected())
        assertFalse(client.sendEmergencyStop())
    }
}
