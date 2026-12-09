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
import okio.ByteString
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

class PcWebSocketClientTest {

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
    fun connectSendTelemetryFramesAndDisconnectCleanly() {
        val receivedText = LinkedBlockingQueue<String>()
        val receivedBinary = LinkedBlockingQueue<ByteArray>()
        val closedLatch = CountDownLatch(1)

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    webSocket.send(JSONObject().put("status", "Survey Ready").toString())
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    receivedText.put(text)
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    receivedBinary.put(bytes.toByteArray())
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                    closedLatch.countDown()
                }
            })
        )

        val statuses = CopyOnWriteArrayList<ConnectionStatus>()
        val pcMessages = LinkedBlockingQueue<String>()
        val connectedLatch = CountDownLatch(1)
        val disconnectedLatch = CountDownLatch(1)

        val client = PcWebSocketClient(
            scope = scope,
            reconnectDelayMs = 150L,
            onStatusChanged = { status, _ ->
                statuses.add(status)
                if (status == ConnectionStatus.CONNECTED) connectedLatch.countDown()
                if (status == ConnectionStatus.DISCONNECTED) disconnectedLatch.countDown()
            },
            onMessageReceived = { pcMessages.put(it) },
        )

        // Sending before connect must safely return false
        assertFalse(client.sendControlAction("start_survey"))
        assertFalse(client.sendCameraFrame(byteArrayOf(1, 2, 3)))

        client.connect(server.hostName, server.port)
        assertTrue("Expected CONNECTED", connectedLatch.await(5, TimeUnit.SECONDS))
        assertTrue(client.isConnected())

        // Verify hello handshake
        val hello = JSONObject(receivedText.poll(3, TimeUnit.SECONDS)!!)
        assertEquals("hello", hello.getString("type"))
        assertEquals("android_phone", hello.getString("client"))

        // Verify server message parsed
        assertEquals("Survey Ready", pcMessages.poll(3, TimeUnit.SECONDS))

        // Verify RSSI telemetry with whitespace zone fallback
        assertTrue(client.sendRssiTelemetry("   ", -57, "PiCarHotspot", "aa:bb:cc:11:22:33"))
        val rssiMsg = JSONObject(receivedText.poll(3, TimeUnit.SECONDS)!!)
        assertEquals("rssi_telemetry", rssiMsg.getString("type"))
        assertEquals("zone_1", rssiMsg.getString("zone"))
        assertEquals(-57, rssiMsg.getJSONObject("rssi_dbm").getInt("zone_1"))

        // Verify empty frame rejected and non-empty binary JPEG forwarded
        assertFalse(client.sendCameraFrame(ByteArray(0)))
        val fakeJpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x01, 0x02, 0xFF.toByte(), 0xD9.toByte())
        assertTrue(client.sendCameraFrame(fakeJpeg))
        assertArrayEquals(fakeJpeg, receivedBinary.poll(3, TimeUnit.SECONDS))

        // Verify control message
        assertTrue(client.sendControlAction("calibrate_floorplan"))
        val ctrlMsg = JSONObject(receivedText.poll(3, TimeUnit.SECONDS)!!)
        assertEquals("control", ctrlMsg.getString("type"))
        assertEquals("calibrate_floorplan", ctrlMsg.getString("action"))

        // Clean disconnect
        client.disconnect()
        assertTrue("Expected DISCONNECTED", disconnectedLatch.await(3, TimeUnit.SECONDS))
        assertTrue("Expected server close", closedLatch.await(3, TimeUnit.SECONDS))
        assertFalse(client.isConnected())
        assertFalse(client.sendControlAction("after_disconnect"))

        client.shutdown()
    }

    @Test
    fun invalidHostAndPortRejectedWithoutReconnect() {
        val statuses = CopyOnWriteArrayList<Pair<ConnectionStatus, String?>>()
        val client = PcWebSocketClient(
            scope = scope,
            reconnectDelayMs = 100L,
            onStatusChanged = { s, err -> statuses.add(s to err) },
            onMessageReceived = {},
        )

        client.connect("   ", 8765)
        client.connect("192.168.1.100", 0)
        client.connect("bad host", 8765)
        client.connect("192.168.1.100", 70000)

        Thread.sleep(250)
        assertEquals(4, statuses.size)
        assertTrue(statuses.all { it.first == ConnectionStatus.ERROR })
        assertFalse(client.isConnected())
        client.shutdown()
    }

    @Test
    fun disconnectDuringHandshakePreventsStaleOpen() {
        val statuses = CopyOnWriteArrayList<ConnectionStatus>()
        val serverOpened = CountDownLatch(1)

        // Never answer upgrade quickly, or connect & immediately cancel before open
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    serverOpened.countDown()
                }
            }).setHeadersDelay(500, TimeUnit.MILLISECONDS)
        )

        val client = PcWebSocketClient(
            scope = scope,
            reconnectDelayMs = 100L,
            onStatusChanged = { s, _ -> statuses.add(s) },
            onMessageReceived = {},
        )

        client.connect(server.hostName, server.port)
        // Immediately disconnect while CONNECTING
        client.disconnect()

        Thread.sleep(800)
        assertFalse("Must never report CONNECTED after early disconnect", statuses.contains(ConnectionStatus.CONNECTED))
        assertEquals(ConnectionStatus.DISCONNECTED, statuses.last())
        assertFalse(client.isConnected())
        client.shutdown()
    }

    @Test
    fun rapidReconnectIgnoresStaleFailureAndAutoReconnectsOnDrop() {
        val secondConnected = CountDownLatch(1)
        val reconnectedLatch = CountDownLatch(1)
        val firstDropSocket = LinkedBlockingQueue<WebSocket>()

        // Connection 1 (slow failure / aborted)
        server.enqueue(MockResponse().setResponseCode(500).setHeadersDelay(350, TimeUnit.MILLISECONDS))
        // Connection 2 (succeeds, then server drops it)
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    firstDropSocket.put(webSocket)
                    secondConnected.countDown()
                }
            })
        )
        // Connection 3 (auto-reconnect after server drop)
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    reconnectedLatch.countDown()
                }
            })
        )

        val statuses = CopyOnWriteArrayList<ConnectionStatus>()
        val client = PcWebSocketClient(
            scope = scope,
            reconnectDelayMs = 150L,
            onStatusChanged = { s, _ -> statuses.add(s) },
            onMessageReceived = {},
        )

        // Rapid connect -> disconnect -> connect race
        client.connect(server.hostName, server.port)
        client.disconnect()
        client.connect(server.hostName, server.port)

        assertTrue("Second connection should succeed", secondConnected.await(5, TimeUnit.SECONDS))
        Thread.sleep(450) // Ensure stale connection 1 failure has fired and been ignored
        assertTrue("Client should still be connected", client.isConnected())

        // Now force server-side drop on connection 2 -> should auto-reconnect (connection 3)
        firstDropSocket.poll(2, TimeUnit.SECONDS)!!.close(1011, "Server restart")
        assertTrue("Client should auto-reconnect", reconnectedLatch.await(5, TimeUnit.SECONDS))

        client.disconnect()
        Thread.sleep(250)
        assertEquals(ConnectionStatus.DISCONNECTED, statuses.last())
        client.shutdown()
    }
}
