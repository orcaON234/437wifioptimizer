package com.wifioptimizer.app.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.wifioptimizer.app.model.CameraResolution
import java.io.ByteArrayOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class FloorplanCameraController(
    private val context: Context,
    private val onFrameEncoded: (jpegBytes: ByteArray, fps: Float, uprightAspectRatio: Float) -> Unit,
    private val onSnapshotCaptured: (jpegBytes: ByteArray) -> Unit,
    private val onError: (String) -> Unit,
) {
    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private var cameraProvider: ProcessCameraProvider? = null

    @Volatile
    private var desiredActive: Boolean = false

    @Volatile
    private var targetFps: Int = 10

    @Volatile
    private var jpegQuality: Int = 75

    @Volatile
    private var extraRotationDeg: Int = 0

    private val snapshotRequested = AtomicBoolean(false)
    private var lastSentTimeMs: Long = 0L
    private var fpsWindowStartMs: Long = 0L
    private var fpsFrameCount: Int = 0
    private var measuredFps: Float = 0f

    fun updateStreamParams(fps: Int, quality: Int) {
        targetFps = fps.coerceIn(1, 20)
        jpegQuality = quality.coerceIn(30, 95)
    }

    fun updateExtraRotation(deg: Int) {
        extraRotationDeg = ((deg % 360) + 360) % 360
    }

    fun requestSnapshot() {
        snapshotRequested.set(true)
    }

    fun start(
        lifecycleOwner: LifecycleOwner,
        previewView: PreviewView,
        resolution: CameraResolution,
    ) {
        desiredActive = true
        lastSentTimeMs = 0L
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (!desiredActive) return@addListener
            try {
                val provider = future.get()
                cameraProvider = provider

                val targetSize = Size(resolution.width, resolution.height)
                val resolutionSelector = ResolutionSelector.Builder()
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            targetSize,
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                        )
                    )
                    .build()

                val preview = Preview.Builder()
                    .setResolutionSelector(resolutionSelector)
                    .build()
                    .also { it.surfaceProvider = previewView.surfaceProvider }

                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(resolutionSelector)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                    .also { analyzer ->
                        analyzer.setAnalyzer(analysisExecutor) { image ->
                            processFrame(image)
                        }
                    }

                provider.unbindAll()
                provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analysis,
                )
            } catch (e: Exception) {
                onError("Camera start failed: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun stop() {
        desiredActive = false
        cameraProvider?.unbindAll()
        measuredFps = 0f
        fpsFrameCount = 0
        fpsWindowStartMs = 0L
    }

    fun shutdown() {
        stop()
        analysisExecutor.shutdown()
    }

    private fun processFrame(image: ImageProxy) {
        try {
            val nowMs = System.currentTimeMillis()
            val minIntervalMs = 1000L / targetFps.coerceAtLeast(1)
            val isSnapshot = snapshotRequested.getAndSet(false)

            if (!isSnapshot && nowMs - lastSentTimeMs < minIntervalMs) {
                return
            }

            val totalRotation = ((image.imageInfo.rotationDegrees + extraRotationDeg) % 360 + 360) % 360
            val jpegBytes = imageProxyToJpeg(image, jpegQuality, totalRotation) ?: return
            lastSentTimeMs = nowMs

            val uprightW = if (totalRotation == 90 || totalRotation == 270) image.height else image.width
            val uprightH = if (totalRotation == 90 || totalRotation == 270) image.width else image.height
            val uprightAspectRatio = (uprightW.toFloat() / uprightH.toFloat()).coerceIn(0.4f, 2.5f)

            if (fpsWindowStartMs == 0L) {
                fpsWindowStartMs = nowMs
            }
            fpsFrameCount++
            val elapsed = nowMs - fpsWindowStartMs
            if (elapsed >= 1000L) {
                measuredFps = fpsFrameCount * 1000f / elapsed
                fpsFrameCount = 0
                fpsWindowStartMs = nowMs
            }

            if (isSnapshot) {
                onSnapshotCaptured(jpegBytes)
            }
            onFrameEncoded(jpegBytes, measuredFps, uprightAspectRatio)
        } catch (e: Exception) {
            onError("Frame encode error: ${e.message}")
        } finally {
            image.close()
        }
    }

    private fun imageProxyToJpeg(image: ImageProxy, quality: Int, rotation: Int): ByteArray? {
        val nv21 = yuv420ToNv21(image) ?: return null
        val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        val rawOut = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), quality, rawOut)
        val rawJpeg = rawOut.toByteArray()

        if (rotation == 0) {
            return rawJpeg
        }

        val bitmap = BitmapFactory.decodeByteArray(rawJpeg, 0, rawJpeg.size) ?: return rawJpeg
        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) {
            bitmap.recycle()
        }
        val rotatedOut = ByteArrayOutputStream()
        rotated.compress(Bitmap.CompressFormat.JPEG, quality, rotatedOut)
        rotated.recycle()
        return rotatedOut.toByteArray()
    }

    private fun yuv420ToNv21(image: ImageProxy): ByteArray? {
        if (image.planes.size < 3) return null
        val width = image.width
        val height = image.height
        if (width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0) return null
        val ySize = width * height
        val uvSize = width * height / 2
        val nv21 = ByteArray(ySize + uvSize)

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuffer = yPlane.buffer
        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride

        var pos = 0
        if (yPixelStride == 1 && yRowStride == width) {
            yBuffer.get(nv21, 0, ySize)
            pos = ySize
        } else {
            val rowBuf = ByteArray(yRowStride)
            for (row in 0 until height) {
                yBuffer.position(row * yRowStride)
                val toRead = minOf(yRowStride, yBuffer.remaining())
                yBuffer.get(rowBuf, 0, toRead)
                for (col in 0 until width) {
                    nv21[pos++] = rowBuf[col * yPixelStride]
                }
            }
        }

        val chromaHeight = height / 2
        val chromaWidth = width / 2
        val vBuffer = vPlane.buffer
        val uBuffer = uPlane.buffer
        val vRowStride = vPlane.rowStride
        val uRowStride = uPlane.rowStride
        val vPixelStride = vPlane.pixelStride
        val uPixelStride = uPlane.pixelStride

        val vLimit = vBuffer.limit()
        val uLimit = uBuffer.limit()

        for (row in 0 until chromaHeight) {
            for (col in 0 until chromaWidth) {
                val vIdx = row * vRowStride + col * vPixelStride
                val uIdx = row * uRowStride + col * uPixelStride
                nv21[pos++] = if (vIdx < vLimit) vBuffer.get(vIdx) else 128.toByte()
                nv21[pos++] = if (uIdx < uLimit) uBuffer.get(uIdx) else 128.toByte()
            }
        }

        return nv21
    }
}
