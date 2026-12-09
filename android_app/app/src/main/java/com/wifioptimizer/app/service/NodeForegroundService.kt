package com.wifioptimizer.app.service

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.wifioptimizer.app.MainActivity

class NodeForegroundService : Service() {

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }

        val cameraOn = intent?.getBooleanExtra(EXTRA_CAMERA_ON, false) ?: false
        val wifiOn = intent?.getBooleanExtra(EXTRA_WIFI_ON, false) ?: false
        ensureChannel()

        val notification = buildNotification(cameraOn, wifiOn)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val hasCameraPerm = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA,
            ) == PackageManager.PERMISSION_GRANTED

            var serviceType = ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            if (cameraOn && hasCameraPerm) {
                serviceType = serviceType or ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
            }
            startForeground(NOTIFICATION_ID, notification, serviceType)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
        return START_STICKY
    }

    private fun ensureChannel() {
        val manager = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Wi-Fi Optimizer Node",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Keeps camera streaming and Option A Wi-Fi telemetry active"
        }
        manager.createNotificationChannel(channel)
    }

    private fun buildNotification(cameraOn: Boolean, wifiOn: Boolean): Notification {
        val launchIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP
        }
        val pendingIntent = PendingIntent.getActivity(
            this,
            0,
            launchIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        val activeModes = buildList {
            if (cameraOn) add("Camera Source")
            if (wifiOn) add("Wi-Fi Option A")
        }.ifEmpty { listOf("Connected") }.joinToString(" + ")

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Wi-Fi Optimizer Active")
            .setContentText("Running: $activeModes")
            .setSmallIcon(android.R.drawable.stat_sys_data_bluetooth)
            .setContentIntent(pendingIntent)
            .setOngoing(true)
            .build()
    }

    companion object {
        private const val CHANNEL_ID = "wifi_optimizer_node"
        private const val NOTIFICATION_ID = 4371
        private const val ACTION_STOP = "com.wifioptimizer.app.ACTION_STOP"
        private const val EXTRA_CAMERA_ON = "extra_camera_on"
        private const val EXTRA_WIFI_ON = "extra_wifi_on"

        fun sync(context: Context, cameraOn: Boolean, wifiOn: Boolean) {
            if (!cameraOn && !wifiOn) {
                val stopIntent = Intent(context, NodeForegroundService::class.java).apply {
                    action = ACTION_STOP
                }
                context.startService(stopIntent)
                return
            }
            val startIntent = Intent(context, NodeForegroundService::class.java).apply {
                putExtra(EXTRA_CAMERA_ON, cameraOn)
                putExtra(EXTRA_WIFI_ON, wifiOn)
            }
            ContextCompat.startForegroundService(context, startIntent)
        }
    }
}
