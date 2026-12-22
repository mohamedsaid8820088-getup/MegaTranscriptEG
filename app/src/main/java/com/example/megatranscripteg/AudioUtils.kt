package com.example.megatranscripteg

import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class TimeWindow(val startSec: Float, val endSec: Float, val speakerId: Int)

object AudioUtils {
    fun readMono16kFloat(file: File): FloatArray {
        val bytes = file.readBytes()
        if (bytes.size <= 44) return FloatArray(0)
        val buf = ByteBuffer.wrap(bytes, 44, bytes.size - 44).order(ByteOrder.LITTLE_ENDIAN)
        val count = (bytes.size - 44) / 2
        return FloatArray(count) { buf.short.toFloat() / 32768.0f }
    }

    fun writeMono16Bit(file: File, samples: FloatArray, sampleRate: Int) {
        val dataSize = samples.size * 2
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray()); putInt(36 + dataSize); put("WAVEfmt ".toByteArray())
            putInt(16); putShort(1); putShort(1); putInt(sampleRate); putInt(sampleRate * 2)
            putShort(2); putShort(16); put("data".toByteArray()); putInt(dataSize)
        }
        val pcmBuf = ByteBuffer.allocate(dataSize).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) {
            val clamped = max(-1.0f, min(1.0f, s))
            pcmBuf.putShort((clamped * 32767.0f).toInt().toShort())
        }
        FileOutputStream(file).use { out -> out.write(header.array()); out.write(pcmBuf.array()) }
    }

    fun detectVadWindows(@Suppress("UNUSED_PARAMETER") tenVadPath: String, samples: FloatArray): List<TimeWindow> {
        val totalSec = samples.size / 16000.0f
        if (totalSec <= 0.25f) return emptyList()

        val frameLen = 400 // 25ms at 16kHz
        val numFrames = samples.size / frameLen
        if (numFrames == 0) return listOf(TimeWindow(0f, totalSec, 0))

        val rms = FloatArray(numFrames)
        var minRms = Float.MAX_VALUE
        for (f in 0 until numFrames) {
            var sum = 0.0
            val base = f * frameLen
            for (i in 0 until frameLen) {
                val v = samples[base + i]
                sum += v * v
            }
            val r = sqrt(sum / frameLen).toFloat()
            rms[f] = r
            if (r > 0f && r < minRms) minRms = r
        }

        val noiseFloor = if (minRms < Float.MAX_VALUE) minRms else 0.002f
        val speechThresh = max(0.004f, noiseFloor * 2.2f)

        val windows = mutableListOf<TimeWindow>()
        var inSpeech = false
        var startFrame = 0
        var silenceCount = 0

        for (f in 0 until numFrames) {
            if (rms[f] >= speechThresh) {
                if (!inSpeech) {
                    inSpeech = true
                    startFrame = max(0, f - 6)
                }
                silenceCount = 0
            } else if (inSpeech) {
                silenceCount++
                if (silenceCount >= 14) { // 350ms silence split
                    val sSec = startFrame * 0.025f
                    val eSec = min(totalSec, f * 0.025f)
                    if (eSec - sSec >= 0.25f) windows.add(TimeWindow(sSec, eSec, 0))
                    inSpeech = false
                    silenceCount = 0
                }
            }
        }
        if (inSpeech) {
            val sSec = startFrame * 0.025f
            if (totalSec - sSec >= 0.25f) windows.add(TimeWindow(sSec, totalSec, 0))
        }
        return if (windows.isEmpty()) listOf(TimeWindow(0f, totalSec, 0)) else windows
    }

    fun formatSrtTime(sec: Float): String {
        val h = (sec / 3600).toInt(); val m = ((sec % 3600) / 60).toInt()
        val s = (sec % 60).toInt(); val ms = ((sec - sec.toInt()) * 1000).toInt()
        return String.format(Locale.US, "%02d:%02d:%02d,%03d", h, m, s, ms)
    }
}
