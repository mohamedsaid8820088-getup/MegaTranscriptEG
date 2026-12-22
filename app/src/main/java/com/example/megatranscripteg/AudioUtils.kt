package com.example.megatranscripteg

import com.k2fsa.sherpa.onnx.*
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.max
import kotlin.math.min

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

    fun detectVadWindows(tenVadPath: String, samples: FloatArray): List<TimeWindow> {
        val totalSec = samples.size / 16000.0f
        if (!File(tenVadPath).exists()) return buildFixedWindows(totalSec, 15.0f)
        return try {
            val vadConfig = VadModelConfig(
                tenVad = TenVadModelConfig(
                    model = tenVadPath, threshold = 0.28f, // حساسية فائقة لالتقاط الهمس البعيد جداً
                    minSilenceDuration = 0.35f, minSpeechDuration = 0.18f, windowSize = 256
                ),
                sampleRate = 16000, numThreads = 2
            )
            val vad = Vad(config = vadConfig)
            val windows = mutableListOf<TimeWindow>()
            val step = 256; var idx = 0
            while (idx + step <= samples.size) {
                vad.acceptWaveform(samples.copyOfRange(idx, idx + step))
                while (!vad.empty()) {
                    val seg = vad.front()
                    val s = max(0f, (seg.start / 16000.0f) - 0.15f)
                    val e = min(totalSec, ((seg.start + seg.samples.size) / 16000.0f) + 0.15f)
                    if (e - s >= 0.22f) windows.add(TimeWindow(s, e, 0))
                    vad.pop()
                }
                idx += step
            }
            vad.flush()
            while (!vad.empty()) {
                val seg = vad.front()
                val s = max(0f, (seg.start / 16000.0f) - 0.15f)
                val e = min(totalSec, ((seg.start + seg.samples.size) / 16000.0f) + 0.15f)
                if (e - s >= 0.22f) windows.add(TimeWindow(s, e, 0))
                vad.pop()
            }
            vad.release()
            if (windows.isEmpty()) buildFixedWindows(totalSec, 15.0f) else windows
        } catch (e: Exception) { buildFixedWindows(totalSec, 15.0f) }
    }

    private fun buildFixedWindows(totalSec: Float, maxLen: Float): List<TimeWindow> {
        val list = mutableListOf<TimeWindow>(); var cur = 0f
        while (cur < totalSec) {
            val end = min(cur + maxLen, totalSec)
            list.add(TimeWindow(cur, end, 0)); cur = end
        }
        return list
    }

    fun formatSrtTime(sec: Float): String {
        val h = (sec / 3600).toInt(); val m = ((sec % 3600) / 60).toInt()
        val s = (sec % 60).toInt(); val ms = ((sec - sec.toInt()) * 1000).toInt()
        return String.format(Locale.US, "%02d:%02d:%02d,%03d", h, m, s, ms)
    }
}
