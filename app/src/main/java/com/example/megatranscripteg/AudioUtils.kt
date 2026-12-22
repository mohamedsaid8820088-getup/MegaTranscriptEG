package com.example.megatranscripteg

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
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

    // تشغيل نموذج ten-vad.onnx العصبي الفعلي عبر ONNX Runtime لالتقاط أدق الهمسات
    fun detectVadWindows(tenVadPath: String, samples: FloatArray): List<TimeWindow> {
        val totalSec = samples.size / 16000.0f
        if (totalSec <= 0.25f) return emptyList()
        val modelFile = File(tenVadPath)
        if (!modelFile.exists()) return detectAdaptiveRmsFallback(samples, totalSec)

        return try {
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) }
            val session = env.createSession(tenVadPath, opts)
            val inputNames = session.inputNames.toList()

            val hopSize = 256 // 16ms per frame at 16kHz
            val numFrames = samples.size / hopSize
            val windows = mutableListOf<TimeWindow>()
            var inSpeech = false
            var startFrame = 0
            var silenceFrames = 0

            // تهيئة حالات الذاكرة الداخلية لنموذج TEN-VAD
            val stateTensors = mutableMapOf<String, OnnxTensor>()
            for (name in inputNames) {
                if (name != inputNames.first()) {
                    val info = session.inputInfo[name]?.info as? ai.onnxruntime.TensorInfo
                    val shape = info?.shape?.map { if (it <= 0L) 1L else it }?.toLongArray() ?: longArrayOf(1, 1, 64)
                    val size = shape.reduce { a, b -> a * b }.toInt()
                    stateTensors[name] = OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(size)), shape)
                }
            }

            for (f in 0 until numFrames) {
                val frame = FloatArray(hopSize) { i -> samples[f * hopSize + i] }
                val audioTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(frame), longArrayOf(1, hopSize.toLong()))
                val feeds = mutableMapOf<String, OnnxTensor>(inputNames.first() to audioTensor)
                feeds.putAll(stateTensors)

                val res = session.run(feeds)
                val outVal = res[0].value
                val prob = when (outVal) {
                    is Array<*> -> ((outVal[0] as? FloatArray)?.firstOrNull() ?: 0f)
                    is FloatArray -> outVal.firstOrNull() ?: 0f
                    else -> 0f
                }

                // تحديث الحالات المخفية للإطار التالي
                if (res.size() > 1 && stateTensors.isNotEmpty()) {
                    val stateKeys = stateTensors.keys.toList()
                    for (kIdx in stateKeys.indices) {
                        if (kIdx + 1 < res.size()) {
                            val nextVal = res[kIdx + 1].value
                            if (nextVal is Array<*>) {
                                val flat = flattenFloatArray(nextVal)
                                val oldT = stateTensors[stateKeys[kIdx]]!!
                                val shape = oldT.info.shape
                                oldT.close()
                                stateTensors[stateKeys[kIdx]] = OnnxTensor.createTensor(env, FloatBuffer.wrap(flat), shape)
                            }
                        }
                    }
                }

                audioTensor.close()
                res.close()

                if (prob >= 0.25f) { // عتبة حساسة جداً لالتقاط الهمس البعيد
                    if (!inSpeech) { inSpeech = true; startFrame = max(0, f - 10) }
                    silenceFrames = 0
                } else if (inSpeech) {
                    silenceFrames++
                    if (silenceFrames >= 22) { // ~350ms صمت
                        val sSec = startFrame * 0.016f
                        val eSec = min(totalSec, f * 0.016f)
                        if (eSec - sSec >= 0.22f) windows.add(TimeWindow(sSec, eSec, 0))
                        inSpeech = false; silenceFrames = 0
                    }
                }
            }

            if (inSpeech) {
                val sSec = startFrame * 0.016f
                if (totalSec - sSec >= 0.22f) windows.add(TimeWindow(sSec, totalSec, 0))
            }

            stateTensors.values.forEach { it.close() }
            session.close()
            if (windows.isEmpty()) detectAdaptiveRmsFallback(samples, totalSec) else windows
        } catch (e: Exception) {
            detectAdaptiveRmsFallback(samples, totalSec)
        }
    }

    private fun flattenFloatArray(arr: Any?): FloatArray {
        val list = mutableListOf<Float>()
        fun recurse(obj: Any?) {
            when (obj) {
                is FloatArray -> for (v in obj) list.add(v)
                is Array<*> -> for (item in obj) recurse(item)
            }
        }
        recurse(arr)
        return list.toFloatArray()
    }

    private fun detectAdaptiveRmsFallback(samples: FloatArray, totalSec: Float): List<TimeWindow> {
        val frameLen = 400
        val numFrames = samples.size / frameLen
        if (numFrames == 0) return listOf(TimeWindow(0f, totalSec, 0))
        val rms = FloatArray(numFrames)
        var minRms = Float.MAX_VALUE
        for (f in 0 until numFrames) {
            var sum = 0.0
            for (i in 0 until frameLen) { val v = samples[f * frameLen + i]; sum += v * v }
            val r = sqrt(sum / frameLen).toFloat()
            rms[f] = r
            if (r > 0f && r < minRms) minRms = r
        }
        val thresh = max(0.004f, (if (minRms < Float.MAX_VALUE) minRms else 0.002f) * 2.2f)
        val windows = mutableListOf<TimeWindow>()
        var inSpeech = false; var startFrame = 0; var silenceCount = 0
        for (f in 0 until numFrames) {
            if (rms[f] >= thresh) {
                if (!inSpeech) { inSpeech = true; startFrame = max(0, f - 6) }
                silenceCount = 0
            } else if (inSpeech) {
                silenceCount++
                if (silenceCount >= 14) {
                    val sSec = startFrame * 0.025f; val eSec = min(totalSec, f * 0.025f)
                    if (eSec - sSec >= 0.25f) windows.add(TimeWindow(sSec, eSec, 0))
                    inSpeech = false; silenceCount = 0
                }
            }
        }
        if (inSpeech && totalSec - startFrame * 0.025f >= 0.25f) windows.add(TimeWindow(startFrame * 0.025f, totalSec, 0))
        return if (windows.isEmpty()) listOf(TimeWindow(0f, totalSec, 0)) else windows
    }

    fun formatSrtTime(sec: Float): String {
        val h = (sec / 3600).toInt(); val m = ((sec % 3600) / 60).toInt()
        val s = (sec % 60).toInt(); val ms = ((sec - sec.toInt()) * 1000).toInt()
        return String.format(Locale.US, "%02d:%02d:%02d,%03d", h, m, s, ms)
    }
}
