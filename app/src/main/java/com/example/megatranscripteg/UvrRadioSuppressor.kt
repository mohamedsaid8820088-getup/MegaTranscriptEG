package com.example.megatranscripteg

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.*

class UvrRadioSuppressor(private val modelPath: String) {
    private val nFft = 6144
    private val hopLength = 1024
    private val dimF = 3072
    private val dimT = 256
    private val window = FloatArray(nFft) { i -> (0.5 * (1.0 - cos(2.0 * PI * i / nFft))).toFloat() }

    // تمرير مزدوج: المرة الأولى لعزل الإذاعة، والثانية لفك اشتباك الأصوات البشرية المتداخلة
    fun dualPassSeparation(input44kStereo: File, output44kMono: File, passes: Int = 1): Boolean {
        val pcmStereo = readWavStereoFloat(input44kStereo) ?: return false
        var left = pcmStereo.first; var right = pcmStereo.second
        val totalSamples = left.size; if (totalSamples == 0) return false

        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2); setMemoryPatternOptimization(false)
        }
        val session = env.createSession(modelPath, opts)
        val inputName = session.inputNames.first()

        try {
            for (pass in 1..passes) {
                val res = runSinglePass(env, session, inputName, left, right)
                left = res.first; right = res.second
            }
            val monoOut = FloatArray(totalSamples) { i -> (left[i] + right[i]) * 0.5f }
            writeWavMono16(output44kMono, monoOut, 44100)
            return true
        } finally { session.close() }
    }

    private fun runSinglePass(
        env: OrtEnvironment, session: OrtSession, inputName: String,
        left: FloatArray, right: FloatArray
    ): Pair<FloatArray, FloatArray> {
        val totalSamples = left.size
        val chunkSamples = (dimT - 1) * hopLength
        val outLeft = FloatArray(totalSamples); val outRight = FloatArray(totalSamples)
        val normBuffer = FloatArray(totalSamples)

        var pos = 0
        while (pos < totalSamples) {
            val end = min(pos + chunkSamples, totalSamples)
            val segL = FloatArray(chunkSamples); val segR = FloatArray(chunkSamples)
            for (i in 0 until (end - pos)) { segL[i] = left[pos + i]; segR[i] = right[pos + i] }

            val tensorData = FloatArray(1 * 4 * dimF * dimT)
            computeStft(segL, tensorData, 0); computeStft(segR, tensorData, 2)

            val tensor = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(tensorData), longArrayOf(1, 4, dimF.toLong(), dimT.toLong())
            )
            val result = session.run(mapOf(inputName to tensor))
            @Suppress("UNCHECKED_CAST")
            val outArr = result[0].value as Array<Array<Array<FloatArray>>>
            val outSpec = outArr[0]

            val vocL = computeIstft(outSpec[0], outSpec[1], chunkSamples)
            val vocR = computeIstft(outSpec[2], outSpec[3], chunkSamples)

            for (i in 0 until (end - pos)) {
                outLeft[pos + i] += vocL[i]; outRight[pos + i] += vocR[i]; normBuffer[pos + i] += 1.0f
            }
            tensor.close(); result.close()
            pos += (chunkSamples / 2)
        }
        for (i in 0 until totalSamples) {
            val div = if (normBuffer[i] > 0f) normBuffer[i] else 1f
            outLeft[i] /= div; outRight[i] /= div
        }
        return Pair(outLeft, outRight)
    }

    private fun computeStft(signal: FloatArray, tensor: FloatArray, chOffset: Int) {
        val padded = FloatArray(signal.size + nFft)
        System.arraycopy(signal, 0, padded, nFft / 2, signal.size)
        val real = FloatArray(nFft); val imag = FloatArray(nFft)
        for (t in 0 until dimT) {
            val start = t * hopLength
            for (i in 0 until nFft) {
                real[i] = if (start + i < padded.size) padded[start + i] * window[i] else 0f; imag[i] = 0f
            }
            fft6144(real, imag, false)
            for (f in 0 until dimF) {
                tensor[(chOffset * dimF + f) * dimT + t] = real[f]
                tensor[((chOffset + 1) * dimF + f) * dimT + t] = imag[f]
            }
        }
    }

    private fun computeIstft(specR: Array<FloatArray>, specI: Array<FloatArray>, targetLen: Int): FloatArray {
        val out = FloatArray(targetLen + nFft); val winSum = FloatArray(targetLen + nFft)
        val real = FloatArray(nFft); val imag = FloatArray(nFft)
        for (t in 0 until dimT) {
            real.fill(0f); imag.fill(0f)
            for (f in 0 until dimF) {
                real[f] = specR[f][t]; imag[f] = specI[f][t]
                if (f > 0 && f < nFft / 2) { real[nFft - f] = specR[f][t]; imag[nFft - f] = -specI[f][t] }
            }
            fft6144(real, imag, true)
            val start = t * hopLength
            for (i in 0 until nFft) {
                if (start + i < out.size) { out[start + i] += real[i] * window[i]; winSum[start + i] += window[i] * window[i] }
            }
        }
        val res = FloatArray(targetLen); val offset = nFft / 2
        for (i in 0 until targetLen) { val w = winSum[offset + i]; res[i] = if (w > 1e-6f) out[offset + i] / w else out[offset + i] }
        return res
    }

    private fun fft6144(real: FloatArray, imag: FloatArray, inverse: Boolean) {
        val n = real.size; val m = n / 3
        val r0 = FloatArray(m); val i0 = FloatArray(m); val r1 = FloatArray(m); val i1 = FloatArray(m); val r2 = FloatArray(m); val i2 = FloatArray(m)
        for (k in 0 until m) {
            r0[k] = real[3 * k]; i0[k] = imag[3 * k]; r1[k] = real[3 * k + 1]; i1[k] = imag[3 * k + 1]; r2[k] = real[3 * k + 2]; i2[k] = imag[3 * k + 2]
        }
        fftPow2(r0, i0, inverse); fftPow2(r1, i1, inverse); fftPow2(r2, i2, inverse)
        val sign = if (inverse) 1.0 else -1.0
        val sin120 = (sign * sin(2.0 * PI / 3.0)).toFloat()
        for (k in 0 until m) {
            val a1 = sign * 2.0 * PI * k / n; val a2 = sign * 4.0 * PI * k / n
            val w1r = cos(a1).toFloat(); val w1i = sin(a1).toFloat(); val w2r = cos(a2).toFloat(); val w2i = sin(a2).toFloat()
            val t1r = r1[k] * w1r - i1[k] * w1i; val t1i = r1[k] * w1i + i1[k] * w1r
            val t2r = r2[k] * w2r - i2[k] * w2i; val t2i = r2[k] * w2i + i2[k] * w2r
            val sumR = t1r + t2r; val sumI = t1i + t2i; val diffR = t1r - t2r; val diffI = t1i - t2i
            real[k] = r0[k] + sumR; imag[k] = i0[k] + sumI
            val cR = r0[k] - 0.5f * sumR; val cI = i0[k] - 0.5f * sumI
            val sR = -sin120 * diffI; val sI = sin120 * diffR
            real[k + m] = cR + sR; imag[k + m] = cI + sI; real[k + 2 * m] = cR - sR; imag[k + 2 * m] = cI - sI
        }
        if (inverse) { val invN = 1.0f / n; for (k in 0 until n) { real[k] *= invN; imag[k] *= invN } }
    }

    private fun fftPow2(real: FloatArray, imag: FloatArray, inverse: Boolean) {
        val n = real.size; var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) { j = j xor bit; bit = bit shr 1 }
            j = j xor bit
            if (i < j) { val tr = real[i]; real[i] = real[j]; real[j] = tr; val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti }
        }
        var len = 2; val sign = if (inverse) 1.0 else -1.0
        while (len <= n) {
            val half = len shr 1; val ang = sign * 2.0 * PI / len
            val wLenR = cos(ang).toFloat(); val wLenI = sin(ang).toFloat()
            for (i in 0 until n step len) {
                var wR = 1.0f; var wI = 0.0f
                for (k in 0 until half) {
                    val uR = real[i + k]; val uI = imag[i + k]
                    val vR = real[i + k + half] * wR - imag[i + k + half] * wI
                    val vI = real[i + k + half] * wI + imag[i + k + half] * wR
                    real[i + k] = uR + vR; imag[i + k] = uI + vI; real[i + k + half] = uR - vR; imag[i + k + half] = uI - vI
                    val nextWR = wR * wLenR - wI * wLenI; wI = wR * wLenI + wI * wLenR; wR = nextWR
                }
            }
            len = len shl 1
        }
    }

    private fun readWavStereoFloat(file: File): Pair<FloatArray, FloatArray>? {
        val bytes = file.readBytes(); if (bytes.size <= 44) return null
        val buf = ByteBuffer.wrap(bytes, 44, bytes.size - 44).order(ByteOrder.LITTLE_ENDIAN)
        val frames = (bytes.size - 44) / 4; val l = FloatArray(frames); val r = FloatArray(frames)
        for (i in 0 until frames) { l[i] = buf.short.toFloat() / 32768.0f; r[i] = buf.short.toFloat() / 32768.0f }
        return Pair(l, r)
    }

    private fun writeWavMono16(file: File, samples: FloatArray, sr: Int) {
        val dataSize = samples.size * 2
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray()); putInt(36 + dataSize); put("WAVEfmt ".toByteArray())
            putInt(16); putShort(1); putShort(1); putInt(sr); putInt(sr * 2)
            putShort(2); putShort(16); put("data".toByteArray()); putInt(dataSize)
        }
        val pcm = ByteBuffer.allocate(dataSize).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) pcm.putShort((max(-1f, min(1f, s)) * 32767f).toInt().toShort())
        FileOutputStream(file).use { it.write(header.array()); it.write(pcm.array()) }
    }
}
