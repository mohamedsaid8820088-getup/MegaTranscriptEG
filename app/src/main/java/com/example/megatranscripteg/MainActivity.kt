package com.example.megatranscripteg

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.PowerManager
import android.provider.Settings
import android.widget.Button
import android.widget.ProgressBar
import android.widget.TextView
import androidx.appcompat.widget.SwitchCompat
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.arthenica.ffmpegkit.FFmpegKit
import com.arthenica.ffmpegkit.FFprobeKit
import com.arthenica.ffmpegkit.ReturnCode
import com.k2fsa.sherpa.onnx.*
import kotlinx.coroutines.*
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit

class MainActivity : AppCompatActivity() {

    private lateinit var tvModelsStatus: TextView
    private lateinit var tvOutput: TextView
    private lateinit var btnPickAudio: Button
    private lateinit var btnProcess: Button
    private lateinit var progressEngine: ProgressBar
    private lateinit var tvPistonBoard: TextView
    private lateinit var swModel1: SwitchCompat
    private lateinit var swModel2: SwitchCompat
    private lateinit var swModel3: SwitchCompat
    private lateinit var swModel4: SwitchCompat
    private lateinit var swUvr: SwitchCompat
    private lateinit var swGtcrn: SwitchCompat
    private lateinit var swDiar: SwitchCompat
    private var lastMergedSrt: File? = null
    private var selectedAudioPath: String? = null
    private var selectedAudioName: String = "audio"

    private val modelsRoot = File("/storage/emulated/0/Download/models")
    private val factoryRoot = File("/storage/emulated/0/Download/AudioFactory_Pro")

    private val uvrModel = File(factoryRoot, "models/UVR-MDX-NET-Voc_FT.onnx")
    private val gtcrnModel = File(modelsRoot, "separation/gtcrn_simple.onnx")
    private val tenVadModel = File(modelsRoot, "diarization/ten-vad.onnx")
    private val pyannoteSegModel = File(modelsRoot, "seg/model.onnx")
    private val speakerEmbModel = File(modelsRoot, "emb/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")

    private val pickAudioLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        uri?.let {
            selectedAudioName = it.lastPathSegment?.substringAfterLast('/')?.substringBeforeLast('.') ?: "record"
            val tempFile = File(cacheDir, "raw_${System.currentTimeMillis()}.m4a")
            contentResolver.openInputStream(it)?.use { input ->
                FileOutputStream(tempFile).use { output -> input.copyTo(output) }
            }
            selectedAudioPath = tempFile.absolutePath
            btnProcess.isEnabled = true
            tvOutput.text = "تم تحميل الملف الأصلي ($selectedAudioName) بأمان دون تعديله. جاهز للتشغيل."
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        tvModelsStatus = findViewById(R.id.tvModelsStatus); tvOutput = findViewById(R.id.tvOutput)
        btnPickAudio = findViewById(R.id.btnPickAudio); btnProcess = findViewById(R.id.btnProcess)
        progressEngine = findViewById(R.id.progressEngine); tvPistonBoard = findViewById(R.id.tvPistonBoard)
        swModel1 = findViewById(R.id.swModel1); swModel2 = findViewById(R.id.swModel2)
        swModel3 = findViewById(R.id.swModel3); swModel4 = findViewById(R.id.swModel4)
        swUvr = findViewById(R.id.swUvr); swGtcrn = findViewById(R.id.swGtcrn); swDiar = findViewById(R.id.swDiar)
        findViewById<Button>(R.id.btnPreset1).setOnClickListener { swModel1.isChecked=true; swModel2.isChecked=false; swModel3.isChecked=false; swModel4.isChecked=false }
        findViewById<Button>(R.id.btnPreset2).setOnClickListener { swModel1.isChecked=true; swModel2.isChecked=true; swModel3.isChecked=false; swModel4.isChecked=false }
        findViewById<Button>(R.id.btnPreset3).setOnClickListener { swModel1.isChecked=true; swModel2.isChecked=true; swModel3.isChecked=true; swModel4.isChecked=false }
        findViewById<Button>(R.id.btnPreset4).setOnClickListener { swModel1.isChecked=true; swModel2.isChecked=true; swModel3.isChecked=true; swModel4.isChecked=true }
        findViewById<Button>(R.id.btnViewMergedSrt).setOnClickListener { lastMergedSrt?.let { if(it.exists()) tvOutput.text = it.readText() } }
        findViewById<Button>(R.id.btnShareResults).setOnClickListener { lastMergedSrt?.let { if(it.exists()) startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply { type="text/plain"; putExtra(Intent.EXTRA_TEXT, it.readText()) }, "مشاركة")) } }
        checkStoragePermission(); scanAllModels()
        btnPickAudio.setOnClickListener { pickAudioLauncher.launch("*/*") }
        btnProcess.setOnClickListener { runStreamingForensicPipeline() }
    }

    private fun checkStoragePermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && !Environment.isExternalStorageManager()) {
            val intent = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION)
            intent.data = Uri.parse("package:$packageName")
            startActivity(intent)
        }
    }

    private fun findModelDirs(keyword: String): List<File> {
        val found = mutableListOf<File>()
        listOf(modelsRoot, factoryRoot).forEach { root ->
            if (root.exists()) root.walkTopDown().maxDepth(3).forEach { dir ->
                if (dir.isDirectory && dir.name.contains(keyword, ignoreCase = true)) found.add(dir)
            }
        }
        return found
    }

    private fun findFirstFile(root: File, ext: String, hint: String = ""): File? {
        if (!root.exists()) return null
        return root.walkTopDown().maxDepth(4).firstOrNull {
            it.isFile && it.name.endsWith(ext, true) && (hint.isEmpty() || it.name.contains(hint, true))
        }
    }

    private fun scanAllModels() {
        val lemuraGguf = findFirstFile(modelsRoot, ".gguf", "lemura")
        val parakeetBin = File(applicationInfo.nativeLibraryDir, "libparakeet.so")
        val egDirs = (findModelDirs("egyptalk") + findModelDirs("fastconformer")).distinctBy { it.canonicalPath }
        val whDirs = findModelDirs("whisper").distinctBy { it.canonicalPath }
        tvModelsStatus.text = """
            معمل Tab A7 الهندسي v5.2 (Dual-UVR + GTCRN + 30s/5s):
            • عزل الإذاعة والتداخل (Dual-UVR): ${if (uvrModel.exists()) "✅" else "❌"} | تنقية الهمس (GTCRN): ${if (swGtcrn.isChecked && gtcrnModel.exists()) "✅" else "❌"}
            • كشف الهمس وفصل المتحدثين: TEN-VAD ${if (tenVadModel.exists()) "✅" else "❌"} | Pyannote+3DSpeaker ${if (speakerEmbModel.exists()) "✅" else "❌"}
            • محرك Lemura GGUF: ${if (lemuraGguf != null) "✅" else "❌"} (Parakeet v0.05: ${if (parakeetBin.exists()) "✅" else "⚠️"})
            • محركات EgypTalk/Conformer: ${egDirs.size} | محركات Whisper: ${whDirs.size}
        """.trimIndent()
    }

    private fun runStreamingForensicPipeline() {
        val rawInput = selectedAudioPath ?: return
        btnProcess.isEnabled = false
        val pm = getSystemService(POWER_SERVICE) as PowerManager
        val wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "MegaTranscriptEG::StreamLock")
        wakeLock.acquire(180 * 60 * 1000L)

        CoroutineScope(Dispatchers.IO).launch {
            try {
                val outDir = File("/storage/emulated/0/Download/MegaTranscript_Results/${selectedAudioName}_${System.currentTimeMillis()}")
                outDir.mkdirs()

                val info = FFprobeKit.getMediaInformation(rawInput).mediaInformation
                val totalDurationSec = info?.duration?.toDoubleOrNull() ?: 30.0
                val chunkLenSec = 20.0; val stepSec = 16.0
                val totalChunks = kotlin.math.ceil(totalDurationSec / stepSec).toInt().coerceAtLeast(1)

                val track1ListFile = File(cacheDir, "t1_list.txt").apply { writeText("") }
                val track2ListFile = File(cacheDir, "t2_list.txt").apply { writeText("") }
                val track3ListFile = File(cacheDir, "t3_list.txt").apply { writeText("") }

                val srtFilesMap = mutableMapOf<String, File>()
                val srtCounters = mutableMapOf<String, Int>()
                val lemuraGguf = findFirstFile(modelsRoot, ".gguf", "lemura")
                val parakeetBin = File(applicationInfo.nativeLibraryDir, "libparakeet.so")
                val nemoDirs = (findModelDirs("egyptalk") + findModelDirs("fastconformer")).distinctBy { it.canonicalPath }
                val whisperDirs = findModelDirs("whisper").distinctBy { it.canonicalPath }

                var offsetSec = 0.0; var chunkIdx = 1
                while (offsetSec < totalDurationSec) {
                    updateLog("⏳ معالجة الشريحة [$chunkIdx / $totalChunks] (${AudioUtils.formatSrtTime(offsetSec.toFloat())})...")

                    val cRaw44k = File(cacheDir, "c_raw44k.wav"); val cVoc44k = File(cacheDir, "c_voc44k.wav")
                    val cClean16k = File(cacheDir, "c_clean16k.wav"); val cStrong16k = File(cacheDir, "c_strong16k.wav")
                    val cFaint16k = File(cacheDir, "c_faint16k.wav")

                    val sliceCmd = "-y -ss $offsetSec -t $chunkLenSec -i \"$rawInput\" -vn -ar 44100 -ac 2 -sample_fmt s16 \"${cRaw44k.absolutePath}\""
                    if (!ReturnCode.isSuccess(FFmpegKit.execute(sliceCmd).returnCode) || !cRaw44k.exists()) break

                    val afterUvrFile = if (swUvr.isChecked && uvrModel.exists()) {
                        val uvr = UvrRadioSuppressor(uvrModel.absolutePath)
                        if (uvr.dualPassSeparation(cRaw44k, cVoc44k)) cVoc44k else cRaw44k
                    } else cRaw44k

                    val prep16kCmd = "-y -i \"${afterUvrFile.absolutePath}\" -ar 16000 -ac 1 -af \"aresample=16000:resampler=soxr:precision=28,highpass=f=85,lowpass=f=3900,afftdn=nf=-24\" \"${cClean16k.absolutePath}\""
                    FFmpegKit.execute(prep16kCmd)

                    var samples = AudioUtils.readMono16kFloat(cClean16k)
                    if (samples.isEmpty()) break

                    if (swGtcrn.isChecked && gtcrnModel.exists()) {
                        samples = applyGtcrnDenoiser(gtcrnModel.absolutePath, samples)
                        AudioUtils.writeMono16Bit(cClean16k, samples, 16000)
                    }

                    val segT1 = File(outDir, ".seg_t1_$chunkIdx.wav")
                    FFmpegKit.execute("-y -i \"${cClean16k.absolutePath}\" -t $stepSec \"${segT1.absolutePath}\"")
                    track1ListFile.appendText("file '${segT1.absolutePath}'\n")

                    val strongCmd = "-y -i \"${cClean16k.absolutePath}\" -af \"agate=threshold=-26dB:ratio=6:attack=10:release=80,alimiter=limit=0.92\" \"${cStrong16k.absolutePath}\""
                    FFmpegKit.execute(strongCmd)
                    val segT2 = File(outDir, ".seg_t2_$chunkIdx.wav")
                    FFmpegKit.execute("-y -i \"${cStrong16k.absolutePath}\" -t $stepSec \"${segT2.absolutePath}\"")
                    track2ListFile.appendText("file '${segT2.absolutePath}'\n")

                    val faintCmd = "-y -i \"${cClean16k.absolutePath}\" -af \"dynaudnorm=f=60:g=17:p=0.95:m=16,speechnorm=e=8.0:r=0.0001:l=1,acompressor=threshold=-38dB:ratio=5:attack=10:release=100\" \"${cFaint16k.absolutePath}\""
                    FFmpegKit.execute(faintCmd)
                    val segT3 = File(outDir, ".seg_t3_$chunkIdx.wav")
                    FFmpegKit.execute("-y -i \"${cFaint16k.absolutePath}\" -t $stepSec \"${segT3.absolutePath}\"")
                    track3ListFile.appendText("file '${segT3.absolutePath}'\n")

                    val boostedSamples = AudioUtils.readMono16kFloat(cFaint16k)
                    val localWindows = extractSpeakerWindows(samples)

                    if (swModel1.isChecked && lemuraGguf != null && parakeetBin.exists()) {
                        val f = srtFilesMap.getOrPut("1_Lemura") { File(outDir, "1_Lemura_Arabic_ASR_Lite.srt").apply { writeText("") } }
                        srtCounters["1_Lemura"] = runParakeetLemura(parakeetBin, lemuraGguf, boostedSamples, localWindows, offsetSec.toFloat(), f, srtCounters.getOrDefault("1_Lemura", 1))
                    }

                    var mIdx = 2
                    for ((idxNemo, dir) in nemoDirs.withIndex()) {
                        if ((idxNemo == 0 && !swModel2.isChecked) || (idxNemo >= 1 && !swModel3.isChecked)) continue
                        val onnx = findFirstFile(dir, ".onnx"); val tokens = findFirstFile(dir, "tokens.txt")
                        if (onnx != null && tokens != null) {
                            val key = "${mIdx}_${dir.name.replace(Regex("[^a-zA-Z0-9_-]"), "_")}"
                            val f = srtFilesMap.getOrPut(key) { File(outDir, "$key.srt").apply { writeText("") } }
                            srtCounters[key] = decodeNemoStrict(onnx.absolutePath, tokens.absolutePath, boostedSamples, localWindows, offsetSec.toFloat(), f, srtCounters.getOrDefault(key, 1))
                            mIdx++
                        }
                    }

                    for (dir in whisperDirs) {
                        if (!swModel4.isChecked) continue
                        val enc = findFirstFile(dir, ".onnx", "encoder"); val dec = findFirstFile(dir, ".onnx", "decoder"); val tokens = findFirstFile(dir, "tokens.txt")
                        if (enc != null && dec != null && tokens != null) {
                            val key = "${mIdx}_${dir.name.replace(Regex("[^a-zA-Z0-9_-]"), "_")}"
                            val f = srtFilesMap.getOrPut(key) { File(outDir, "$key.srt").apply { writeText("") } }
                            srtCounters[key] = decodeWhisperStrict(enc.absolutePath, dec.absolutePath, tokens.absolutePath, boostedSamples, localWindows, offsetSec.toFloat(), f, srtCounters.getOrDefault(key, 1))
                            mIdx++
                        }
                    }

                    listOf(cRaw44k, cVoc44k, cClean16k, cStrong16k, cFaint16k).forEach { it.delete() }
                    System.gc(); offsetSec += stepSec; chunkIdx++
                }

                updateLog("⏳ تجميع المسارات الصوتية الثلاثة النهائية...")
                val finalTrack1 = File(outDir, "1_Radio_Suppressed_Vocals.wav")
                val finalTrack2 = File(outDir, "2_Strong_Loud_Voices.wav")
                val finalTrack3 = File(outDir, "3_Faint_Whisper_Voices.wav")

                FFmpegKit.execute("-y -f concat -safe 0 -i \"${track1ListFile.absolutePath}\" -c copy \"${finalTrack1.absolutePath}\"")
                FFmpegKit.execute("-y -f concat -safe 0 -i \"${track2ListFile.absolutePath}\" -c copy \"${finalTrack2.absolutePath}\"")
                FFmpegKit.execute("-y -f concat -safe 0 -i \"${track3ListFile.absolutePath}\" -c copy \"${finalTrack3.absolutePath}\"")

                outDir.listFiles { f -> f.name.startsWith(".seg_t") }?.forEach { it.delete() }
                listOf(track1ListFile, track2ListFile, track3ListFile).forEach { it.delete() }

                val finalMsg = StringBuilder("✅ اكتملت المعالجة الشاملة بنجاح!\n• الملف الأصلي محفوظ دون أي مساس.\n\n")
                finalMsg.append("🎧 المسارات الصوتية:\n1. ${finalTrack1.name}\n2. ${finalTrack2.name}\n3. ${finalTrack3.name}\n\n")
                finalMsg.append("📝 ملفات SRT المستقلة: ${srtFilesMap.size} ملفات\n📂 المسار: ${outDir.absolutePath}")
                updateLog(finalMsg.toString())
            } catch (e: Exception) { updateLog("⚠️ خطأ: ${e.message}") }
            finally { if (wakeLock.isHeld) wakeLock.release(); withContext(Dispatchers.Main) { btnProcess.isEnabled = true } }
        }
    }

    private fun applyGtcrnDenoiser(modelPath: String, samples: FloatArray): FloatArray {
        return try {
            val cfg = OfflineSpeechDenoiserModelConfig(
                gtcrn = OfflineSpeechDenoiserGtcrnModelConfig(model = modelPath),
                numThreads = 2, provider = "cpu"
            )
            val denoiser = OfflineSpeechDenoiser(config = OfflineSpeechDenoiserConfig(model = cfg))
            val res = denoiser.run(samples, 16000); denoiser.release(); res.samples
        } catch (e: Exception) { samples }
    }

    private fun extractSpeakerWindows(samples: FloatArray): List<TimeWindow> {
        if (swDiar.isChecked && pyannoteSegModel.exists() && speakerEmbModel.exists()) {
            try {
                val cfg = OfflineSpeakerDiarizationConfig(
                    segmentation = OfflineSpeakerSegmentationModelConfig(
                        pyannote = OfflineSpeakerSegmentationPyannoteModelConfig(model = pyannoteSegModel.absolutePath), numThreads = 2
                    ),
                    embedding = SpeakerEmbeddingExtractorConfig(model = speakerEmbModel.absolutePath, numThreads = 2),
                    clustering = FastClusteringConfig(numClusters = -1, threshold = 0.65f),
                    minDurationOn = 0.18f, minDurationOff = 0.30f
                )
                val sd = OfflineSpeakerDiarization(config = cfg)
                val segs = sd.process(samples).toList(); sd.release()
                if (segs.isNotEmpty()) return segs.map { TimeWindow(it.start, it.end, it.speaker) }
            } catch (_: Exception) {}
        }
        return AudioUtils.detectVadWindows(tenVadModel.absolutePath, samples)
    }

    private fun runParakeetLemura(bin: File, gguf: File, samples: FloatArray, windows: List<TimeWindow>, baseOffsetSec: Float, outFile: File, startIdx: Int): Int {
        var idx = startIdx
        for (w in windows) {
            if (w.startSec >= 16.0f) continue
            val sIdx = maxOf(0, (w.startSec * 16000).toInt()); val eIdx = minOf(samples.size, (w.endSec * 16000).toInt())
            if (eIdx - sIdx < 1600) continue
            val chunkWav = File(cacheDir, "lemura_seg.wav")
            AudioUtils.writeMono16Bit(chunkWav, samples.copyOfRange(sIdx, eIdx), 16000)
            try {
                val pb = ProcessBuilder(bin.absolutePath, "-m", gguf.absolutePath, "-f", chunkWav.absolutePath, "-t", "4")
                pb.redirectErrorStream(true); val proc = pb.start(); proc.waitFor(45, TimeUnit.SECONDS)
                val rawOut = proc.inputStream.bufferedReader().readText().trim()
                val cleanLine = rawOut.lines().lastOrNull { it.isNotBlank() && !it.startsWith("[") && !it.contains("load") }?.trim() ?: ""
                if (cleanLine.isNotEmpty()) {
                    outFile.appendText("$idx\n${AudioUtils.formatSrtTime(baseOffsetSec + w.startSec)} --> ${AudioUtils.formatSrtTime(baseOffsetSec + w.endSec)}\n[المتحدث ${w.speakerId + 1}] $cleanLine\n\n")
                    idx++
                }
            } catch (_: Exception) {}
            chunkWav.delete()
        }
        return idx
    }

    private fun decodeNemoStrict(modelPath: String, tokensPath: String, samples: FloatArray, windows: List<TimeWindow>, baseOffsetSec: Float, outFile: File, startIdx: Int): Int {
        var idx = startIdx
        try {
            val recognizer = OfflineRecognizer(
                config = OfflineRecognizerConfig(
                    featConfig = FeatureConfig(sampleRate = 16000, featureDim = 80),
                    modelConfig = OfflineModelConfig(nemo = OfflineNemoEncDecCtcModelConfig(model = modelPath), tokens = tokensPath, numThreads = 2),
                    decodingMethod = "greedy_search", blankPenalty = 0.0f
                )
            )
            for (w in windows) {
                if (w.startSec >= 16.0f) continue
                val sIdx = maxOf(0, (w.startSec * 16000).toInt()); val eIdx = minOf(samples.size, (w.endSec * 16000).toInt())
                if (eIdx - sIdx < 1600) continue
                val stream = recognizer.createStream(); stream.acceptWaveform(samples.copyOfRange(sIdx, eIdx), 16000); recognizer.decode(stream)
                val text = recognizer.getResult(stream).text.trim(); stream.release()
                if (text.isNotEmpty()) {
                    outFile.appendText("$idx\n${AudioUtils.formatSrtTime(baseOffsetSec + w.startSec)} --> ${AudioUtils.formatSrtTime(baseOffsetSec + w.endSec)}\n[المتحدث ${w.speakerId + 1}] $text\n\n")
                    idx++
                }
            }
            recognizer.release()
        } catch (_: Exception) {}
        return idx
    }

    private fun decodeWhisperStrict(encPath: String, decPath: String, tokensPath: String, samples: FloatArray, windows: List<TimeWindow>, baseOffsetSec: Float, outFile: File, startIdx: Int): Int {
        var idx = startIdx
        try {
            val recognizer = OfflineRecognizer(
                config = OfflineRecognizerConfig(
                    featConfig = FeatureConfig(sampleRate = 16000, featureDim = 80),
                    modelConfig = OfflineModelConfig(
                        whisper = OfflineWhisperModelConfig(encoder = encPath, decoder = decPath, language = "ar", task = "transcribe", tailPaddings = 800),
                        tokens = tokensPath, numThreads = 2
                    ),
                    decodingMethod = "greedy_search"
                )
            )
            for (w in windows) {
                if (w.startSec >= 16.0f) continue
                val sIdx = maxOf(0, (w.startSec * 16000).toInt()); val eIdx = minOf(samples.size, (w.endSec * 16000).toInt())
                if (eIdx - sIdx < 1600) continue
                val stream = recognizer.createStream(); stream.acceptWaveform(samples.copyOfRange(sIdx, eIdx), 16000); recognizer.decode(stream)
                val text = recognizer.getResult(stream).text.trim(); stream.release()
                if (text.isNotEmpty()) {
                    outFile.appendText("$idx\n${AudioUtils.formatSrtTime(baseOffsetSec + w.startSec)} --> ${AudioUtils.formatSrtTime(baseOffsetSec + w.endSec)}\n[المتحدث ${w.speakerId + 1}] $text\n\n")
                    idx++
                }
            }
            recognizer.release()
        } catch (_: Exception) {}
        return idx
    }

    private suspend fun updateLog(msg: String) {
        withContext(Dispatchers.Main) {
            tvOutput.text = msg
            tvPistonBoard.text = "🟢 المكبس 1: FFmpeg Pre-Amp  | نشط\n🟢 المكبس 2: UVR-MDX-NET     | ${if (swUvr.isChecked) "يعمل" else "معطل"}\n🟢 المكبس 3: GTCRN Denoiser  | ${if (swGtcrn.isChecked) "يعمل" else "معطل"}\n🟢 المكبس 4: Pyannote Diar   | ${if (swDiar.isChecked) "يعمل" else "معطل"}\n🟡 المكبس 5: Multi-ASR       | $msg"
            if (msg.contains("اكتملت")) {
                progressEngine.progress = 100
                findViewById<Button>(R.id.btnViewMergedSrt).isEnabled = true
                findViewById<Button>(R.id.btnShareResults).isEnabled = true
            } else if (progressEngine.progress < 90) progressEngine.progress += 12
        }
    }
}
