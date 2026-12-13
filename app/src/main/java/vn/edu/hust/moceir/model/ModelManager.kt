package vn.edu.hust.moceir.model

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import vn.edu.hust.moceir.image.ImageProcessor
import vn.edu.hust.moceir.image.PatchComposer
import vn.edu.hust.moceir.image.PatchGrid

data class PatchProgress(val completed: Int, val total: Int, val elapsedMs: Double)
data class RestorationResult(
    val bitmap: Bitmap,
    val patchCount: Int,
    val overlap: Int,
    val benchmark: InferenceBenchmark,
) {
    val inferenceMs: Double get() = benchmark.inferenceMs
    val totalMs: Double get() = benchmark.totalMs
}

/** Session creation, runs and close operations share one serial worker. */
class ModelManager(context: Context) : AutoCloseable {
    private val appContext = context.applicationContext
    private val executor = Executors.newSingleThreadExecutor { runnable -> Thread(runnable, "moce-ir-worker") }
    private val dispatcher = executor.asCoroutineDispatcher()
    private val closing = AtomicBoolean(false)
    private val mutableStatus = MutableStateFlow(RuntimeStatus())
    val status = mutableStatus.asStateFlow()
    private var session: LiteRtNative? = null
    private val copiedModels = mutableMapOf<String, File>()
    private var executionTarget = ExecutionTarget.CPU
    private var generation = 0

    private class Counters {
        var copyNs = 0L
        var loadNs = 0L
    }

    suspend fun prepare() = withContext(dispatcher) {
        check(!closing.get()) { "ModelManager đã đóng." }
        ensureActive()
        getOrCreateSession(Counters())
        Unit
    }

    suspend fun setExecutionTarget(target: ExecutionTarget) = withContext(dispatcher) {
        check(!closing.get()) { "ModelManager đã đóng." }
        ensureActive()
        if (target == executionTarget) return@withContext
        closeSession()
        executionTarget = target
        mutableStatus.value = RuntimeStatus(requestedTarget = target)
    }

    suspend fun restore(
        bitmap: Bitmap,
        overlap: Int = 0,
        onProgress: (PatchProgress) -> Unit = {},
    ): RestorationResult = withContext(dispatcher) {
        check(!closing.get()) { "ModelManager đã đóng." }
        ensureActive()
        val startNs = now()
        val counters = Counters()
        val sessionReused = session != null
        val grid = PatchGrid(bitmap.width, bitmap.height, overlap)
        onProgress(PatchProgress(0, grid.total, 0.0))
        getOrCreateSession(counters)
        ensureActive()
        var preprocessingNs = 0L
        var inferenceNs = 0L
        var postprocessingNs = 0L
        val patchTimings = ArrayList<PatchTiming>(grid.total)
        var phaseStart = now()
        val inputBuffer = ImageProcessor.allocateInputBuffer()
        val outputBuffer = ImageProcessor.allocateInputBuffer()
        val pixels = IntArray(ImageProcessor.PIXEL_COUNT)
        preprocessingNs += now() - phaseStart
        phaseStart = now()
        PatchComposer(grid).use { composer ->
            postprocessingNs += now() - phaseStart
            for (row in 0 until grid.rows) for (column in 0 until grid.columns) {
                ensureActive()
                check(!closing.get()) { "ModelManager đã đóng." }
                val patch = grid.patch(column, row)
                phaseStart = now()
                ImageProcessor.readPatch(bitmap, patch, inputBuffer, pixels)
                val preNs = now() - phaseStart
                preprocessingNs += preNs

                outputBuffer.clear()
                val runStart = now()
                checkNotNull(session).run(inputBuffer, outputBuffer)
                val runNs = now() - runStart
                inferenceNs += runNs

                phaseStart = now()
                ensureActive()
                outputBuffer.rewind()
                composer.add(patch, outputBuffer)
                val postNs = now() - phaseStart
                postprocessingNs += postNs
                val index = patchTimings.size + 1
                patchTimings += PatchTiming(index, patch.x, patch.y, preNs.ms(), runNs.ms(),
                    postNs.ms())
                onProgress(PatchProgress(index, grid.total, (now() - startNs).ms()))
            }
            ensureActive()
            phaseStart = now()
            val image = composer.finish()
            postprocessingNs += now() - phaseStart
            val benchmark = InferenceBenchmark(
                mutableStatus.value, sessionReused, counters.copyNs.ms(), counters.loadNs.ms(),
                preprocessingNs.ms(), inferenceNs.ms(), postprocessingNs.ms(),
                (now() - startNs).ms(), patchTimings.toList(),
            )
            Log.i(TAG, "BENCHMARK backend=${benchmark.runtime.backend} " +
                "size=${bitmap.width}x${bitmap.height} overlap=$overlap patches=${grid.total} reused=$sessionReused " +
                "copy_ms=${fmt(benchmark.assetCopyMs)} load_ms=${fmt(benchmark.modelLoadMs)} " +
                "pre_ms=${fmt(benchmark.preprocessingMs)} inference_ms=${fmt(benchmark.inferenceMs)} " +
                "post_ms=${fmt(benchmark.postprocessingMs)} " +
                "total_ms=${fmt(benchmark.totalMs)} avg_patch_ms=${fmt(benchmark.averageInferenceMs)}")
            RestorationResult(image, grid.total, overlap, benchmark)
        }
    }

    private fun getOrCreateSession(counters: Counters): LiteRtNative {
        session?.let { return it }
        mutableStatus.value = mutableStatus.value.copy(
            phase = SessionPhase.INITIALIZING,
            requestedTarget = executionTarget,
            backend = "Đang khởi tạo LiteRT ${executionTarget.label}",
            warning = null,
        )
        try {
            val assetName = if (executionTarget == ExecutionTarget.GPU) GPU_MODEL_NAME else MODEL_NAME
            val model = copiedModels.getOrPut(assetName) {
                val copyStart = now()
                try {
                    copyModelAsset(assetName)
                } finally {
                    counters.copyNs += now() - copyStart
                }
            }
            val start = now()
            try {
                val created = LiteRtNative(model.absolutePath, executionTarget)
                session = created
                generation++
                val initializationMs = (now() - start).ms()
                val backend = created.backend()
                val warning = created.warning()
                mutableStatus.value = mutableStatus.value.copy(
                    phase = SessionPhase.READY,
                    backend = backend,
                    requestedTarget = executionTarget,
                    version = created.runtimeVersion(),
                    sessionId = generation,
                    initializationMs = initializationMs,
                    warning = warning,
                )
                Log.i(TAG, "SESSION_READY id=$generation requested=${executionTarget.label} " +
                    "backend=$backend " +
                    "version=${mutableStatus.value.version} load_ms=${fmt(initializationMs)} " +
                    "warning=${warning ?: "none"}")
                return created
            } finally {
                counters.loadNs += now() - start
            }
        } catch (error: Throwable) {
            mutableStatus.value = mutableStatus.value.copy(
                phase = SessionPhase.FAILED,
                requestedTarget = executionTarget,
                warning = "Không tạo được LiteRT session: ${error.message}")
            throw error
        }
    }

    private fun closeSession() {
        val active = session
        session = null
        if (active != null) {
            active.close()
            Log.i(TAG, "SESSION_CLOSED id=$generation")
        }
    }

    /** Stream the model to app storage; never hold the full file in a ByteArray. */
    private fun copyModelAsset(assetName: String): File {
        val directory = File(appContext.filesDir, "models")
        check(directory.isDirectory || directory.mkdirs()) { "Không tạo được ${directory.absolutePath}" }
        val destination = File(directory, assetName)
        val temporary = File(directory, "$assetName.tmp")
        try {
            appContext.assets.open("models/$assetName").use { input ->
                temporary.outputStream().use { output ->
                    check(input.copyTo(output, 64 * 1024) > 0) { "File model rỗng: $assetName" }
                    output.fd.sync()
                }
            }
            check(temporary.renameTo(destination)) { "Không thể ghi file model: $assetName" }
        } catch (error: Throwable) {
            temporary.delete()
            throw error
        }
        return destination
    }

    /** Nonblocking. Cleanup waits behind any native run already in progress. Idempotent. */
    override fun close() {
        if (!closing.compareAndSet(false, true)) return
        executor.execute {
            try {
                closeSession()
                mutableStatus.value = mutableStatus.value.copy(phase = SessionPhase.CLOSED)
            } catch (error: Exception) {
                Log.e(TAG, "Could not close LiteRT session", error)
            } finally {
                dispatcher.close()
            }
        }
    }

    private fun now(): Long = SystemClock.elapsedRealtimeNanos()
    private fun Long.ms(): Double = this / 1_000_000.0
    private fun fmt(value: Double): String = String.format(Locale.US, "%.3f", value)

    companion object {
        private const val TAG = "MoceIR"
        private const val GPU_MODEL_NAME = "moce_ir_s_aio5_opencl.tflite"
        private const val MODEL_NAME = "moce_ir_s_aio5_litert_float32.tflite"
    }
}
