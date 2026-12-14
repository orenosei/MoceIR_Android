package vn.edu.hust.moceir.model

import java.nio.FloatBuffer

internal class LiteRtNative : AutoCloseable {
    private var handle: Long

    companion object {
        private const val IMAGE_FLOAT_COUNT = 256 * 256 * 3
    }

    constructor(modelPath: String, target: ExecutionTarget) {
        System.loadLibrary("moceir_litert")
        handle = nativeCreate(modelPath, target.nativeCode)
        check(handle != 0L) { "Không tạo được LiteRT session." }
    }

    fun run(input: FloatBuffer, output: FloatBuffer) {
        check(handle != 0L) { "LiteRT session đã đóng." }
        require(input.isDirect && output.isDirect) {
            "LiteRT yêu cầu direct FloatBuffer."
        }
        require(input.remaining() >= IMAGE_FLOAT_COUNT &&
            output.remaining() >= IMAGE_FLOAT_COUNT) {
            "LiteRT yêu cầu buffer ảnh RGB 256x256."
        }
        nativeRun(handle, input.slice(), output.slice())
    }

    fun runtimeVersion(): String = nativeRuntimeVersion()
    fun backend(): String = nativeBackend(requireHandle())
    fun warning(): String? = nativeWarning(requireHandle())

    override fun close() {
        val active = handle
        if (active != 0L) {
            handle = 0L
            nativeClose(active)
        }
    }

    private fun requireHandle(): Long {
        check(handle != 0L) { "LiteRT session đã đóng." }
        return handle
    }

    private external fun nativeCreate(modelPath: String, target: Int): Long
    private external fun nativeRun(handle: Long, input: FloatBuffer, output: FloatBuffer)
    private external fun nativeRuntimeVersion(): String
    private external fun nativeBackend(handle: Long): String
    private external fun nativeWarning(handle: Long): String?
    private external fun nativeClose(handle: Long)
}
