package vn.edu.hust.moceir.model

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.abs
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class LiteRtDftParityTest {
    @Test
    fun allCustomDftVariantsMatchOnnxRuntime() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val assetContext = instrumentation.context
        val cacheDirectory = File(instrumentation.targetContext.cacheDir, "dft-parity")
            .apply { mkdirs() }
        val bridge = LiteRtDftParityBridge()
        val environment = OrtEnvironment.getEnvironment()

        for (case in CASES) {
            val onnxFile = copyAsset(assetContext, "${case.name}.onnx", cacheDirectory)
            val tfliteFile = copyAsset(assetContext, "${case.name}.tflite", cacheDirectory)
            val input = deterministicInput(case.inputShape.fold(1, Int::times))
            var expected = FloatArray(0)
            var expectedShape = IntArray(0)

            OrtSession.SessionOptions().use { options ->
                options.setIntraOpNumThreads(1)
                options.setInterOpNumThreads(1)
                environment.createSession(onnxFile.absolutePath, options).use { session ->
                    val inputName = session.inputNames.single()
                    val outputName = session.outputNames.single()
                    OnnxTensor.createTensor(
                        environment,
                        FloatBuffer.wrap(input),
                        case.inputShape.map(Int::toLong).toLongArray(),
                    ).use { inputTensor ->
                        session.run(mapOf(inputName to inputTensor)).use { result ->
                            val outputTensor = result.get(outputName).orElseThrow {
                                IllegalStateException("ONNX output is missing for ${case.name}.")
                            } as? OnnxTensor
                                ?: error("ONNX output is not a tensor for ${case.name}.")
                            expectedShape = outputTensor.info.shape.map(Long::toInt).toIntArray()
                            val values = outputTensor.floatBuffer
                            expected = FloatArray(values.remaining()).also(values::get)
                        }
                    }
                }
            }

            assertArrayEquals("${case.name} ONNX shape", case.outputShape, expectedShape)
            val actual = bridge.nativeRun(
                tfliteFile.absolutePath,
                input,
                case.inputShape,
                case.outputShape,
            )
            assertEquals("${case.name} output count", expected.size, actual.size)
            var maxAbsoluteError = 0f
            for (index in expected.indices) {
                val error = abs(actual[index] - expected[index])
                maxAbsoluteError = maxOf(maxAbsoluteError, error)
                assertTrue(
                    "${case.name} differs at $index: LiteRT=${actual[index]}, " +
                        "ONNX=${expected[index]}, abs error=$error",
                    error <= 1e-5f + 1e-4f * abs(expected[index]),
                )
            }
            assertTrue(
                "${case.name} max absolute error=$maxAbsoluteError",
                maxAbsoluteError <= 1e-4f,
            )
        }
    }

    private fun copyAsset(context: android.content.Context, name: String, directory: File): File {
        val destination = File(directory, name)
        context.assets.open("litert-dft-parity/$name").use { source ->
            destination.outputStream().use(source::copyTo)
        }
        return destination
    }

    private fun deterministicInput(count: Int): FloatArray =
        FloatArray(count) { index -> (((index * 37) % 101) - 50) / 50f }

    private data class DftCase(
        val name: String,
        val inputShape: IntArray,
        val outputShape: IntArray,
    )

    private companion object {
        val CASES = listOf(
            DftCase(
                "axis4_forward",
                intArrayOf(1, 1, 1, 1, 4, 2),
                intArrayOf(1, 1, 1, 1, 6, 2),
            ),
            DftCase(
                "axis4_inverse",
                intArrayOf(1, 1, 1, 1, 6, 2),
                intArrayOf(1, 1, 1, 1, 4, 2),
            ),
            DftCase(
                "axis5_forward_onesided",
                intArrayOf(1, 1, 1, 1, 1, 6, 1),
                intArrayOf(1, 1, 1, 1, 1, 5, 2),
            ),
            DftCase(
                "axis5_inverse_onesided",
                intArrayOf(1, 1, 1, 1, 1, 5, 2),
                intArrayOf(1, 1, 1, 1, 1, 8, 1),
            ),
        )
    }
}

private class LiteRtDftParityBridge {
    init {
        System.loadLibrary("moceir_litert")
    }

    external fun nativeRun(
        modelPath: String,
        input: FloatArray,
        expectedInputShape: IntArray,
        expectedOutputShape: IntArray,
    ): FloatArray
}
