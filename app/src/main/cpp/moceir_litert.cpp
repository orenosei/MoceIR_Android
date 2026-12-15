#include <jni.h>

#include <android/log.h>

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <new>
#include <string>

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "tensorflow/lite/core/c/c_api.h"
#include "tensorflow/lite/core/c/common.h"

namespace {

constexpr char kLogTag[] = "MoceIR-LiteRT";
constexpr int kImageWidth = 256;
constexpr int kImageHeight = 256;
constexpr int kChannels = 3;
constexpr int kCpuThreads = 6;
constexpr size_t kImageElementCount =
    static_cast<size_t>(kImageWidth) * kImageHeight * kChannels;

struct Session {
    TfLiteModel* model = nullptr;
    TfLiteInterpreter* interpreter = nullptr;
    LiteRtEnvironment environment = nullptr;
    LiteRtModel compiledModelSource = nullptr;
    LiteRtOptions options = nullptr;
    LiteRtCompiledModel compiledModel = nullptr;
    LiteRtTensorBuffer inputBuffer = nullptr;
    LiteRtTensorBuffer outputBuffer = nullptr;
    void* gpuPlugin = nullptr;
    std::string backend;
    std::string warning;

    void DestroyCompiledResources() {
        if (outputBuffer != nullptr) {
            LiteRtDestroyTensorBuffer(outputBuffer);
            outputBuffer = nullptr;
        }
        if (inputBuffer != nullptr) {
            LiteRtDestroyTensorBuffer(inputBuffer);
            inputBuffer = nullptr;
        }
        if (compiledModel != nullptr) {
            LiteRtDestroyCompiledModel(compiledModel);
            compiledModel = nullptr;
        }
        if (options != nullptr) {
            LiteRtDestroyOptions(options);
            options = nullptr;
        }
    }

    ~Session() {
        DestroyCompiledResources();
        if (compiledModelSource != nullptr) {
            LiteRtDestroyModel(compiledModelSource);
        }
        if (environment != nullptr) {
            LiteRtDestroyEnvironment(environment);
        }
        if (gpuPlugin != nullptr) {
            dlclose(gpuPlugin);
        }
        TfLiteInterpreterDelete(interpreter);
        TfLiteModelDelete(model);
    }
};

void LogRuntimeError(void*, const char* format, va_list args) {
    __android_log_vprint(ANDROID_LOG_ERROR, kLogTag, format, args);
}

LiteRtStatus AddTextOptions(LiteRtOptions options, const char* identifier,
                            const char* configuration) {
    auto* payload = strdup(configuration);
    if (payload == nullptr) {
        return kLiteRtStatusErrorMemoryAllocationFailure;
    }
    LiteRtOpaqueOptions opaque = nullptr;
    auto status = LiteRtCreateOpaqueOptions(identifier, payload, std::free, &opaque);
    if (status != kLiteRtStatusOk) {
        std::free(payload);
        return status;
    }
    status = LiteRtAddOpaqueOptions(options, opaque);
    if (status != kLiteRtStatusOk) {
        LiteRtDestroyOpaqueOptions(opaque);
    }
    return status;
}

LiteRtStatus AddBufferedRuntimeErrorReporter(LiteRtOptions options) {
    // The pinned LiteRT AAR does not export its runtime-options builder API.
    return AddTextOptions(options, "runtime_options_string", "error_reporter_mode = 2\n");
}

void ThrowJavaException(JNIEnv* env, const std::string& message) {
    jclass exceptionClass = env->FindClass("java/lang/IllegalStateException");
    if (exceptionClass != nullptr) {
        env->ThrowNew(exceptionClass, message.c_str());
    }
}

Session* FromHandle(jlong handle) {
    return reinterpret_cast<Session*>(static_cast<intptr_t>(handle));
}

std::string LiteRtStatusMessage(LiteRtStatus status) {
    const char* message = LiteRtGetStatusString(status);
    return message == nullptr ? "lỗi LiteRT không xác định" : message;
}

void AppendWarning(std::string* warning, const std::string& message) {
    if (warning == nullptr || message.empty()) {
        return;
    }
    if (!warning->empty()) {
        warning->append(" ");
    }
    warning->append(message);
}

LiteRtStatus CreateRuntimeEnvironment(Session* session,
                                      LiteRtHwAcceleratorSet accelerators) {
    LiteRtEnvOption option{};
    option.tag = kLiteRtEnvOptionTagAutoRegisterAccelerators;
    option.value.type = kLiteRtAnyTypeInt;
    option.value.int_value = accelerators;
    return LiteRtCreateEnvironment(1, &option, &session->environment);
}

LiteRtStatus GetModelTensorType(LiteRtModel model, bool input,
                                LiteRtRankedTensorType* type) {
    LiteRtParamIndex subgraphIndex = 0;
    LiteRtStatus status =
            LiteRtGetMainModelSubgraphIndex(model, &subgraphIndex);
    if (status != kLiteRtStatusOk) {
        return status;
    }
    LiteRtSubgraph subgraph = nullptr;
    status = LiteRtGetModelSubgraph(model, subgraphIndex, &subgraph);
    if (status != kLiteRtStatusOk) {
        return status;
    }

    LiteRtParamIndex count = 0;
    status = input ? LiteRtGetNumSubgraphInputs(subgraph, &count)
                   : LiteRtGetNumSubgraphOutputs(subgraph, &count);
    if (status != kLiteRtStatusOk || count != 1) {
        return kLiteRtStatusErrorInvalidArgument;
    }
    LiteRtTensor tensor = nullptr;
    status = input ? LiteRtGetSubgraphInput(subgraph, 0, &tensor)
                   : LiteRtGetSubgraphOutput(subgraph, 0, &tensor);
    if (status != kLiteRtStatusOk) {
        return status;
    }
    return LiteRtGetRankedTensorType(tensor, type);
}

bool HasExpectedImageShape(const LiteRtRankedTensorType& type) {
    const int32_t expected[] = {1, kChannels, kImageHeight, kImageWidth};
    if (type.element_type != kLiteRtElementTypeFloat32 ||
        type.layout.rank != 4) {
        return false;
    }
    for (int axis = 0; axis < 4; ++axis) {
        if (type.layout.dimensions[axis] != expected[axis]) {
            return false;
        }
    }
    return true;
}

LiteRtStatus CreateCompiledModelForAccelerators(
        Session* session, LiteRtHwAcceleratorSet accelerators,
        std::string* failedStage) {
    *failedStage = "LiteRtCreateOptions";
    LiteRtStatus status = LiteRtCreateOptions(&session->options);
    if (status != kLiteRtStatusOk) {
        return status;
    }
    *failedStage = "LiteRtSetOptionsHardwareAccelerators";
    status = LiteRtSetOptionsHardwareAccelerators(session->options,
                                                  accelerators);
    if (status != kLiteRtStatusOk) {
        return status;
    }
    // The shipped model contains only builtin ops. A custom resolver callback
    // replaces builtin resolution in this LiteRT version.
    *failedStage = "attach runtime error reporter";
    status = AddBufferedRuntimeErrorReporter(session->options);
    if (status != kLiteRtStatusOk) {
        return status;
    }
    *failedStage = "configure XNNPACK";
    const auto cpuOptions = "num_threads = " + std::to_string(kCpuThreads) + "\n";
    status = AddTextOptions(session->options, "xnnpack", cpuOptions.c_str());
    if (status != kLiteRtStatusOk) {
        return status;
    }
    if ((accelerators & kLiteRtHwAcceleratorGpu) != 0) {
        *failedStage = "configure GPU precision";
        status = AddTextOptions(session->options, "gpu_options", "precision = 2\n");
        if (status != kLiteRtStatusOk) {
            return status;
        }
    }
    *failedStage = "LiteRtCreateCompiledModel";
    status = LiteRtCreateCompiledModel(session->environment,
                                       session->compiledModelSource,
                                       session->options, &session->compiledModel);
    if (status == kLiteRtStatusOk && session->compiledModel != nullptr) {
        char* errors = nullptr;
        const LiteRtStatus errorStatus =
                LiteRtCompiledModelGetErrorMessages(session->compiledModel,
                                                     &errors);
        if (errorStatus == kLiteRtStatusOk && errors != nullptr) {
            constexpr size_t kLogChunkBytes = 2800;
            const size_t length = std::strlen(errors);
            const size_t chunkCount =
                    (length + kLogChunkBytes - 1) / kLogChunkBytes;
            for (size_t index = 0; index < chunkCount; ++index) {
                const size_t offset = index * kLogChunkBytes;
                const size_t chunkSize =
                        std::min(kLogChunkBytes, length - offset);
                __android_log_print(
                        ANDROID_LOG_WARN, kLogTag,
                        "GPU_DELEGATE_DIAGNOSTIC [%zu/%zu]: %.*s", index + 1,
                        chunkCount, static_cast<int>(chunkSize), errors + offset);
            }
        }
        std::free(errors);
    }
    return status;
}

LiteRtStatus CreateTensorBuffers(Session* session, std::string* failedStage) {
    LiteRtRankedTensorType inputType{};
    LiteRtRankedTensorType outputType{};
    *failedStage = "GetModelTensorType(input)";
    LiteRtStatus status =
            GetModelTensorType(session->compiledModelSource, true, &inputType);
    if (status != kLiteRtStatusOk || !HasExpectedImageShape(inputType)) {
        return status == kLiteRtStatusOk ? kLiteRtStatusErrorInvalidArgument
                                         : status;
    }
    *failedStage = "GetModelTensorType(output)";
    status = GetModelTensorType(session->compiledModelSource, false,
                                &outputType);
    if (status != kLiteRtStatusOk || !HasExpectedImageShape(outputType)) {
        return status == kLiteRtStatusOk ? kLiteRtStatusErrorInvalidArgument
                                         : status;
    }

    LiteRtTensorBufferRequirements inputRequirements = nullptr;
    LiteRtTensorBufferRequirements outputRequirements = nullptr;
    *failedStage = "LiteRtGetCompiledModelInputBufferRequirements";
    status = LiteRtGetCompiledModelInputBufferRequirements(
            session->compiledModel, 0, 0, &inputRequirements);
    if (status == kLiteRtStatusOk) {
        *failedStage = "LiteRtGetCompiledModelOutputBufferRequirements";
        status = LiteRtGetCompiledModelOutputBufferRequirements(
                session->compiledModel, 0, 0, &outputRequirements);
    }
    if (status == kLiteRtStatusOk) {
        *failedStage = "LiteRtCreateManagedTensorBufferFromRequirements(input)";
        status = LiteRtCreateManagedTensorBufferFromRequirements(
                session->environment, &inputType, inputRequirements,
                &session->inputBuffer);
    }
    if (status == kLiteRtStatusOk) {
        *failedStage = "LiteRtCreateManagedTensorBufferFromRequirements(output)";
        status = LiteRtCreateManagedTensorBufferFromRequirements(
                session->environment, &outputType, outputRequirements,
                &session->outputBuffer);
    }
    // LiteRtGetCompiledModel{Input,Output}BufferRequirements returns borrowed
    // handles owned by compiledModel. They remain valid until that model is
    // destroyed and must not be passed to LiteRtDestroyTensorBufferRequirements.
    if (status == kLiteRtStatusOk) {
        failedStage->clear();
    }
    return status;
}

bool HasExpectedInterpreterTensorShape(const TfLiteTensor* tensor) {
    const int32_t expected[] = {1, kChannels, kImageHeight, kImageWidth};
    if (tensor == nullptr || TfLiteTensorType(tensor) != kTfLiteFloat32 ||
        TfLiteTensorNumDims(tensor) != 4) {
        return false;
    }
    for (int axis = 0; axis < 4; ++axis) {
        if (TfLiteTensorDim(tensor, axis) != expected[axis]) {
            return false;
        }
    }
    return TfLiteTensorByteSize(tensor) ==
           kImageElementCount * sizeof(float);
}

std::string DescribeTensor(const TfLiteTensor* tensor) {
    if (tensor == nullptr) {
        return "null";
    }
    std::string description = TfLiteTypeGetName(TfLiteTensorType(tensor));
    description += " [";
    for (int axis = 0; axis < TfLiteTensorNumDims(tensor); ++axis) {
        if (axis > 0) {
            description += ", ";
        }
        description += std::to_string(TfLiteTensorDim(tensor, axis));
    }
    description += "]";
    return description;
}

bool InitializeCpuInterpreter(Session* session, const char* modelPath,
                              std::string* error) {
    session->model = TfLiteModelCreateFromFile(modelPath);
    if (session->model == nullptr) {
        *error = "Không đọc được model LiteRT cho CPU.";
        return false;
    }

    TfLiteInterpreterOptions* options = TfLiteInterpreterOptionsCreate();
    if (options == nullptr) {
        *error = "Không tạo được LiteRT CPU options.";
        return false;
    }
    TfLiteInterpreterOptionsSetNumThreads(options, kCpuThreads);
    TfLiteInterpreterOptionsSetErrorReporter(options, LogRuntimeError,
                                              nullptr);
    session->interpreter = TfLiteInterpreterCreate(session->model, options);
    TfLiteInterpreterOptionsDelete(options);
    if (session->interpreter == nullptr ||
        TfLiteInterpreterAllocateTensors(session->interpreter) != kTfLiteOk) {
        *error = "LiteRT không cấp phát được model CPU.";
        return false;
    }
    if (TfLiteInterpreterGetInputTensorCount(session->interpreter) != 1 ||
        TfLiteInterpreterGetOutputTensorCount(session->interpreter) != 1) {
        *error = "Model LiteRT phải có đúng một input và một output.";
        return false;
    }
    const TfLiteTensor* inputTensor =
            TfLiteInterpreterGetInputTensor(session->interpreter, 0);
    const TfLiteTensor* outputTensor =
            TfLiteInterpreterGetOutputTensor(session->interpreter, 0);
    if (!HasExpectedInterpreterTensorShape(inputTensor) ||
        !HasExpectedInterpreterTensorShape(outputTensor)) {
        *error = "Tensor model LiteRT không khớp RGB 256x256; input=" +
                 DescribeTensor(inputTensor) + ", output=" +
                 DescribeTensor(outputTensor) + ".";
        return false;
    }
    session->backend = "LiteRT CPU";
    return true;
}

void ReadGpuDelegation(Session* session) {
    bool fullyOnNonCpu = false;
    LiteRtStatus status = LiteRtCompiledModelIsNonCpuFullyAccelerated(
            session->compiledModel, &fullyOnNonCpu);
    if (status != kLiteRtStatusOk) {
        session->backend = "LiteRT GPU/CPU (chưa xác minh)";
        AppendWarning(&session->warning,
                      "Không xác minh được chế độ GPU-only: " +
                              LiteRtStatusMessage(status) + ".");
        return;
    }

    LiteRtDelegationMetricsConst metrics = nullptr;
    status = LiteRtCompiledModelGetDelegationMetrics(
            session->compiledModel, &metrics);
    int totalNodes = 0;
    if (status == kLiteRtStatusOk) {
        status = LiteRtGetDelegationMetricsTotalNodeCount(metrics, &totalNodes);
    }
    LiteRtParamIndex acceleratorCount = 0;
    if (status == kLiteRtStatusOk) {
        status = LiteRtGetNumDelegationMetricsAccelerators(metrics,
                                                           &acceleratorCount);
    }
    if (status != kLiteRtStatusOk) {
        session->backend = "LiteRT GPU/CPU (chưa xác minh)";
        AppendWarning(&session->warning,
                      "Không đọc được số toán tử được delegate GPU: " +
                              LiteRtStatusMessage(status) + ".");
        return;
    }

    int gpuNodes = 0;
    for (LiteRtParamIndex index = 0; index < acceleratorCount; ++index) {
        LiteRtAcceleratorDelegationMetricsConst acceleratorMetrics = nullptr;
        status = LiteRtGetDelegationMetricsAccelerator(metrics, index,
                                                       &acceleratorMetrics);
        LiteRtHwAcceleratorSet hardwareType = 0;
        if (status == kLiteRtStatusOk) {
            status = LiteRtGetAcceleratorDelegationMetricsHardwareType(
                    acceleratorMetrics, &hardwareType);
        }
        if (status == kLiteRtStatusOk &&
            (hardwareType & kLiteRtHwAcceleratorGpu) != 0) {
            status = LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(
                    acceleratorMetrics, &gpuNodes);
        }
        if (status != kLiteRtStatusOk) {
            session->backend = "LiteRT GPU/CPU (chưa xác minh)";
            AppendWarning(&session->warning,
                          "Không đọc được số toán tử được delegate GPU: " +
                                  LiteRtStatusMessage(status) + ".");
            return;
        }
    }

    if (gpuNodes == 0) {
        session->backend = "LiteRT CPU";
        AppendWarning(
                &session->warning,
                "GPU được yêu cầu nhưng 0/" + std::to_string(totalNodes) +
                        " toán tử được delegate; runtime đang chạy trên CPU.");
    } else if (gpuNodes < totalNodes) {
        session->backend = "LiteRT GPU + CPU (" + std::to_string(gpuNodes) +
                           "/" + std::to_string(totalNodes) +
                           " toán tử trên GPU)";
        AppendWarning(
                &session->warning,
                "Các toán tử chưa delegate tiếp tục chạy trên CPU.");
    } else if (fullyOnNonCpu) {
        session->backend = "LiteRT GPU (" + std::to_string(gpuNodes) + "/" +
                           std::to_string(totalNodes) + " toán tử)";
    } else {
        session->backend = "LiteRT GPU/CPU (" + std::to_string(gpuNodes) +
                           "/" + std::to_string(totalNodes) +
                           " toán tử GPU; chưa xác nhận GPU-only)";
        AppendWarning(&session->warning,
                      "LiteRT chưa xác nhận model chạy hoàn toàn trên GPU.");
    }
}

bool InitializeRuntime(Session* session, const char* modelPath, bool requestGpu,
                       std::string* error) {
    if (!requestGpu) {
        const LiteRtHwAcceleratorSet cpu = kLiteRtHwAcceleratorCpu;
        std::string failedStage = "LiteRtCreateEnvironment";
        auto status = CreateRuntimeEnvironment(session, cpu);
        if (status == kLiteRtStatusOk) {
            failedStage = "LiteRtCreateModelFromFile";
            status = LiteRtCreateModelFromFile(session->environment, modelPath,
                                              &session->compiledModelSource);
        }
        if (status == kLiteRtStatusOk) {
            status = CreateCompiledModelForAccelerators(session, cpu, &failedStage);
        }
        if (status == kLiteRtStatusOk) {
            status = CreateTensorBuffers(session, &failedStage);
        }
        if (status != kLiteRtStatusOk) {
            *error = "LiteRT CPU CompiledModel: " + failedStage + " " +
                     LiteRtStatusMessage(status);
            return false;
        }
        session->backend = "LiteRT CPU CompiledModel";
        return true;
    }

    session->gpuPlugin =
            dlopen("libLiteRtClGlAccelerator.so", RTLD_NOW | RTLD_GLOBAL);
    if (session->gpuPlugin == nullptr) {
        const char* loadError = dlerror();
        AppendWarning(
                &session->warning,
                "Không nạp được GPU accelerator; dùng LiteRT CPU. " +
                        std::string(loadError == nullptr ? "" : loadError));
        return InitializeCpuInterpreter(session, modelPath, error);
    }

    const LiteRtHwAcceleratorSet gpuAndCpu =
            static_cast<LiteRtHwAcceleratorSet>(kLiteRtHwAcceleratorGpu |
                                                kLiteRtHwAcceleratorCpu);
    LiteRtStatus status = CreateRuntimeEnvironment(session, gpuAndCpu);
    if (status != kLiteRtStatusOk) {
        AppendWarning(&session->warning,
                      "Không khởi tạo được môi trường GPU; dùng LiteRT CPU (" +
                              LiteRtStatusMessage(status) + ").");
    } else {
        status = LiteRtCreateModelFromFile(session->environment, modelPath,
                                           &session->compiledModelSource);
        if (status != kLiteRtStatusOk) {
            AppendWarning(&session->warning,
                          "Không đọc được model GPU; dùng LiteRT CPU (" +
                                  LiteRtStatusMessage(status) + ").");
        } else {
            std::string failedStage;
            status = CreateCompiledModelForAccelerators(
                    session, gpuAndCpu,
                    &failedStage);
            if (status == kLiteRtStatusOk) {
                status = CreateTensorBuffers(session, &failedStage);
            }
            if (status == kLiteRtStatusOk) {
                ReadGpuDelegation(session);
                return true;
            }
            AppendWarning(&session->warning,
                          "Không tạo được GPU model tại " + failedStage +
                                  "; dùng LiteRT CPU (" +
                                  LiteRtStatusMessage(status) + ").");
        }
    }

    session->DestroyCompiledResources();
    if (session->compiledModelSource != nullptr) {
        LiteRtDestroyModel(session->compiledModelSource);
        session->compiledModelSource = nullptr;
    }
    if (session->environment != nullptr) {
        LiteRtDestroyEnvironment(session->environment);
        session->environment = nullptr;
    }
    if (session->gpuPlugin != nullptr) {
        dlclose(session->gpuPlugin);
        session->gpuPlugin = nullptr;
    }
    return InitializeCpuInterpreter(session, modelPath, error);
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_vn_edu_hust_moceir_model_LiteRtNative_nativeCreate(
    JNIEnv* env, jobject, jstring modelPath, jint requestedBackend) {
    if (modelPath == nullptr) {
        ThrowJavaException(env, "Thiếu đường dẫn model LiteRT.");
        return 0;
    }
    if (requestedBackend != 0 && requestedBackend != 1) {
        ThrowJavaException(env, "Backend LiteRT không hợp lệ.");
        return 0;
    }
    const char* path = env->GetStringUTFChars(modelPath, nullptr);
    if (path == nullptr) {
        return 0;
    }

    auto session = std::unique_ptr<Session>(new (std::nothrow) Session());
    if (session == nullptr) {
        env->ReleaseStringUTFChars(modelPath, path);
        ThrowJavaException(env, "Không đủ bộ nhớ để tạo LiteRT session.");
        return 0;
    }
    std::string error;
    const bool initialized =
        InitializeRuntime(session.get(), path, requestedBackend == 1, &error);
    env->ReleaseStringUTFChars(modelPath, path);
    if (!initialized) {
        ThrowJavaException(env, error);
        return 0;
    }
    return static_cast<jlong>(reinterpret_cast<intptr_t>(session.release()));
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_edu_hust_moceir_model_LiteRtNative_nativeRuntimeVersion(JNIEnv* env,
                                                                jobject) {
    const char* version = TfLiteVersion();
    return env->NewStringUTF(version == nullptr ? "unknown" : version);
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_edu_hust_moceir_model_LiteRtNative_nativeBackend(
    JNIEnv* env, jobject, jlong handle) {
    Session* session = FromHandle(handle);
    if (session == nullptr) {
        ThrowJavaException(env, "LiteRT session không hợp lệ.");
        return nullptr;
    }
    return env->NewStringUTF(session->backend.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_edu_hust_moceir_model_LiteRtNative_nativeWarning(
    JNIEnv* env, jobject, jlong handle) {
    Session* session = FromHandle(handle);
    if (session == nullptr) {
        ThrowJavaException(env, "LiteRT session không hợp lệ.");
        return nullptr;
    }
    return session->warning.empty()
               ? nullptr
               : env->NewStringUTF(session->warning.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_vn_edu_hust_moceir_model_LiteRtNative_nativeRun(
    JNIEnv* env, jobject, jlong handle, jobject inputBuffer,
    jobject outputBuffer) {
    Session* session = FromHandle(handle);
    auto* inputData = static_cast<float*>(
        env->GetDirectBufferAddress(inputBuffer));
    auto* outputData = static_cast<float*>(
        env->GetDirectBufferAddress(outputBuffer));
    if (session == nullptr || inputData == nullptr || outputData == nullptr ||
        env->GetDirectBufferCapacity(inputBuffer) <
            static_cast<jlong>(kImageElementCount) ||
        env->GetDirectBufferCapacity(outputBuffer) <
            static_cast<jlong>(kImageElementCount)) {
        ThrowJavaException(env, "LiteRT yêu cầu session và direct FloatBuffer hợp lệ.");
        return;
    }

    if (session->compiledModel == nullptr) {
        if (session->interpreter == nullptr) {
            ThrowJavaException(env, "LiteRT CPU interpreter chưa sẵn sàng.");
            return;
        }
        TfLiteTensor* inputTensor =
                TfLiteInterpreterGetInputTensor(session->interpreter, 0);
        const TfLiteTensor* outputTensor =
                TfLiteInterpreterGetOutputTensor(session->interpreter, 0);
        if (!HasExpectedInterpreterTensorShape(inputTensor) ||
            !HasExpectedInterpreterTensorShape(outputTensor)) {
            ThrowJavaException(env, "Shape hoặc kiểu tensor LiteRT CPU không hợp lệ.");
            return;
        }
        const size_t tensorBytes = kImageElementCount * sizeof(float);
        if (TfLiteTensorCopyFromBuffer(inputTensor,
                                       inputData,
                                       tensorBytes) != kTfLiteOk) {
            ThrowJavaException(env, "Không ghi được input LiteRT CPU.");
            return;
        }
        if (TfLiteInterpreterInvoke(session->interpreter) != kTfLiteOk) {
            ThrowJavaException(env, "LiteRT CPU inference thất bại.");
            return;
        }
        outputTensor =
                TfLiteInterpreterGetOutputTensor(session->interpreter, 0);
        if (!HasExpectedInterpreterTensorShape(outputTensor)) {
            ThrowJavaException(env, "Shape hoặc kiểu output LiteRT CPU không hợp lệ.");
            return;
        }
        const void* outputMemory = TfLiteTensorData(outputTensor);
        if (outputMemory == nullptr) {
            ThrowJavaException(env, "LiteRT CPU output chưa được cấp phát.");
            return;
        }
        std::memcpy(outputData, outputMemory, tensorBytes);
        return;
    }

    void* inputMemory = nullptr;
    LiteRtStatus status = LiteRtLockTensorBuffer(
        session->inputBuffer, &inputMemory, kLiteRtTensorBufferLockModeWrite);
    if (status != kLiteRtStatusOk) {
        ThrowJavaException(env, "Không truy cập được input LiteRT: " +
                                    LiteRtStatusMessage(status));
        return;
    }
    if (inputMemory == nullptr) {
        LiteRtUnlockTensorBuffer(session->inputBuffer);
        ThrowJavaException(env, "LiteRT input buffer không có vùng nhớ host.");
        return;
    }

    std::memcpy(inputMemory, inputData, kImageElementCount * sizeof(float));
    status = LiteRtUnlockTensorBuffer(session->inputBuffer);
    if (status != kLiteRtStatusOk) {
        ThrowJavaException(env, "Không đồng bộ được input LiteRT: " +
                                    LiteRtStatusMessage(status));
        return;
    }

    status = LiteRtRunCompiledModel(session->compiledModel, 0, 1,
                                    &session->inputBuffer, 1,
                                    &session->outputBuffer);
    if (status != kLiteRtStatusOk) {
        ThrowJavaException(env, "LiteRT inference thất bại: " +
                                    LiteRtStatusMessage(status));
        return;
    }

    void* outputMemory = nullptr;
    status = LiteRtLockTensorBuffer(session->outputBuffer, &outputMemory,
                                    kLiteRtTensorBufferLockModeRead);
    if (status != kLiteRtStatusOk) {
        ThrowJavaException(env, "Không truy cập được output LiteRT: " +
                                    LiteRtStatusMessage(status));
        return;
    }
    if (outputMemory == nullptr) {
        LiteRtUnlockTensorBuffer(session->outputBuffer);
        ThrowJavaException(env, "LiteRT output buffer không có vùng nhớ host.");
        return;
    }
    std::memcpy(outputData, outputMemory,
                kImageElementCount * sizeof(float));
    status = LiteRtUnlockTensorBuffer(session->outputBuffer);
    if (status != kLiteRtStatusOk) {
        ThrowJavaException(env, "Không đồng bộ được output LiteRT: " +
                                    LiteRtStatusMessage(status));
    }
}

extern "C" JNIEXPORT void JNICALL
Java_vn_edu_hust_moceir_model_LiteRtNative_nativeClose(
    JNIEnv*, jobject, jlong handle) {
    delete FromHandle(handle);
}
