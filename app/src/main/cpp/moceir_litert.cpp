#include <jni.h>

#include <android/log.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "tensorflow/lite/core/c/c_api.h"
#include "tensorflow/lite/core/c/c_api_opaque.h"

namespace {

constexpr char kLogTag[] = "MoceIR-LiteRT";
constexpr int kImageWidth = 256;
constexpr int kImageHeight = 256;
constexpr int kChannels = 3;
constexpr size_t kImageElementCount =
    static_cast<size_t>(kImageWidth) * kImageHeight * kChannels;
constexpr double kTwoPi = 6.283185307179586476925286766559;

struct DftConfig {
    int axis;
    bool inverse;
    bool onesided;
};

struct DftState {
    DftConfig config;
    int dftLength = 0;
    int inputAxisLength = 0;
    int outputAxisLength = 0;
    int inputComponents = 0;
    int outputComponents = 0;
    size_t outerSize = 0;
    size_t innerSize = 0;
    std::vector<double> cosines;
    std::vector<double> sines;
};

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
    std::vector<float> interpreterInput;
    std::string backend;
    std::string warning;

    ~Session() {
        if (outputBuffer != nullptr) {
            LiteRtDestroyTensorBuffer(outputBuffer);
        }
        if (inputBuffer != nullptr) {
            LiteRtDestroyTensorBuffer(inputBuffer);
        }
        if (compiledModel != nullptr) {
            LiteRtDestroyCompiledModel(compiledModel);
        }
        if (options != nullptr) {
            LiteRtDestroyOptions(options);
        }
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

void Report(TfLiteOpaqueContext* context, const char* message) {
    TfLiteOpaqueContextReportError(context, "%s", message);
}

LiteRtStatus AddStderrRuntimeErrorReporter(LiteRtOptions options) {
    // The pinned LiteRT AAR does not export its runtime-options builder API.
    constexpr char payloadText[] = "error_reporter_mode = 1\n";
    char* payload = static_cast<char*>(std::malloc(sizeof(payloadText)));
    if (payload == nullptr) {
        return kLiteRtStatusErrorMemoryAllocationFailure;
    }
    std::memcpy(payload, payloadText, sizeof(payloadText));

    LiteRtOpaqueOptions runtimeOptions = nullptr;
    LiteRtStatus status = LiteRtCreateOpaqueOptions(
            "runtime_options_string", payload, std::free, &runtimeOptions);
    if (status != kLiteRtStatusOk) {
        std::free(payload);
        return status;
    }
    status = LiteRtAddOpaqueOptions(options, runtimeOptions);
    if (status != kLiteRtStatusOk) {
        LiteRtDestroyOpaqueOptions(runtimeOptions);
    }
    return status;
}

bool IsSupportedFloatType(TfLiteType type) {
    return type == kTfLiteFloat32 || type == kTfLiteFloat16;
}

bool ReadDftLength(const TfLiteOpaqueTensor* tensor, int* length) {
    if (tensor == nullptr || length == nullptr ||
        TfLiteOpaqueTensorByteSize(tensor) < sizeof(int32_t)) {
        return false;
    }

    const void* data = TfLiteOpaqueTensorData(tensor);
    if (data == nullptr) {
        return false;
    }

    if (TfLiteOpaqueTensorType(tensor) == kTfLiteInt32) {
        const int32_t value = *static_cast<const int32_t*>(data);
        if (value > 0 && value <= 1024) {
            *length = static_cast<int>(value);
            return true;
        }
        return false;
    }
    if (TfLiteOpaqueTensorType(tensor) == kTfLiteInt64 &&
        TfLiteOpaqueTensorByteSize(tensor) >= sizeof(int64_t)) {
        const int64_t value = *static_cast<const int64_t*>(data);
        if (value > 0 && value <= 1024) {
            *length = static_cast<int>(value);
            return true;
        }
    }
    return false;
}

void* InitDft(TfLiteOpaqueContext*, const char*, size_t, DftConfig config) {
    auto* state = new (std::nothrow) DftState{};
    if (state != nullptr) {
        state->config = config;
    }
    return state;
}

void* InitAxis4Forward(TfLiteOpaqueContext* context, const char* buffer,
                       size_t length) {
    return InitDft(context, buffer, length, {4, false, false});
}

void* InitAxis4Inverse(TfLiteOpaqueContext* context, const char* buffer,
                       size_t length) {
    return InitDft(context, buffer, length, {4, true, false});
}

void* InitAxis5ForwardOnesided(TfLiteOpaqueContext* context,
                               const char* buffer, size_t length) {
    return InitDft(context, buffer, length, {5, false, true});
}

void* InitAxis5InverseOnesided(TfLiteOpaqueContext* context,
                               const char* buffer, size_t length) {
    return InitDft(context, buffer, length, {5, true, true});
}

void FreeDft(TfLiteOpaqueContext*, void* data) {
    delete static_cast<DftState*>(data);
}

TfLiteStatus PrepareDft(TfLiteOpaqueContext* context, TfLiteOpaqueNode* node) {
    auto* state = static_cast<DftState*>(TfLiteOpaqueNodeGetUserData(node));
    const TfLiteOpaqueTensor* input = TfLiteOpaqueNodeGetInput(context, node, 0);
    TfLiteOpaqueTensor* output = TfLiteOpaqueNodeGetOutput(context, node, 0);
    if (state == nullptr || input == nullptr || output == nullptr ||
        TfLiteOpaqueNodeNumberOfInputs(node) < 1 ||
        TfLiteOpaqueNodeNumberOfOutputs(node) != 1) {
        Report(context, "ONNX_DFT requires one input and one output tensor.");
        return kTfLiteError;
    }

    const int rank = TfLiteOpaqueTensorNumDims(input);
    if (rank < 2 || !IsSupportedFloatType(TfLiteOpaqueTensorType(input))) {
        Report(context, "ONNX_DFT expects a float tensor with a complex-value dimension.");
        return kTfLiteError;
    }

    int axis = state->config.axis;
    if (axis < 0) {
        axis += rank - 1;
    }
    if (axis < 0 || axis >= rank - 1) {
        Report(context, "ONNX_DFT axis is outside the signal dimensions.");
        return kTfLiteError;
    }

    state->inputComponents = TfLiteOpaqueTensorDim(input, rank - 1);
    if ((state->inputComponents != 1 && state->inputComponents != 2) ||
        (state->config.inverse && state->config.onesided &&
         state->inputComponents != 2) ||
        (!state->config.inverse && state->config.onesided &&
         state->inputComponents != 1)) {
        Report(context, "ONNX_DFT received an invalid real/complex component dimension.");
        return kTfLiteError;
    }

    state->inputAxisLength = TfLiteOpaqueTensorDim(input, axis);
    state->dftLength = 0;
    if (TfLiteOpaqueNodeNumberOfInputs(node) > 1) {
        if (!ReadDftLength(TfLiteOpaqueNodeGetInput(context, node, 1),
                           &state->dftLength)) {
            Report(context, "ONNX_DFT received an invalid dft_length tensor.");
            return kTfLiteError;
        }
    } else if (state->config.inverse && state->config.onesided) {
        state->dftLength = 2 * (state->inputAxisLength - 1);
    } else {
        state->dftLength = state->inputAxisLength;
    }
    if (state->dftLength <= 0 || state->dftLength > 1024) {
        Report(context, "ONNX_DFT dft_length must be in the range [1, 1024].");
        return kTfLiteError;
    }

    state->outputAxisLength =
        state->config.inverse && state->config.onesided
            ? state->dftLength
            : (!state->config.inverse && state->config.onesided
                   ? state->dftLength / 2 + 1
                   : state->dftLength);
    state->outputComponents =
        state->config.inverse && state->config.onesided ? 1 : 2;
    state->outerSize = 1;
    state->innerSize = 1;
    for (int i = 0; i < axis; ++i) {
        state->outerSize *=
            static_cast<size_t>(TfLiteOpaqueTensorDim(input, i));
    }
    for (int i = axis + 1; i < rank - 1; ++i) {
        state->innerSize *=
            static_cast<size_t>(TfLiteOpaqueTensorDim(input, i));
    }

    const size_t terms = static_cast<size_t>(
        state->config.inverse && state->config.onesided
            ? std::min(state->inputAxisLength, state->dftLength / 2 + 1)
            : std::min(state->inputAxisLength, state->dftLength));
    const size_t tableSize =
        static_cast<size_t>(state->outputAxisLength) * terms;
    try {
        state->cosines.resize(tableSize);
        state->sines.resize(tableSize);
    } catch (const std::bad_alloc&) {
        Report(context, "ONNX_DFT could not allocate its transform tables.");
        return kTfLiteError;
    }
    const double sign = state->config.inverse ? 1.0 : -1.0;
    for (int out = 0; out < state->outputAxisLength; ++out) {
        for (size_t in = 0; in < terms; ++in) {
            const size_t index =
                static_cast<size_t>(out) * terms + in;
            const double angle = sign * kTwoPi * out * in / state->dftLength;
            state->cosines[index] = std::cos(angle);
            state->sines[index] = std::sin(angle);
        }
    }

    TfLiteIntArray* outputShape = TfLiteIntArrayCreate(rank);
    if (outputShape == nullptr) {
        Report(context, "ONNX_DFT could not allocate its output shape.");
        return kTfLiteError;
    }
    for (int i = 0; i < rank; ++i) {
        outputShape->data[i] = TfLiteOpaqueTensorDim(input, i);
    }
    outputShape->data[axis] = state->outputAxisLength;
    outputShape->data[rank - 1] = state->outputComponents;
    return TfLiteOpaqueContextResizeTensor(context, output, outputShape);
}

float ReadFloatValue(const void* data, TfLiteType type, size_t index);
void WriteFloatValue(void* data, TfLiteType type, size_t index, float value);

float HalfToFloat(uint16_t value) {
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000) << 16;
    uint32_t exponent = (value >> 10) & 0x1f;
    uint32_t mantissa = value & 0x03ff;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x0400) == 0) {
                mantissa <<= 1;
                ++shift;
            }
            mantissa &= 0x03ff;
            const uint32_t adjustedExponent =
                static_cast<uint32_t>(127 - 15 - shift);
            bits = sign | (adjustedExponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1f) {
        bits = sign | 0x7f800000 | (mantissa << 13);
    } else {
        exponent = exponent + (127 - 15);
        bits = sign | (exponent << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t FloatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000;
    const uint32_t exponent = (bits >> 23) & 0xff;
    uint32_t mantissa = bits & 0x7fffff;
    if (exponent == 0xff) {
        return static_cast<uint16_t>(
            sign | 0x7c00 | (mantissa == 0 ? 0 : 0x0200));
    }

    int adjustedExponent = static_cast<int>(exponent) - 127 + 15;
    if (adjustedExponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00);
    }
    if (adjustedExponent <= 0) {
        if (adjustedExponent < -10) {
            return static_cast<uint16_t>(sign);
        }
        mantissa |= 0x800000;
        const int shift = 14 - adjustedExponent;
        const uint32_t halfway = 1u << (shift - 1);
        const uint32_t roundBit = (mantissa >> shift) & 1u;
        mantissa += halfway - 1 + roundBit;
        return static_cast<uint16_t>(sign | (mantissa >> shift));
    }

    mantissa += 0x0fff + ((mantissa >> 13) & 1u);
    if ((mantissa & 0x800000) != 0) {
        mantissa = 0;
        ++adjustedExponent;
        if (adjustedExponent >= 31) {
            return static_cast<uint16_t>(sign | 0x7c00);
        }
    }
    return static_cast<uint16_t>(
        sign | (static_cast<uint32_t>(adjustedExponent) << 10) |
        (mantissa >> 13));
}

float ReadFloatValue(const void* data, TfLiteType type, size_t index) {
    if (type == kTfLiteFloat32) {
        return static_cast<const float*>(data)[index];
    }
    return HalfToFloat(static_cast<const uint16_t*>(data)[index]);
}

void WriteFloatValue(void* data, TfLiteType type, size_t index, float value) {
    if (type == kTfLiteFloat32) {
        static_cast<float*>(data)[index] = value;
    } else {
        static_cast<uint16_t*>(data)[index] = FloatToHalf(value);
    }
}

TfLiteStatus InvokeDft(TfLiteOpaqueContext* context, TfLiteOpaqueNode* node) {
    auto* state = static_cast<DftState*>(TfLiteOpaqueNodeGetUserData(node));
    const TfLiteOpaqueTensor* input = TfLiteOpaqueNodeGetInput(context, node, 0);
    TfLiteOpaqueTensor* output = TfLiteOpaqueNodeGetOutput(context, node, 0);
    if (state == nullptr || input == nullptr || output == nullptr) {
        Report(context, "ONNX_DFT has no input, output, or prepared state.");
        return kTfLiteError;
    }

    const TfLiteType inputType = TfLiteOpaqueTensorType(input);
    const TfLiteType outputType = TfLiteOpaqueTensorType(output);
    const void* inputData = TfLiteOpaqueTensorData(input);
    void* outputData = TfLiteOpaqueTensorData(output);
    if (!IsSupportedFloatType(inputType) || inputType != outputType ||
        inputData == nullptr || outputData == nullptr) {
        Report(context, "ONNX_DFT input/output buffers have unsupported types.");
        return kTfLiteError;
    }

    const size_t terms = static_cast<size_t>(
        state->config.inverse && state->config.onesided
            ? std::min(state->inputAxisLength, state->dftLength / 2 + 1)
            : std::min(state->inputAxisLength, state->dftLength));
    const size_t inputElements =
        state->outerSize * state->inputAxisLength * state->innerSize *
        state->inputComponents;
    const size_t outputElements =
        state->outerSize * state->outputAxisLength * state->innerSize *
        state->outputComponents;
    if (TfLiteOpaqueTensorByteSize(input) !=
            inputElements * (inputType == kTfLiteFloat32 ? sizeof(float)
                                                         : sizeof(uint16_t)) ||
        TfLiteOpaqueTensorByteSize(output) !=
            outputElements * (outputType == kTfLiteFloat32 ? sizeof(float)
                                                            : sizeof(uint16_t))) {
        Report(context, "ONNX_DFT tensor byte sizes do not match their dimensions.");
        return kTfLiteError;
    }

    for (size_t outer = 0; outer < state->outerSize; ++outer) {
        for (size_t inner = 0; inner < state->innerSize; ++inner) {
            for (int out = 0; out < state->outputAxisLength; ++out) {
                double sumReal = 0.0;
                double sumImaginary = 0.0;
                for (size_t in = 0; in < terms; ++in) {
                    const size_t inputIndex =
                        ((outer * state->inputAxisLength + in) *
                             state->innerSize +
                         inner) *
                        state->inputComponents;
                    const size_t twiddleIndex =
                        static_cast<size_t>(out) * terms + in;
                    const double cosine = state->cosines[twiddleIndex];
                    const double sine = state->sines[twiddleIndex];
                    const double real = ReadFloatValue(inputData, inputType,
                                                       inputIndex);
                    const double imaginary =
                        state->inputComponents == 2
                            ? ReadFloatValue(inputData, inputType, inputIndex + 1)
                            : 0.0;
                    if (state->config.inverse && state->config.onesided) {
                        const bool selfConjugate =
                            in == 0 ||
                            ((state->dftLength % 2) == 0 &&
                             in == static_cast<size_t>(state->dftLength / 2));
                        const double multiplicity = selfConjugate ? 1.0 : 2.0;
                        sumReal += multiplicity *
                                   (real * cosine - imaginary * sine);
                    } else {
                        sumReal += real * cosine - imaginary * sine;
                        sumImaginary += real * sine + imaginary * cosine;
                    }
                }

                if (state->config.inverse) {
                    sumReal /= state->dftLength;
                    sumImaginary /= state->dftLength;
                }
                const size_t outputIndex =
                    ((outer * state->outputAxisLength +
                      static_cast<size_t>(out)) *
                         state->innerSize +
                     inner) *
                    state->outputComponents;
                WriteFloatValue(outputData, outputType, outputIndex,
                                static_cast<float>(sumReal));
                if (state->outputComponents == 2) {
                    WriteFloatValue(outputData, outputType, outputIndex + 1,
                                    static_cast<float>(sumImaginary));
                }
            }
        }
    }
    return kTfLiteOk;
}

TfLiteOperator* CreateDftOperator(const char* name,
                                  void* (*init)(TfLiteOpaqueContext*,
                                                const char*, size_t)) {
    TfLiteOperator* registration =
        TfLiteOperatorCreate(kTfLiteBuiltinCustom, name, 1, nullptr);
    if (registration == nullptr) {
        return nullptr;
    }
    TfLiteOperatorSetInit(registration, init);
    TfLiteOperatorSetFree(registration, FreeDft);
    TfLiteOperatorSetPrepare(registration, PrepareDft);
    TfLiteOperatorSetInvoke(registration, InvokeDft);
    return registration;
}

TfLiteOperator* DftOperator(size_t index) {
    static TfLiteOperator* operators[] = {
        CreateDftOperator("ONNX_MOCEIR_DFT_A4_I0_O0", InitAxis4Forward),
        CreateDftOperator("ONNX_MOCEIR_DFT_A4_I1_O0", InitAxis4Inverse),
        CreateDftOperator("ONNX_MOCEIR_DFT_A5_I0_O1", InitAxis5ForwardOnesided),
        CreateDftOperator("ONNX_MOCEIR_DFT_A5_I1_O1", InitAxis5InverseOnesided),
    };
    return index < sizeof(operators) / sizeof(operators[0])
               ? operators[index]
               : nullptr;
}

const char* DftOperatorName(size_t index) {
    static const char* names[] = {
        "ONNX_MOCEIR_DFT_A4_I0_O0",
        "ONNX_MOCEIR_DFT_A4_I1_O0",
        "ONNX_MOCEIR_DFT_A5_I0_O1",
        "ONNX_MOCEIR_DFT_A5_I1_O1",
    };
    return index < sizeof(names) / sizeof(names[0]) ? names[index] : nullptr;
}

const TfLiteOperator* ResolveDftOperator(void*, const char* name, int version) {
    if (name == nullptr || version != 1) {
        return nullptr;
    }
    for (size_t index = 0; index < 4; ++index) {
        if (std::strcmp(name, DftOperatorName(index)) == 0) {
            return DftOperator(index);
        }
    }
    return nullptr;
}

bool RegisterDftOperators(TfLiteInterpreterOptions* options) {
    for (size_t index = 0; index < 4; ++index) {
        TfLiteOperator* registration = DftOperator(index);
        if (registration == nullptr) {
            return false;
        }
        TfLiteInterpreterOptionsAddOperator(options, registration);
    }
    return true;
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

void DestroyCompiledResources(Session* session) {
    if (session->outputBuffer != nullptr) {
        LiteRtDestroyTensorBuffer(session->outputBuffer);
        session->outputBuffer = nullptr;
    }
    if (session->inputBuffer != nullptr) {
        LiteRtDestroyTensorBuffer(session->inputBuffer);
        session->inputBuffer = nullptr;
    }
    if (session->compiledModel != nullptr) {
        LiteRtDestroyCompiledModel(session->compiledModel);
        session->compiledModel = nullptr;
    }
    if (session->options != nullptr) {
        LiteRtDestroyOptions(session->options);
        session->options = nullptr;
    }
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

bool HasExpectedImageShape(const LiteRtRankedTensorType& type, bool input) {
    const int32_t inputShape[] = {1, kImageHeight, kImageWidth, kChannels};
    const int32_t outputShape[] = {1, kChannels, kImageHeight, kImageWidth};
    const int32_t* expected = input ? inputShape : outputShape;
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
    *failedStage = "LiteRtSetOpResolverOption";
    status = LiteRtSetOpResolverOption(session->options, nullptr,
                                       ResolveDftOperator, nullptr);
    if (status != kLiteRtStatusOk) {
        return status;
    }
    *failedStage = "attach runtime error reporter";
    status = AddStderrRuntimeErrorReporter(session->options);
    if (status != kLiteRtStatusOk) {
        return status;
    }
    *failedStage = "LiteRtCreateCompiledModel";
    return LiteRtCreateCompiledModel(session->environment,
                                     session->compiledModelSource,
                                     session->options, &session->compiledModel);
}

LiteRtStatus CreateTensorBuffers(Session* session, std::string* failedStage) {
    LiteRtRankedTensorType inputType{};
    LiteRtRankedTensorType outputType{};
    *failedStage = "GetModelTensorType(input)";
    LiteRtStatus status =
            GetModelTensorType(session->compiledModelSource, true, &inputType);
    if (status != kLiteRtStatusOk || !HasExpectedImageShape(inputType, true)) {
        return status == kLiteRtStatusOk ? kLiteRtStatusErrorInvalidArgument
                                         : status;
    }
    *failedStage = "GetModelTensorType(output)";
    status = GetModelTensorType(session->compiledModelSource, false,
                                &outputType);
    if (status != kLiteRtStatusOk ||
        !HasExpectedImageShape(outputType, false)) {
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
    if (outputRequirements != nullptr) {
        LiteRtDestroyTensorBufferRequirements(outputRequirements);
    }
    if (inputRequirements != nullptr) {
        LiteRtDestroyTensorBufferRequirements(inputRequirements);
    }
    if (status == kLiteRtStatusOk) {
        failedStage->clear();
    }
    return status;
}

bool HasExpectedInterpreterTensorShape(const TfLiteTensor* tensor,
                                       bool input) {
    const int32_t inputShape[] = {1, kImageHeight, kImageWidth, kChannels};
    const int32_t outputShape[] = {1, kChannels, kImageHeight, kImageWidth};
    const int32_t* expected = input ? inputShape : outputShape;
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
    TfLiteInterpreterOptionsSetNumThreads(options, 1);
    TfLiteInterpreterOptionsSetErrorReporter(options, LogRuntimeError,
                                              nullptr);
    if (!RegisterDftOperators(options)) {
        TfLiteInterpreterOptionsDelete(options);
        *error = "Không đăng ký được custom DFT cho LiteRT CPU.";
        return false;
    }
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
    if (!HasExpectedInterpreterTensorShape(
                TfLiteInterpreterGetInputTensor(session->interpreter, 0), true) ||
        !HasExpectedInterpreterTensorShape(
                TfLiteInterpreterGetOutputTensor(session->interpreter, 0),
                false)) {
        *error = "Shape hoặc kiểu tensor model LiteRT không khớp với RGB 256x256.";
        return false;
    }
    try {
        session->interpreterInput.resize(kImageElementCount);
    } catch (const std::bad_alloc&) {
        *error = "Không đủ bộ nhớ cho input LiteRT CPU.";
        return false;
    }
    session->backend = "LiteRT CPU";
    return true;
}

void ReadGpuDelegation(Session* session) {
    LiteRtDelegationMetricsConst metrics = nullptr;
    LiteRtStatus status = LiteRtCompiledModelGetDelegationMetrics(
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
                "Các toán tử chưa delegate, gồm custom DFT, chạy trên CPU.");
    } else {
        session->backend = "LiteRT GPU (" + std::to_string(gpuNodes) + "/" +
                           std::to_string(totalNodes) + " toán tử)";
    }
}

bool InitializeRuntime(Session* session, const char* modelPath, bool requestGpu,
                       std::string* error) {
    if (!requestGpu) {
        return InitializeCpuInterpreter(session, modelPath, error);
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

    DestroyCompiledResources(session);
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

bool MatchesShape(JNIEnv* env, jintArray expectedShape,
                  const TfLiteTensor* tensor) {
    if (expectedShape == nullptr || tensor == nullptr) {
        return false;
    }
    const jsize rank = env->GetArrayLength(expectedShape);
    if (rank != TfLiteTensorNumDims(tensor)) {
        return false;
    }
    for (jsize axis = 0; axis < rank; ++axis) {
        jint expectedDimension = 0;
        env->GetIntArrayRegion(expectedShape, axis, 1, &expectedDimension);
        if (env->ExceptionCheck() ||
            expectedDimension != TfLiteTensorDim(tensor, axis)) {
            return false;
        }
    }
    return true;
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
        if (!HasExpectedInterpreterTensorShape(inputTensor, true) ||
            !HasExpectedInterpreterTensorShape(outputTensor, false)) {
            ThrowJavaException(env, "Shape hoặc kiểu tensor LiteRT CPU không hợp lệ.");
            return;
        }
        for (int y = 0; y < kImageHeight; ++y) {
            for (int x = 0; x < kImageWidth; ++x) {
                for (int c = 0; c < kChannels; ++c) {
                    const size_t planarIndex =
                            static_cast<size_t>(c) * kImageWidth *
                                    kImageHeight +
                            static_cast<size_t>(y) * kImageWidth + x;
                    const size_t nhwcIndex =
                            (static_cast<size_t>(y) * kImageWidth + x) *
                                    kChannels +
                            c;
                    session->interpreterInput[nhwcIndex] =
                            inputData[planarIndex];
                }
            }
        }
        const size_t tensorBytes = kImageElementCount * sizeof(float);
        if (TfLiteTensorCopyFromBuffer(inputTensor,
                                       session->interpreterInput.data(),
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
        if (!HasExpectedInterpreterTensorShape(outputTensor, false)) {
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

    auto* nhwcInput = static_cast<float*>(inputMemory);
    for (int y = 0; y < kImageHeight; ++y) {
        for (int x = 0; x < kImageWidth; ++x) {
            for (int c = 0; c < kChannels; ++c) {
                const size_t planarIndex =
                    static_cast<size_t>(c) * kImageWidth * kImageHeight +
                    static_cast<size_t>(y) * kImageWidth + x;
                const size_t nhwcIndex =
                    (static_cast<size_t>(y) * kImageWidth + x) * kChannels + c;
                nhwcInput[nhwcIndex] = inputData[planarIndex];
            }
        }
    }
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

extern "C" JNIEXPORT jfloatArray JNICALL
Java_vn_edu_hust_moceir_model_LiteRtDftParityBridge_nativeRun(
    JNIEnv* env, jobject, jstring modelPath, jfloatArray inputValues,
    jintArray expectedInputShape, jintArray expectedOutputShape) {
    if (modelPath == nullptr || inputValues == nullptr) {
        ThrowJavaException(env, "Thiếu model hoặc input cho kiểm thử DFT.");
        return nullptr;
    }

    const char* path = env->GetStringUTFChars(modelPath, nullptr);
    if (path == nullptr) {
        return nullptr;
    }
    auto session = std::unique_ptr<Session>(new (std::nothrow) Session());
    if (session == nullptr) {
        env->ReleaseStringUTFChars(modelPath, path);
        ThrowJavaException(env, "Không đủ bộ nhớ để tạo DFT test session.");
        return nullptr;
    }
    session->model = TfLiteModelCreateFromFile(path);
    env->ReleaseStringUTFChars(modelPath, path);
    if (session->model == nullptr) {
        ThrowJavaException(env, "Không đọc được model LiteRT kiểm thử DFT.");
        return nullptr;
    }

    TfLiteInterpreterOptions* options = TfLiteInterpreterOptionsCreate();
    if (options == nullptr) {
        ThrowJavaException(env, "Không tạo được LiteRT DFT test options.");
        return nullptr;
    }
    TfLiteInterpreterOptionsSetNumThreads(options, 1);
    TfLiteInterpreterOptionsSetErrorReporter(options, LogRuntimeError, nullptr);
    if (!RegisterDftOperators(options)) {
        TfLiteInterpreterOptionsDelete(options);
        ThrowJavaException(env, "Không đăng ký được custom DFT cho parity test.");
        return nullptr;
    }
    session->interpreter = TfLiteInterpreterCreate(session->model, options);
    TfLiteInterpreterOptionsDelete(options);
    if (session->interpreter == nullptr ||
        TfLiteInterpreterAllocateTensors(session->interpreter) != kTfLiteOk) {
        ThrowJavaException(env, "LiteRT không cấp phát được model DFT test.");
        return nullptr;
    }
    if (TfLiteInterpreterGetInputTensorCount(session->interpreter) != 1 ||
        TfLiteInterpreterGetOutputTensorCount(session->interpreter) != 1) {
        ThrowJavaException(env, "Model DFT test harus memiliki satu input dan output.");
        return nullptr;
    }

    TfLiteTensor* input =
        TfLiteInterpreterGetInputTensor(session->interpreter, 0);
    const TfLiteTensor* output =
        TfLiteInterpreterGetOutputTensor(session->interpreter, 0);
    const jsize inputCount = env->GetArrayLength(inputValues);
    if (TfLiteTensorType(input) != kTfLiteFloat32 ||
        TfLiteTensorType(output) != kTfLiteFloat32 ||
        !MatchesShape(env, expectedInputShape, input) ||
        !MatchesShape(env, expectedOutputShape, output) ||
        TfLiteTensorByteSize(input) !=
            static_cast<size_t>(inputCount) * sizeof(jfloat)) {
        ThrowJavaException(env, "Shape hoặc kiểu tensor DFT test không khớp.");
        return nullptr;
    }

    env->GetFloatArrayRegion(
        inputValues, 0, inputCount,
        static_cast<jfloat*>(TfLiteTensorData(input)));
    if (env->ExceptionCheck()) {
        return nullptr;
    }
    if (TfLiteInterpreterInvoke(session->interpreter) != kTfLiteOk) {
        ThrowJavaException(env, "LiteRT custom DFT inference thất bại.");
        return nullptr;
    }

    output = TfLiteInterpreterGetOutputTensor(session->interpreter, 0);
    const size_t outputBytes = TfLiteTensorByteSize(output);
    if (outputBytes % sizeof(jfloat) != 0 ||
        outputBytes / sizeof(jfloat) >
            static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        ThrowJavaException(env, "Kích thước output DFT test không hợp lệ.");
        return nullptr;
    }
    const jsize outputCount =
        static_cast<jsize>(outputBytes / sizeof(jfloat));
    jfloatArray result = env->NewFloatArray(outputCount);
    if (result == nullptr) {
        return nullptr;
    }
    env->SetFloatArrayRegion(
        result, 0, outputCount,
        static_cast<const jfloat*>(TfLiteTensorData(output)));
    return env->ExceptionCheck() ? nullptr : result;
}
