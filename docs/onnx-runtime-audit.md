# Ghi chú chuyển runtime sang LiteRT

## Runtime hiện tại

Production app dùng LiteRT 2.4.1 qua C API native. `ModelManager` giữ một `LiteRtNative` session trên worker tuần tự; JNI đăng ký bốn biến thể custom DFT. CPU chạy bằng LiteRT Interpreter; lựa chọn GPU thử CompiledModel OpenCL/OpenGL. Nếu GPU model không tạo được, session dọn tài nguyên GPU rồi khởi tạo CPU Interpreter và báo lỗi/fallback trong trạng thái runtime. Khi GPU model tạo thành công, trạng thái lấy số toán tử được delegate thực tế. Custom DFT chạy CPU. NNAPI chưa được cấu hình. ONNX Runtime 1.27.0 chỉ là dependency của instrumentation test để làm reference cho micro-model DFT, không nằm trong app runtime.

Trên thiết bị SM-G780G Android 13, GPU accelerator và CPU XNNPACK accelerator đều được đăng ký. Với model hiện tại, `LiteRtCreateCompiledModel` trả `kLiteRtStatusErrorRuntimeFailure`; error reporter cho biết không tìm thấy builtin `TRANSPOSE` version 6. Yêu cầu đồng thời GPU và CPU không khắc phục được lỗi resolver này. App fallback sang CPU Interpreter và inference một patch chạy thành công; GPU delegation chưa được xác nhận trên thiết bị này.

Việc chuyển đổi được thực hiện trước khi custom DFT native parity và full-model Android parity được xác nhận, theo lựa chọn chấp nhận rủi ro của người dùng. Model ONNX và external data vẫn được giữ nguyên trong assets để có thể khôi phục bằng cách hoàn nguyên runtime/app code; bản app hiện tại không nạp chúng.

Image pipeline dùng planar NCHW Float32 `[1,3,256,256]`; model LiteRT thay thế nhận và xuất NCHW `[1,3,256,256]`. JNI kiểm tra shape/kiểu dữ liệu và chuyển input trực tiếp, không đổi layout. Pipeline giữ crop ở độ phân giải gốc, phản chiếu pixel tại vùng đệm cạnh phải/dưới, clamp và blending overlap 64 có trọng số. Candidate hiện dùng là `moce_ir_s_aio5_litert_float32.tflite`; [kiểm kê operator graph ONNX gốc](model-operator-audit.json) là nguồn conversion.

## Định nghĩa benchmark

| Chỉ số | Phạm vi |
|---|---|
| Copy model | Stream-copy file LiteRT từ assets, tách khỏi tạo session |
| Load model | CPU: tạo Interpreter/cấp phát tensor; GPU: thử CompiledModel và buffer; bằng 0 khi reuse |
| Preprocessing | Cấp phát direct buffer và crop/padding/RGB→NCHW |
| Inference | Tổng thời gian các lời gọi native LiteRT |
| Postprocessing | Đọc/clamp output và ghép ảnh |
| Tổng pipeline | Toàn bộ `ModelManager.restore`, gồm bookkeeping ngoài các phase |
| Trung bình mỗi patch | Tổng inference / số patch hoàn tất |
| Tổng UI | Thêm thời gian tạo preview; không gồm chọn/đọc ảnh hoặc lưu PNG |

Profiling không được bật trong app hoặc benchmark thông thường. `SESSION_READY` ghi backend thực tế/requested backend, version, thời gian load và cảnh báo fallback; `BENCHMARK` ghi các phase, số patch và session reuse. Một patch 256×256 trên SM-G780G Android 13, khi yêu cầu GPU nhưng fallback sang CPU, đo inference 18.831 giây và tổng pipeline 19.565 giây. Chưa chạy ảnh 1920×1080 vì bài ảnh lớn có 40–60 patch và sẽ mất thời gian đáng kể ở tốc độ CPU này.

## Kiểm tra

```sh
./gradlew :app:assembleDebug :app:assembleRelease :app:lintDebug :app:assembleDebugAndroidTest
./gradlew :app:connectedDebugAndroidTest
adb logcat -v time -s MoceIR AndroidRuntime
```

Trên SM-G780G, test `gpuRequestReportsTheActualRuntimeAndCanFallBackToCpu` đã chạy thành công với model hiện tại: input NCHW được chấp nhận, một patch inference thành công, backend thực tế báo `LiteRT CPU`. GPU CompiledModel không khởi tạo được vì thiếu builtin `TRANSPOSE` version 6. `LiteRtDftParityTest` so các model kiểm thử nhỏ với ONNX Runtime; kết quả đó không thay thế parity test cho toàn model hiện tại. Full suite và inference ảnh 1920×1080 chưa chạy. Tránh chạy toàn bộ suite trên CPU fallback nếu không có nhiều thời gian: bài `ModelCompatibilityTest` gồm 108 patch. Xem phiên bản công cụ, hash model và hướng dẫn cài ứng dụng trong [README](../README.md).
