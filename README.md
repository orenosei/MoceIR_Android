# MoCE-IR-S AIO5 trên Android

Ứng dụng Kotlin và Jetpack Compose phục hồi ảnh ngoại tuyến bằng **LiteRT 2.4.1 native**. CPU chạy qua LiteRT Interpreter với custom DFT; khi chọn GPU, runtime thử CompiledModel với accelerator OpenCL/OpenGL và fallback sang CPU Interpreter nếu tạo model GPU thất bại. Bảng trạng thái báo backend thực tế cùng số toán tử được delegate; custom DFT chạy CPU. Trên Galaxy SM-G780G (Android 13), GPU CompiledModel lỗi khi khởi tạo nên app fallback CPU; GPU chưa được xác nhận hoạt động trên thiết bị này. ONNX Runtime không còn là thư viện thực thi của ứng dụng; ONNX Runtime 1.27.0 chỉ được dùng trong kiểm thử thiết bị làm chuẩn tham chiếu cho DFT.

## Xây dựng ứng dụng

Yêu cầu JDK 17 hoặc 21, Android SDK Platform 35 và Build Tools 35.0.0. Đặt đường dẫn Android SDK của máy trong `local.properties`:

```properties
sdk.dir=/path/to/android-sdk
```

Mở dự án trong Android Studio hoặc chạy lệnh sau từ thư mục gốc:

```sh
./gradlew :app:assembleDebug :app:assembleRelease :app:lintDebug :app:assembleDebugAndroidTest
```

Trên Windows, dùng `gradlew.bat`. Bản gỡ lỗi nằm tại `app/build/outputs/apk/debug/app-debug.apk`. Bản phát hành chưa được ký để phân phối.

| Thành phần | Phiên bản/cấu hình |
|---|---|
| Gradle / Android Gradle Plugin | 8.14.3 / 8.9.2 |
| Kotlin / trình biên dịch Compose | 2.2.20 |
| Compose BOM | 2025.04.01 |
| LiteRT Android (native) | 2.4.1 |
| LiteRT GPU accelerator | 2.4.1 (OpenCL/OpenGL) |
| ONNX Runtime Android | 1.27.0 (chỉ dùng trong `androidTest`) |
| compileSdk / targetSdk / minSdk | 35 / 35 / 29 (Android 10 trở lên) |
| Mục tiêu Java/Kotlin | 17 |
| ABI | arm64-v8a, x86_64 |

## Chạy ứng dụng

```sh
adb devices
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n vn.edu.hust.moceir/.MainActivity
```

Chọn **CPU** hoặc **GPU** trong mục **Bộ xử lý**, chọn ảnh trên điện thoại rồi nhấn **Restore Image**. CPU là lựa chọn mặc định. Khi chọn GPU, LiteRT thử tạo CompiledModel GPU; nếu accelerator/model không khởi tạo được, ứng dụng báo nguyên nhân rồi chạy CPU Interpreter. Nếu model GPU tạo được nhưng không delegate toán tử nào, trạng thái cũng báo CPU. Custom DFT và các toán tử không được delegate chạy trên CPU. Đổi backend khi ứng dụng rảnh sẽ đóng session hiện tại; lựa chọn mới được áp dụng ở lần phục hồi kế tiếp. NNAPI chưa được bật.

Tùy chọn **Giảm đường nối** bật vùng chồng lấn 64 px; khi tắt, các ô ảnh không chồng lấn. Có thể dừng sau khi ô đang xử lý hoàn tất. Nút **Lưu ảnh phục hồi (PNG)** mở trình chọn vị trí lưu của Android.

Ảnh xem trước có cạnh dài tối đa 1280 px; suy luận và xuất PNG vẫn dùng ảnh đầy đủ. Ứng dụng không gửi dữ liệu lên máy chủ và không yêu cầu quyền truy cập Internet.

## Mô hình

```text
app/src/main/assets/models/
└── moce_ir_s_aio5_litert_float32.tflite  # mô hình ứng dụng đang dùng

tools/rollback_models/
├── moce_ir_s_aio5.onnx
└── moce_ir_s_aio5.onnx.data
```

Đầu vào `input` và đầu ra `output`: **Float32 `[1,3,256,256]`**, RGB theo NCHW. JNI chuyển trực tiếp bộ đệm NCHW vào mô hình và trả đầu ra NCHW. Mô hình LiteRT có kích thước 48.667.808 byte, gồm bốn mã toán tử DFT tùy chỉnh được đăng ký trong phần thực thi native. Mã SHA-256:

```text
8e88d6488e129c5d508873ff0aa7e3207412132f79519d2b85bdd88b78604974  moce_ir_s_aio5_litert_float32.tflite
904ee9be25afb34a75dd9ede1842d4199ed66392bda9643d872eb875024e8656  moce_ir_s_aio5.onnx
eed244136870c0078d09dd9db31536b3991667f88958d7095b57c17d3a758536  moce_ir_s_aio5.onnx.data
```

`ModelManager` sao chép tuần tự tệp `.tflite` vào `filesDir/models` bằng tệp tạm rồi đổi tên; không nạp toàn bộ mô hình vào `ByteArray`. Hai tệp ONNX được giữ trong `tools/rollback_models/` để có thể quay lui thủ công. Chúng không nằm trong APK và môi trường thực thi hiện tại không sử dụng.

## Quy trình xử lý và đo hiệu năng

- Giải mã ảnh đầy đủ bằng ImageDecoder, áp dụng hướng ảnh, dùng bitmap phần mềm và không gian màu sRGB.
- Cắt ô theo tọa độ ảnh gốc, chuẩn hóa RGB về `[0,1]` và sắp xếp thành NCHW. Nếu ô thiếu pixel ở cạnh phải hoặc cạnh dưới, phản chiếu nội dung quanh mép để đệm; không đổi kích thước ảnh đầu vào mô hình.
- Một luồng công việc xử lý tuần tự. Phiên LiteRT CPU/GPU được tái sử dụng giữa các ảnh; bộ đệm được tái sử dụng giữa các ô trong cùng một ảnh.
- Kiểm tra đầu ra hữu hạn, giới hạn giá trị trong `[0,1]`, bỏ phần đệm và ghép ảnh về đúng kích thước gốc. Khi chồng lấn 64 px, bước trượt là 192 px; các ô được hòa trộn có trọng số bằng bộ đệm vòng 256 hàng.
- Giải phóng phiên LiteRT trên cùng luồng công việc khi ViewModel bị hủy.

| Kích thước ảnh | Không chồng lấn | Chồng lấn 64 px |
|---|---:|---:|
| 403×317 | 4 ô | 4 ô |
| 1920×1080 | 40 ô | 60 ô |

Thông tin đo hiệu năng gồm backend LiteRT thực tế, thời gian sao chép/nạp mô hình, tiền xử lý, suy luận, hậu xử lý/ghép ảnh, tổng thời gian, số ô và thời gian suy luận trung bình mỗi ô. Khi chọn GPU, trạng thái báo số toán tử GPU trên tổng số toán tử; không xem việc chọn GPU là bằng chứng mọi toán tử đã được delegate. Tổng thời gian hiển thị trên giao diện có cộng thêm thời gian tạo ảnh xem trước, nhưng không gồm chọn/đọc ảnh hoặc lưu PNG. Khi tái sử dụng phiên, thời gian sao chép và nạp mô hình bằng 0. Chế độ phân tích hiệu năng không bật trong lượt chạy thông thường.

## Mã nguồn và công cụ

- `image/`: `ImageProcessor`, `PatchGrid`, `PatchComposer`, `ImageExporter`.
- `model/`: `ModelManager` quản lý phiên và quy trình suy luận; `RuntimeStatus` và `InferenceBenchmark` lưu trạng thái cùng số liệu.
- `ui/`: `RestoreScreen`, `RestoreViewModel`, `RuntimeStatusPanel`, `BenchmarkPanel`, `Theme`.
- [Cấu hình môi trường chạy LiteRT và định nghĩa số đo](docs/onnx-runtime-audit.md).
- [Kiểm kê toán tử của mô hình ONNX gốc](docs/model-operator-audit.json); tạo lại bằng `python3 tools/inspect_model.py`.
- Có thể tạo lại bộ chuẩn ONNX CPU trong môi trường riêng bằng `python -m pip install -r tools/requirements-onnx-baseline.txt`, sau đó chạy `python tools/create_onnx_baseline.py`. Tệp `.npz` chứa đầu vào cố định, đầu ra tham chiếu và mã băm của mô hình/dữ liệu ngoài; mặc định được lưu tại `tools/baselines/moce_ir_s_aio5_ort_1.27.0.npz`.
- Có thể tạo lại mô hình LiteRT bằng Python 3.12 trở lên: cài `tools/requirements-litert-conversion.txt`, sau đó chạy `python tools/convert_litert_model.py`. Công cụ dùng ONNX trong `tools/rollback_models/`, chuyển bốn biến thể DFT thành toán tử native tùy chỉnh, hạ `GatherElements`/`Expand` và kiểm tra mã toán tử cùng độ bao phủ. Sau khi chuyển đổi, sao chép mô hình Float32 vào `app/src/main/assets/models/` để cập nhật mô hình ứng dụng.
- Tạo lại các mô hình mẫu nhỏ dùng kiểm tra DFT bằng `python tools/create_litert_dft_parity_fixtures.py`. `LiteRtDftParityTest` so sánh bốn toán tử DFT native với ONNX Runtime 1.27.0 trong APK kiểm thử. Kiểm thử này chưa chạy thành công trên Android; ứng dụng đã được chuyển trước khi xác nhận độ tương đương số học theo chấp thuận rủi ro.
- `tools/analyze_ort_profile.py`: phân tích sự kiện kernel, bộ cung cấp thực thi và toán tử từ bản ghi ORT để gỡ lỗi riêng.

## Kiểm thử

Các kiểm thử thiết bị hồi quy:

- `ImageProcessorTest`: chuyển đổi chuẩn hóa/NCHW, giới hạn giá trị, NaN và phản chiếu pixel khi đệm patch biên.
- `PatchPipelineTest`: lưới ô ảnh, hòa trộn, giải mã và xuất PNG.
- `CpuRuntimeTest`: lượt khởi tạo đầu tiên/lượt tái sử dụng, số liệu đo, đầu ra lặp lại, tái sử dụng phiên CPU và inference khi yêu cầu GPU (chấp nhận fallback CPU có báo cáo backend thực tế).
- `ModelCompatibilityTest`: sao chép/nạp mô hình LiteRT và suy luận ảnh ở hai kích thước, hai chế độ chồng lấn.
- `LiteRtDftParityTest`: so sánh bốn toán tử DFT native trên các model kiểm thử nhỏ với ONNX Runtime 1.27.0; ORT chỉ có trong APK kiểm thử. Bài này không xác nhận parity của toàn model thay thế hiện tại.

Chạy trên điện thoại đã bật gỡ lỗi USB hoặc thiết bị Android tương thích có đủ bộ nhớ. Không dùng AVD 2 GB:

```sh
./gradlew :app:connectedDebugAndroidTest
```

`ModelCompatibilityTest` riêng thực hiện suy luận trên 108 patch, ngoài các lượt CPU/GPU của `CpuRuntimeTest`. Trên SM-G780G Android 13, test yêu cầu GPU đã fallback sang CPU và chạy thành công một patch 256×256; inference đo được khoảng 18,8 giây. Vì vậy toàn bộ suite có thể mất nhiều thời gian khi GPU fallback về CPU. Chạy các test theo lớp/phương thức trước; chỉ chạy toàn bộ suite khi có đủ thời gian và thiết bị tản nhiệt tốt. Báo cáo nằm tại `app/build/reports/androidTests/connected/debug/index.html`. Có thể cần cài lại APK gỡ lỗi sau khi Gradle dọn dữ liệu kiểm thử. Nguồn ảnh mẫu nằm trong `app/src/androidTest/assets/SOURCE.md`.

## Giới hạn

GPU tùy thuộc thiết bị và driver; model có thể chỉ delegate một phần hoặc không delegate được toán tử nào. Trên SM-G780G Android 13, GPU CompiledModel trả `kLiteRtStatusErrorRuntimeFailure` tại `LiteRtCreateCompiledModel`; error reporter ghi không tìm thấy builtin `TRANSPOSE` version 6. Yêu cầu đồng thời GPU và CPU không khắc phục được lỗi resolver này. Test inference một patch đã chạy thành công bằng LiteRT CPU sau fallback; GPU chưa hoạt động. Chưa chạy bài ảnh 1920×1080 hoặc xác nhận parity của toàn model thay thế với ONNX Runtime trên Android. Chồng lấn làm tăng thời gian xử lý và chỉ giúp giảm đường nối; kết quả không được đảm bảo giống xử lý toàn ảnh. Ảnh rất lớn có thể làm cạn bộ nhớ; ứng dụng không tự giảm độ phân giải. PNG lưu pixel sRGB 8-bit, không sao chép EXIF/GPS/HDR. ViewModel giữ trạng thái khi xoay màn hình; nếu Android hủy tiến trình, cần chọn lại ảnh. Chưa có dịch vụ chạy nền hoặc cơ chế lưu tiến độ để tiếp tục, vì vậy cần giữ ứng dụng mở trong khi xử lý.
