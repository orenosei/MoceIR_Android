# MoCE-IR-S AIO5 trên Android

Ứng dụng Kotlin và Jetpack Compose phục hồi ảnh ngoại tuyến bằng **LiteRT 2.4.2 native**. Khi chọn GPU, runtime tạo CompiledModel với accelerator OpenCL/OpenGL; nếu không khởi tạo được, ứng dụng báo nguyên nhân rồi fallback sang CPU Interpreter. Model hiện tại dùng opcode builtin; CompiledModel giữ resolver mặc định của LiteRT. Trên Galaxy SM-G780G (Android 13), GPU khởi tạo thành công và delegate 134/6184 toán tử; các toán tử còn lại chạy trên CPU. Repository chỉ giữ model TFLite và runtime LiteRT; không bao gồm runtime tham chiếu hay công cụ chuyển đổi model.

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
| LiteRT Android (native) | 2.4.2 |
| LiteRT GPU accelerator | 2.4.2 (OpenCL/OpenGL) |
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
```

Đầu vào `input` và đầu ra `output`: **Float32 `[1,3,256,256]`**, RGB theo NCHW. JNI chuyển trực tiếp bộ đệm NCHW vào mô hình và trả đầu ra NCHW. Mô hình LiteRT có kích thước 48.667.808 byte; operator-code table có 24 entry và không chứa `custom_code` DFT. CPU Interpreter vẫn đăng ký các custom DFT để tương thích với model dùng các opcode đó. Mã SHA-256:

```text
8e88d6488e129c5d508873ff0aa7e3207412132f79519d2b85bdd88b78604974  moce_ir_s_aio5_litert_float32.tflite
```

`ModelManager` sao chép tuần tự tệp `.tflite` vào `filesDir/models` bằng tệp tạm rồi đổi tên; không nạp toàn bộ mô hình vào `ByteArray`. Mô hình nguồn và pipeline chuyển đổi không được giữ trong repository; file TFLite ở trên là model được đóng gói và sử dụng trực tiếp.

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
- Runtime native LiteRT nằm trong `app/src/main/cpp/`; model TFLite được đóng gói trong `app/src/main/assets/models/`.

## Kiểm thử

Các kiểm thử thiết bị hồi quy:

- `ImageProcessorTest`: chuyển đổi chuẩn hóa/NCHW, giới hạn giá trị, NaN và phản chiếu pixel khi đệm patch biên.
- `PatchPipelineTest`: lưới ô ảnh, hòa trộn, giải mã và xuất PNG.
- `CpuRuntimeTest`: lượt khởi tạo đầu tiên/lượt tái sử dụng, số liệu đo, đầu ra lặp lại, tái sử dụng phiên CPU và inference khi yêu cầu GPU (chấp nhận fallback CPU có báo cáo backend thực tế).
- `ModelCompatibilityTest`: sao chép/nạp mô hình LiteRT và suy luận ảnh ở hai kích thước, hai chế độ chồng lấn.

Chạy trên điện thoại đã bật gỡ lỗi USB hoặc thiết bị Android tương thích có đủ bộ nhớ. Không dùng AVD 2 GB:

```sh
./gradlew :app:connectedDebugAndroidTest
```

`ModelCompatibilityTest` đã qua 4/4 test, `CpuRuntimeTest` qua 2/2 và toàn bộ suite qua 14/14 test (0 lỗi, 0 bỏ qua) trên SM-G780G Android 13. Test `gpuSessionCanRunAndCloseRepeatedly` tạo session, suy luận rồi đóng ba lần liên tiếp mà không abort. Nguyên nhân abort cũ là hủy nhầm `LiteRtTensorBufferRequirements`: API trả về handle do `CompiledModel` sở hữu, chỉ hợp lệ theo vòng đời model. Đã bỏ thao tác hủy đó. Ảnh 403×317 qua ở cả hai chế độ overlap; 1920×1080 qua với 40/60 patch. Đây là test LiteRT CPU: ảnh 1920×1080 mất khoảng 644 giây khi overlap tắt và 1056 giây khi bật. GPU 256×256 dùng OpenGL, delegate 134/6184 node; một patch mất khoảng 10,9–14,3 giây inference trong các vòng đo. Toàn suite mất 34m13s theo báo cáo tại `app/build/reports/androidTests/connected/debug/index.html`. Build đã biên dịch và đóng gói cả `arm64-v8a` lẫn `x86_64`; runtime được kiểm tra trên SM-G780G arm64. Có thể cần cài lại APK gỡ lỗi sau khi Gradle dọn dữ liệu kiểm thử. Nguồn ảnh mẫu nằm trong `app/src/androidTest/assets/SOURCE.md`.

## Giới hạn

GPU tùy thuộc thiết bị và driver; model hiện chưa chạy hoàn toàn trên GPU. Log trên SM-G780G cho biết GPU delegate từ chối `ADD` trên tensor Float32 rank 6 do giới hạn số chiều; FlatBuffer có 40 node `ADD` rank 6 với 12 shape khác nhau, tập trung trong các khối `FFTAttention`. GPU nhận 134/6184 node và tạo 3 partition; thiết bị không hỗ trợ OpenCL nên LiteRT dùng OpenGL. Bảng opcode có 24 entry và không có custom DFT hoặc `GATHER_ND`; DFT đã được hạ thành builtin. Chi tiết node count và shape có trong [`docs/litert-gpu-sm-g780g.md`](docs/litert-gpu-sm-g780g.md). Backend chỉ được gọi là GPU-only khi LiteRT xác nhận chạy hoàn toàn trên accelerator ngoài CPU. Toàn suite kiểm thử đã qua, nhưng chưa sửa graph hoặc kiểm tra parity CPU/GPU; vì vậy chưa chạy benchmark nghiệm thu GPU-only trên ảnh lớn. Chồng lấn làm tăng thời gian xử lý và chỉ giúp giảm đường nối; kết quả không được đảm bảo giống xử lý toàn ảnh. Ảnh rất lớn có thể làm cạn bộ nhớ; ứng dụng không tự giảm độ phân giải. PNG lưu pixel sRGB 8-bit, không sao chép EXIF/GPS/HDR. ViewModel giữ trạng thái khi xoay màn hình; nếu Android hủy tiến trình, cần chọn lại ảnh. Chưa có dịch vụ chạy nền hoặc cơ chế lưu tiến độ để tiếp tục, vì vậy cần giữ ứng dụng mở trong khi xử lý.
