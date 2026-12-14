# MoCE-IR-S AIO5 trên Android

Ứng dụng Kotlin và Jetpack Compose phục hồi ảnh ngoại tuyến bằng **LiteRT 2.4.2 native**. Chế độ mặc định dùng **CPU CompiledModel với XNNPACK 6 luồng** và model chỉ chạy expert được chọn. Chế độ GPU dùng model tương thích với accelerator của thiết bị. App hiển thị backend thực tế sau khi khởi tạo.

## Xây dựng ứng dụng

Yêu cầu JDK 17 hoặc 21, Android SDK Platform 35, Build Tools 35.0.0, NDK 30.0.16248370 và CMake 4.1.2. Đặt đường dẫn Android SDK của máy trong `local.properties`:

```properties
sdk.dir=/path/to/android-sdk
```

Mở dự án trong Android Studio hoặc chạy lệnh sau từ thư mục gốc:

```sh
./gradlew :app:assembleDebug :app:assembleRelease :app:lintDebug :app:assembleDebugAndroidTest
```

Trên Windows, dùng `gradlew.bat`. Bản gỡ lỗi nằm tại `app/build/outputs/apk/debug/app-debug.apk`. Bản phát hành chưa được ký để phân phối. Khi cần cập nhật APK thử nghiệm đã cài trên S24+, dùng `./gradlew :app:assembleDebug -PmoceirApplicationId=vn.edu.hust.moceir.gpuresearch` với cùng khóa ký debug.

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

Chọn **CPU** hoặc **GPU** trong mục **Bộ xử lý**, chọn ảnh rồi nhấn **Restore Image**. Chế độ CPU dùng model TFLite tối ưu từ checkpoint AIO5. Chế độ GPU dùng model riêng để giữ chất lượng đầu ra, với FP32 và backend do LiteRT chọn. Những phép tính GPU không nhận được tiếp tục chạy trên CPU. Nếu không khởi tạo được GPU, app báo lý do và dùng CPU Interpreter với model tương thích GPU. Đổi chế độ khi ứng dụng rảnh sẽ đóng phiên hiện tại. Chế độ mới được áp dụng ở lượt phục hồi kế tiếp.

Tùy chọn **Giảm đường nối** bật vùng chồng lấn 64 px; khi tắt, các ô ảnh không chồng lấn. Có thể dừng sau khi ô đang xử lý hoàn tất. Nút **Lưu ảnh phục hồi (PNG)** mở trình chọn vị trí lưu của Android.

Ảnh xem trước có cạnh dài tối đa 1280 px; suy luận và xuất PNG vẫn dùng ảnh đầy đủ. Ứng dụng không gửi dữ liệu lên máy chủ và không yêu cầu quyền truy cập Internet.

## Mô hình

Cả hai model nhận và trả RGB NCHW Float32 `[1,3,256,256]`. `ModelManager` sao chép từng model vào `filesDir/models` qua tệp tạm và dùng lại bản sao trong cùng tiến trình.

| Chế độ | Model trong `app/src/main/assets/models/` |
|---|---|
| CPU | `moce_ir_s_aio5_litert_float32.tflite` |
| GPU | `moce_ir_s_aio5_opencl.tflite` |

Các bước xuất lại model CPU, tạo model GPU và đối chiếu với PyTorch nằm trong [hướng dẫn xuất TFLite](docs/moceir-export.md).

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

Nguồn ảnh mẫu nằm trong [SOURCE.md](app/src/androidTest/assets/SOURCE.md). Báo cáo trên [SM-G780G](docs/litert-gpu-sm-g780g.md) ghi lại kết quả của graph trước bản 1.4.

## Giới hạn

Khả năng delegate phụ thuộc thiết bị, driver, toán tử và shape. Trên S24+, chế độ GPU của bản 1.4 chạy hybrid với 134/6.118 toán tử trên GPU. Chồng lấn làm tăng thời gian xử lý và chỉ giúp giảm đường nối; kết quả không được đảm bảo giống xử lý toàn ảnh. Ảnh rất lớn có thể làm cạn bộ nhớ; ứng dụng không tự giảm độ phân giải. PNG lưu pixel sRGB 8-bit, không sao chép EXIF/GPS/HDR. ViewModel giữ trạng thái khi xoay màn hình; nếu Android hủy tiến trình, cần chọn lại ảnh. Chưa có dịch vụ chạy nền hoặc cơ chế lưu tiến độ để tiếp tục, vì vậy cần giữ ứng dụng mở trong khi xử lý.
