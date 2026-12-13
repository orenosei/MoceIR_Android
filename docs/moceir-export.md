# Xuất MoCE-IR-S AIO5 cho Android

Bản 1.4 dùng cùng checkpoint cho hai cấu hình. Model CPU giữ định tuyến top-1 qua 10 khối decoder và biểu diễn FFT bằng ma trận thực. Model GPU giữ graph tương thích của bản Vu và bỏ các nút nhân bản hằng số DFT. Cả hai dùng RGB Float32 NCHW `[1,3,256,256]`.

## Tạo lại model CPU

Chuẩn bị mã nguồn [MoCE-IR](https://github.com/eduardzamfir/MoCE-IR) và checkpoint `MoCE_IR_S_AIO5/last.ckpt`. Môi trường đã dùng gồm Python 3.14, PyTorch 2.11.0, LiteRT Torch 0.11.1 và LiteRT Python 2.4.1.

```sh
python -m pip install 'torch==2.11.0' 'litert-torch==0.11.1' einops fvcore
python tools/export_moceir_tflite.py /path/to/last.ckpt \
  app/src/main/assets/models/moce_ir_s_aio5_litert_float32.tflite \
  --source /path/to/MoCE-IR
```

Script nạp trọng số với kiểm tra đầy đủ và dùng định tuyến xác định khi suy luận. LiteRT Torch xuất graph trung gian với nhánh dense. Script thay từng cụm expert bằng toán tử `IF` để mỗi khối chỉ chạy nhánh được chọn.

Để tạo model GPU, lấy graph TFLite của commit `e2f18c6` và dùng bước bỏ nhân bản hằng số DFT:

```sh
git show e2f18c6:app/src/main/assets/models/moce_ir_s_aio5_litert_float32.tflite > /tmp/moceir-vu.tflite
python tools/sparsify_moceir_tflite.py /tmp/moceir-vu.tflite \
  app/src/main/assets/models/moce_ir_s_aio5_opencl.tflite --fold-dft-only
```

## Kiểm chứng

So đầu ra model CPU với checkpoint bằng `tools/validate_moceir_export.py`. Thư mục đầu vào chứa các patch `.input` Float32 little-endian NCHW. Sai số tuyệt đối lớn nhất là `1,18×10⁻⁵` trên 7 đầu vào đã thử.

| Tệp | SHA-256 |
|---|---|
| Checkpoint AIO5 | `4db44a9b9c24c1bcf2c5bca646685bef60571f512920ebc926ad85107efe13ee` |
| Model CPU | `24fe8f93ba59be75db60320c0267da1f658a9d42161e334ac26be683ba9f8c31` |
| Model GPU | `fd1d84da098f7df38ceed4f63568811c8ea3d10c7e8ba61c4ecb24a400e07888` |

Model CPU chạy bằng LiteRT CompiledModel và XNNPACK 6 luồng trên S24+. Model GPU đạt từ 56,2 dB PSNR so với đầu ra CPU trên ba patch đã thử và chạy 134/6.118 toán tử trên GPU.
