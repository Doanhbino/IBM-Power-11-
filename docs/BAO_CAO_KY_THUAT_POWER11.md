# Báo cáo kỹ thuật: suy luận RF-DETR trên IBM Power11 (CPU, MMA)

Giai đoạn: tháng 11 đến đầu tháng 12 năm 2026. Phạm vi: suy luận phát hiện giao thông trên CPU Power11 qua ONNX Runtime. Chi tiết từng phép đo nằm ở [thiet-ke-ky-thuat-rfdetr-power11-mma.md](thiet-ke-ky-thuat-rfdetr-power11-mma.md), mục 6.2; cách vận hành ở [CORE.md](CORE.md).

## 1. Kết quả chính

Một camera RTSP thật (khoảng 25 FPS), RF-DETR Medium 576, FP32:

| Chỉ số | Ban đầu | Hiện tại (cấu hình khuyến nghị) |
|---|---|---|
| FPS xử lý | 2,73 ± 0,02 (3 lượt) | **13,32** (1 lượt) |
| Inference p50 / p95 | 332 / 515 ms | 201 / 244 ms |
| Từ đọc frame đến kết quả p50 / p95 | 437 / 628 ms | **316 / 383 ms** |
| Khoảng cách giữa hai kết quả liên tiếp p50 / p95 | chưa đo | 54 / 177 ms |
| Frame bị bỏ | 89% | 45% |
| Lỗi | 0 | 0 |

Kernel MMA của ONNX Runtime chạy thật trong RF-DETR. Phần lớn mức tăng tốc đến từ cách chia luồng và worker, và từ việc viết lại một phép không dùng MMA (LayerNorm), không phải từ việc bật MMA: MMA đã chạy ngay từ đầu.

Chưa có tập nhãn, nên **không có kết luận nào về độ chính xác thật** của model. Các kiểm tra chất lượng chỉ so đầu ra giữa các cấu hình.

## 2. Hệ thống

| Thành phần | Giá trị |
|---|---|
| CPU | IBM Power11, ppc64le, SMT8, 240 logical CPU, 4 NUMA node, RAM khoảng 954 GiB |
| LPAR | Shared, uncapped; entitlement 14,5; 30 virtual CPU trên shared pool 15 core vật lý |
| OS, kernel | RHEL 9.8, 5.14.0-687.57.1.el9_8 |
| Compiler | GCC 11.5.0, CMake 3.31.8 |
| MMA | `AT_HWCAP2=0xbef60000` (MMA và ISA 3.1 được expose) |
| Spyre | `lspci` thấy 8 thiết bị, bind `vfio-pci`; runtime và quyền sử dụng **chưa xác minh** |

Lưu ý về compiler: `-mcpu=power11` bị GCC 11.5 từ chối. Dùng `-mcpu=power10 -mmma` (hai thế hệ cùng ISA 3.1).

Tải nền trên LPAR (load average 4 đến 8 khi ta không chạy gì nặng) và việc pool dùng chung làm số đo dao động khoảng 5 đến 8% giữa các phiên. Chỉ so sánh các cấu hình trong cùng một lượt đo xen kẽ.

## 3. Phần mềm đã dựng

| Thành phần | Chi tiết |
|---|---|
| Python | 3.12, venv `.venv-cpu`; không sửa Python hệ thống |
| ONNX Runtime | 1.27.0, wheel Power của IBM, CPUExecutionProvider (MLAS) |
| SDK C++ của ORT | Header từ gói NuGet 1.27.0, `libonnxruntime.so` và `libprotobuf-lite` lấy từ wheel IBM; đặt tại `/home/models/stack/onnxruntime-1.27.0` |
| OpenCV | 4.13 conda-forge (headless, FFmpeg) tại `/home/models/stack/opencv4`. `cv2` trong venv không có FFmpeg, không đọc được RTSP |
| Link | `LDFLAGS="-Wl,-rpath,$C -Wl,--no-as-needed $C/libstdc++.so.6"` với `$C=/home/models/stack/opencv4/lib` |
| Model | RF-DETR Medium 576, 4 lớp (Car, Motorcycle, Primitive_Vehicle, person), ONNX opset 17, khoảng 30 triệu tham số. Backbone ViT 12 block, hidden 384, attention toàn cục 1300 token, 6 head |
| Model so sánh | YOLO11m 640, cùng 4 lớp. Lượt đo đầu (live, 4 thread): 3,51 FPS so với 2,73 của RF-DETR; hai model khác độ phân giải |

## 4. Kiến trúc đường suy luận

```
RTSP ─► thread capture (FFmpeg giải mã) ─► hàng đợi (live: bỏ frame cũ nhất)
     ─► preprocess C++ ─► ONNX Runtime (MLAS: kernel MMA POWER10) ─► decoder C++ ─► samples.csv, detections.jsonl
```

- Mỗi worker là một process C++, gắn CPU và bộ nhớ vào một NUMA node **trước** khi nạp model.
- `camera_service.py` điều phối, kiểm tra cấu hình, ghi hash của model, runtime, binary và thư viện custom op vào `run.json`.
- Mỗi camera có thể chia cho nhiều worker (`frame_stride`/`frame_offset`), hoặc một kết nối nuôi nhiều session suy luận (`inference_sessions`).

## 5. Bằng chứng MMA

Mỗi kết luận cần ba tầng: LPAR expose MMA, binary có kernel, và kernel chạy trong hot path.

| Bằng chứng | Kết quả |
|---|---|
| LPAR | `AT_HWCAP2` có `PPC_FEATURE2_MMA` và `ARCH_3_1` |
| Binary | `libonnxruntime.so` 1.27.0 chứa 336 lệnh MMA (`xvf32ger`, `xvi8ger4`, `xvbf16ger2`) |
| ORT, MatMul tổng hợp 1024³, 1 thread | 181,9 GFLOP/s, `MlasSgemmKernelPOWER10` chiếm 84,7% mẫu `perf` |
| **RF-DETR trên camera path, FP32** | `MlasSgemmKernelPOWER10` chiếm 46,4% chu kỳ, call stack nối từ `rfdetr::OrtSession::run` qua `onnxruntime::Gemm<float>::Compute` tới kernel |
| **RF-DETR, INT8** | `MlasGemmQuantKernel<MLAS_GEMM_QUANT_KERNEL_POWER10>` chiếm 18,2% chu kỳ |
| PyTorch (khảo sát training, đã bỏ khỏi phạm vi) | OpenBLAS `sgemm_kernel_POWER10`, 67,7% mẫu, khoảng 190 GFLOP/s |

Phân bổ chu kỳ của RF-DETR trước khi tối ưu LayerNorm (FP32, spinning tắt):

| Nhóm | % chu kỳ |
|---|---|
| Kernel SGEMM MMA (`MlasSgemmKernelPOWER10` 46,4 và `L_Rows8` 7,1; mục sau nhiều khả năng thuộc cùng kernel, chưa xác nhận) | khoảng 53 |
| LayerNorm | 16,4 |
| GELU/Erf | 6,9 |
| Softmax | 6,4 |
| Đồng bộ thread pool | 3,5 |
| Transpose, GridSample, copy, preprocess và các phép nhỏ | khoảng 9 |

## 6. Các tối ưu đã thử

Số "replay" đo trên clip ghi sẵn (giải mã MJPG rất rẻ), nên không so trực tiếp với số live.

### 6.1 ORT intra-op spinning (`allow_spinning` 0 → 1)

Một worker, 4 thread, replay, 3 lượt mỗi bên:

| | FPS | Inference p50 / p95 |
|---|---|---|
| Tắt | 2,94 ± 0,00 | 321 / 467 ms |
| Bật | 4,07 ± 0,32 (+38%) | 242 / 245 ms |

Detection giống hệt trên 400/400 frame. Cái giá: cả 4 core bị chiếm 94 đến 100% trong lúc xử lý; trên LPAR shared đó là CPU lấy từ phân vùng khác (tác động chưa đo).

### 6.2 Số thread và số worker (replay)

Với spinning tắt, một worker: 2 thread 2,39 FPS; 4 thread 3,00; 6 thread 2,99; 8 thread 3,17. Thêm thread khi spinning tắt gần như không có lợi; nhiều worker thì có.

| Cấu hình | Tổng FPS |
|---|---|
| 2 worker × 4 thread, spinning tắt / bật | 5,10 / 8,45 |
| 4 worker × 4 thread, spinning tắt / bật | 9,52 / 9,83 |
| 8 worker × 2 thread, spinning tắt | 13,55 |

### 6.3 Chia một camera cho nhiều worker, và hàng đợi (live)

| Cấu hình live | FPS | Đọc đến kết quả p50 |
|---|---|---|
| 3 mảnh × 4 thread, `queue_capacity=2` | 11,45 | 478 ms |
| Như trên, `queue_capacity=1` | khoảng 11,1 | 359 ms |

Camera chấp nhận 3 kết nối đồng thời; không có frame trùng.

### 6.4 Custom op LayerNorm vector hóa (`com.rfdetr::VsxLayerNorm`)

LayerNorm của ORT là phép không dùng MMA tốn nhất. Kernel mới (`core/src/layernorm.cpp`) sinh lệnh VSX; `scripts/replace_layernorm.py` thay 51 nút trong model.

| Replay, 1 worker, 4 thread | FPS | Inference p50 / p95 |
|---|---|---|
| LayerNorm của ORT | 4,33 ± 0,04 | 219 / 221 ms |
| VsxLayerNorm | 5,16 ± 0,03 (+19%) | 181 / 185 ms |

- LayerNorm giảm từ 16,4% xuống 2,1% chu kỳ.
- So đầu ra: 5765/5765 detection ghép được, IoU nhỏ nhất 0,9992; 399/400 frame khớp tuyệt đối. Frame còn lại lệch score 0,00119, vượt dung sai mặc định 0,001 của công cụ so sánh.
- Live: 13,32 FPS (bảng ở mục 1).

### 6.5 INT8 (`scripts/quantize_int8.py`)

123 lớp tuyến tính có trọng số hằng được lượng tử hóa; 32 MatMul attention giữ FP32; hiệu chỉnh bằng 64 frame thật.

| Replay, 1 worker | FPS | Inference p50 / p95 |
|---|---|---|
| FP32 | 4,12 ± 0,17 | 220 / 271 ms |
| INT8 | 5,08 ± 0,01 (+23%) | 187 / 190 ms |

Đồng thuận với FP32 (IoU ≥ 0,5): recall 0,910, precision 0,952. 96% lần bỏ sót là detection có score 0,25 đến 0,40; từ score 0,6 trở lên recall 99,9%. **Chưa dùng làm cấu hình chuẩn** vì chưa có nhãn để biết các detection score thấp có phải vật thể thật không.

### 6.6 Hình dạng worker × thread × session (12 thread, replay, clip 1600 frame, FP32 + VsxLayerNorm)

| Cấu hình | FPS | Inference p50 / p95 |
|---|---|---|
| 3 worker × 4 thread | 13,69 ± 0,93 | **188 / 216 ms** |
| 12 worker × 1 thread | 13,97 ± 0,06 | 726 / 750 ms |
| 2 worker × 6 session × 1 thread (2 kết nối) | **14,98 ± 0,13** | 726 / 836 ms |

Cấu hình nhiều session thêm khoảng 9% throughput nhưng độ trễ mỗi frame gấp gần 4 lần. Chưa đo trên camera live.

### 6.7 Kernel GEMM MMA viết tay (nghiên cứu, không nằm trong đường suy luận)

Viết lại theo IBM REDP-5612 §4.1: tile 8×16, 8 accumulator, chặn K = 256, panel căn 64 byte.

| Kernel, 1 thread, FP32 1024³ | GFLOP/s |
|---|---|
| Bản cũ 4×4, 1 accumulator | khoảng 33 |
| **Bản mới 8×16** | **khoảng 156** |
| MLAS (ORT) | 182 |

Qua `ctest` trên server so với oracle FP64. GCC 11.5 không sinh `lxvp`.

### 6.8 Chi phí giải mã video

Một camera RTSP: khoảng 0,185 core (khoảng 7,4 ms CPU mỗi frame nhận), đo một camera, chưa biết codec và độ phân giải. Nhân theo số camera thì giải mã nhanh chóng chiếm hết pool; khoảng 80 camera 25 FPS là hết 15 core mà chưa suy luận.

### 6.9 Lưu video kết quả trên camera live (`session.save_video=1`)

Cấu hình khuyến nghị (3 mảnh × 4 thread), 60 giây, một lượt mỗi bên; hai lượt live khác nhau nên chịu nhiễu của cảnh.

| | Không ghi video | Có ghi video |
|---|---|---|
| FPS xử lý | 13,32 | 11,33 |
| Inference p50 / p95 | 201 / 244 ms | 238 / 294 ms |
| Đọc đến kết quả p50 / p95 | 316 / 383 ms | 351 / 438 ms |
| Khoảng cách giữa hai kết quả p95 | 177 ms | 198 ms |

Video ghép được: 691 frame (đúng bằng số frame đã suy luận), 59,4 giây, 268 MB (MJPG), 0 lỗi. Chênh lệch phù hợp với chi phí vẽ và nén MJPG trên cùng CPU với suy luận; chưa đo riêng, và chưa thử đưa bộ nén sang CPU riêng bằng `--capture-cpus`.

Một lượt trước đó hỏng vì một trong ba kết nối RTSP không mở được (4 lần thử); lượt chạy lại với số lần kết nối lại lớn hơn thì cả ba kết nối đều tốt. Nguyên nhân chưa xác định. Hiện một mảnh hỏng làm dừng cả chiến dịch.

## 7. Cấu hình khuyến nghị và cách chạy

FP32, `allow_spinning=1`, `queue_capacity=1`, VsxLayerNorm, một camera chia 3 worker × 4 thread.

```bash
cd /root/Workspaces/IBM-Power-11-
source .venv-cpu/bin/activate
export ONNXRUNTIME_ROOT=/home/models/stack/onnxruntime-1.27.0
export OpenCV_DIR=/home/models/stack/opencv4/lib/cmake/opencv4
C=/home/models/stack/opencv4/lib
export LDFLAGS="-Wl,-rpath,$C -Wl,--no-as-needed $C/libstdc++.so.6"
BUILD_JOBS=8 bash scripts/build_core.sh power-camera build-power-camera

python scripts/replace_layernorm.py --model /home/models/models/rfdetr_medium_traffic_576.onnx \
  --output /home/models/models/rfdetr_medium_traffic_576_vsxln.onnx   # chỉ một lần
```

Bắt đầu từ `configs/camera-core-rfdetr-traffic.json` (đã có `allow_spinning=1`, `queue_capacity=1`), rồi sửa:

- `binary`: `build-power-camera/rfdetr_camera`
- `runtime_library`: đường dẫn `libonnxruntime.so.1.27.0`
- `session.model`: file `_vsxln.onnx`
- `session.custom_ops_library`: đường dẫn tuyệt đối tới `build-power-camera/librfdetr_ops.so`
- `workers[0].sources[0]`: `id` và URL camera (file cấu hình chứa mật khẩu: `chmod 600`, không commit)

```bash
python scripts/worker_plan.py --config configs/<file>.json --output configs/<file>-local.json \
  --threads 4 --smt-limit 1 --max-workers 3 --shards 3
python scripts/camera_service.py --config configs/<file>-local.json --output runs/<tên-mới>
python scripts/live_summary.py runs/<tên-mới>
```

## 8. Công cụ đã viết

| Công cụ | Việc |
|---|---|
| `scripts/worker_plan.py` | Gán CPU và NUMA; `--shards`, `--sessions`, `--workers-per-node`, `--capture-cpus` |
| `scripts/ab_interleaved.py` | A/B xen kẽ, gộp mọi worker |
| `scripts/live_summary.py` | FPS, độ trễ, độ mượt theo từng camera |
| `scripts/compare_detections.py` | So khớp tuyệt đối, hoặc `--agreement` (recall, precision theo dải score) |
| `scripts/replace_layernorm.py`, `core/ops/` | Custom op LayerNorm |
| `scripts/quantize_int8.py` | Lượng tử hóa INT8 |
| `scripts/thread_cpu.py` | CPU theo từng thread (đo chi phí giải mã) |
| `scripts/probe_mma_toolchain.sh` | Kiểm compiler và HWCAP |
| `core/apps/record_clip.cpp` | Ghi clip cố định từ stream |

Lỗi đã sửa đáng nhớ: gắn bộ nhớ NUMA luôn lỗi `EINVAL` vì `set_mempolicy` cần `maxnode = node + 2`.

## 9. Giới hạn

- Số live của cấu hình khuyến nghị chỉ có **một lượt**; cảnh thay đổi giữa các lượt.
- Chưa có tập nhãn: không có mAP hay recall thật.
- Chưa chạy soak dài, chưa thử mất kết nối và kết nối lại trên cấu hình chia mảnh. Sau khi một mảnh kết nối lại, chỉ số frame của nó có thể lệch với các mảnh khác.
- `inference_sessions` mới đo trên replay.
- Spinning chiếm CPU của LPAR dùng chung.
- `MANIFEST.sha256` đã cũ so với mã nguồn.

## 10. Việc tiếp theo

| Ưu tiên | Việc | Lý do |
|---|---|---|
| 1 | Lặp lại lượt live của cấu hình khuyến nghị, chạy soak ít nhất 1 giờ | Xác nhận số liệu và độ ổn định |
| 2 | Dựng tập nhãn giao thông nhỏ | Điều kiện để đánh giá độ chính xác và quyết định INT8 |
| 3 | Custom op GELU và Softmax | Mỗi mục khoảng 7% chu kỳ |
| 4 | Đề nghị quản trị viên PowerVM xem lại virtual CPU, entitlement, tải nền | Pool 15 core là trần chính |
| 5 | Khảo sát Spyre (chỉ đọc trước) | Chưa xác minh runtime và khả năng chạy RF-DETR; Spyre không giảm chi phí giải mã |
| 6 | Đổi mật khẩu root của server và mật khẩu camera | Cả hai đã bị chia sẻ dạng văn bản trong quá trình làm việc |

## 11. Tài liệu tham chiếu

- [IBM REDP-5612, Matrix-Multiply Assist Best Practices Guide](https://www.redbooks.ibm.com/redpapers/pdfs/redp5612.pdf)
- [IBM SG24-8592, Implementing AI on Power11](https://www.redbooks.ibm.com/redbooks/pdfs/sg248592.pdf)
- [IBM Power10 Performance Quick Start Guides](https://www.ibm.com/support/pages/system/files/inline-files/Power10_Performance_Quick_Start_Guides.pdf)
- [ONNX Runtime threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- [RF-DETR ONNX export](https://rfdetr.roboflow.com/latest/exports/onnx/)
