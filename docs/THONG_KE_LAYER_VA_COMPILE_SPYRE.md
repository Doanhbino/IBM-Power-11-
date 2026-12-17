# Báo cáo Thống kê Layer & Bộ Kit Offline Compile-Only cho IBM Spyre

**Mục đích:** Kiểm kê toàn bộ cấu trúc layer/toán tử của các họ mô hình **Face Detection**, **Aroface (Face Recognition)**, **Person + Face**, **RT-DETR Base (COCO 80 lớp cho Giao thông & Người)** và **Traffic Detection (YOLO11m, RF-DETR)**; đồng thời biên dịch tĩnh (transpile) sang gói PyTorch `FP16` độc lập không phụ thuộc thư viện ngoài để đẩy thẳng vào container `vllm-spyre` thực hiện **Compile-Only & Thống kê Layer** *(tuyệt đối không chạy suy luận dữ liệu / benchmark)*.

**Thư mục bộ Kit đã đóng gói sẵn sàng đẩy lên Server (`396 MB`):**  
`dist/spyre_compile_kit/`

---

## 1. Kiểm kê tổng thể 14 Model gốc trong `/home/doanh/onnx_models/`

Kết quả phân tích tĩnh cấu trúc đồ thị ONNX (không thực thi suy luận) bằng `scripts/spyre_model_compiler.py` (dữ liệu gốc lưu tại `reports/spyre_layer_audit.json`):

| Nhóm | File ONNX gốc | Opset | Input Shape gốc | Tổng Node ONNX | Tham số (Triệu) | Ước tính FP16 (MB) | Vừa 64MB L3 Spyre? | Toán tử đặc biệt / Động | Phân loại Compile Spyre |
|---|---|---:|---|---:|---:|---:|---|---|---|
| **Aroface (Recog)** | `face/aroface_adaface_webface12m.onnx` | 13 | `[B, 3, 112, 112]` | 255 | 65.16M | 124.28 MB | Không *(LPDDR5)* | *Không có (0)* | **Sẵn sàng 100% (Static FP16)** |
| **AdaFace (Recog)** | `face/adaface_ir101_webface12m.onnx` | 12 | `[B, 3, 112, 112]` | 308 | 65.16M | 124.28 MB | Không *(LPDDR5)* | *Không có (0)* | **Sẵn sàng 100% (Static FP16)** |
| **Face Detect** | `face/faces.onnx` *(YOLOv5-face FP16)* | 12 | `[B, 3, 640, 640]` | 674 | 21.06M | 40.17 MB | **Có** | Đuôi giải mã `Detect` (12 node động) | **Cắt đuôi sau 3 lớp `Conv 1×1`** |
| **Face Detect** | `face/faces_int8.onnx` | 13 | `[1, 3, 640, 640]` | 1.194 | 21.37M | — | — | `QuantizeLinear` (166), `Dequantize` (342) | Bản QDQ INT8 cho CPU; không đưa lên Spyre FP16 |
| **Face Detect** | `face/scrfd_10g_bnkps_batch_nms.onnx` | 11 | `[B, 3, H, W]` | 273 | 4.23M | 8.08 MB | **Có** | `NonMaxSuppression` (1), `GatherND` (1), `Range` (6) | **Cắt trước `post_0` / `NMS` (giữ 9 đầu Conv)** |
| **Person + Face** | `person/person_face_640.onnx` | 13 | `[1, 3, 640, 640]` | 188 | 4.61M | 8.80 MB | **Có** | *Không có (0)* *(đã tách sẵn NMS)* | **Sẵn sàng 100% (Static FP16)** |
| **Person + Face** | `person/scrfd_yolov8_person_batch_nms.onnx` | 13 | `[B, 3, 640, 640]` | 619 | 4.62M | 8.82 MB | **Có** | `NonMaxSuppression` (2), `TopK` (1), `ScatterND` (2), `GatherND` (3) | Đã có bản sạch tương đương là `person_face_640.onnx` |
| **RT-DETR Base (Người & Giao thông)** | `person/rtdetrv2-r18-120e.onnx` *(COCO 80 lớp)* | 16 | `[1, 3, 640, 640]` | 970 | 20.18M | 38.50 MB | **Có** | `TopK` (1), `GridSample` (9), `GatherElements` (2) | **Đóng gói cả Bản Full & Bản Cắt Static Encoder** |
| **RT-DETR Base (Biến thể DSP)** | `person/rtdetrv2-r18-dsp_3x.onnx` *(COCO 80 lớp)* | 16 | `[1, 3, 640, 640]` | 2.304 | 20.43M | 38.97 MB | **Có** | `Where` (72), `ScatterND` (18), `TopK` (1) | Thay `GridSample` bằng 200+ nút rời rạc cho Qualcomm HTP; trên Spyre ưu tiên bản gốc `120e` |
| **Traffic (YOLO)** | `traffic/yolo11m_traffic.onnx` *(4 lớp)* | 17 | `[1, 3, 640, 640]` | 403 | 20.08M | 38.30 MB | **Có** | *Không có (0)* *(có khối Attention C2PSA)* | **Sẵn sàng 100% (Static FP16)** |
| **Traffic (RF-DETR)** | `traffic/rfdetr_medium_traffic_576.onnx` *(4 lớp)* | 17 | `[1, 3, 576, 576]` | 1.666 | 32.02M | 61.07 MB | **Có** | `TopK` (1), `GridSample` (4), `Where` (8), `GatherElements` (2) | **Đóng gói cả Bản Full & Bản Cắt Static Encoder** |
| **Traffic (RF-DETR)** | `traffic/rfdetr_medium_Trafic-Vehicle.onnx` *(5 lớp)* | 17 | `[1, 3, 576, 576]` | 1.666 | 32.02M | 61.07 MB | **Có** | Giống bản `traffic_576` (khác số lớp đầu ra) | Cùng kiến trúc với `rfdetr_medium_traffic_576` |
| **Traffic (CPU Opt)** | `traffic/rfdetr_vsxln.onnx` | 17 | `[1, 3, 576, 576]` | 1.666 | 32.02M | — | — | `com.rfdetr::VsxLayerNorm` (51) | Bản chuyên dụng cho CPU Power11 VSX |
| **Traffic (CPU INT8)** | `traffic/rfdetr_int8_trial.onnx` | 17 | `[1, 3, 576, 576]` | 2.213 | 32.51M | — | — | `QuantizeLinear` (210), `Dequantize` (337) | Bản QDQ INT8 cho CPU Power11 MMA |

---

## 2. Giải pháp Kỹ thuật Đóng gói Offline cho Container `vllm-spyre`

Trong báo cáo thực nghiệm trước trên server IBM Power11, container `registry.redhat.io/rhaiis/vllm-spyre-rhel9:3.3` có **3 đặc thù bắt buộc phải xử lý từ trước khi đẩy model lên**:
1. **Container hoàn toàn Offline (không ra được PyPI)** và chỉ cài sẵn `PyTorch 2.7.1` + `torch_sendnn` (không có sẵn `onnx` hay `onnx2torch`).
2. **`torch_sendnn` yêu cầu Static Shape tuyệt đối (`COMPILATION_MODE=offline`)**: Các nhánh tính toán kích thước động thường sinh ra khi xuất ONNX (`Shape → Gather → Unsqueeze → Concat → ConstantOfShape → Reshape/Resize`) rất dễ làm trình biên dịch Spyre báo lỗi `what(): map::at / compile_graph failed`.
3. **Nguy cơ tràn số `FP16` (`max = 65504`) ở lớp `BatchNormalization`** của các mạng sâu như `aroface` nếu giữ `running_var` thô ở `FP16`.

Để giải quyết triệt để cả 3 vấn đề trên, công cụ `scripts/spyre_model_compiler.py` đã thực hiện **Biên dịch tĩnh trước (Ahead-of-Time Static Shape Folding & Codegen)** trên `torch.device("meta")` *(không chạy suy luận dữ liệu)*:
* **Gập toàn bộ nhánh tính Shape động thành hằng số nguyên tĩnh (Static Tuple Literals):** Mọi lệnh `Reshape`, `Expand`, `Tile`, `Resize/Interpolate`, `Slice` đều nhận tham số kích thước tĩnh cố định.
* **Hạ `BatchNormalization` sang phép nhân-cộng tuyến tính (`x * scale_eff + bias_eff`) tính trước ở `FP64`:** Triệt tiêu hoàn toàn nguy cơ tràn số `running_var` ở `FP16` và giảm một nửa số buffer trạng thái.
* **Sinh mã nguồn `nn.Module` thuần PyTorch (`model.py` + `weights_fp16.pt`):** Chỉ dùng duy nhất `import torch`, đạt **100% `subgraphs = 1, graph_breaks = 0`** khi kiểm chứng qua `torch._dynamo`!

---

## 3. Thống kê Chi tiết Layer & GFLOPs của 9 Gói Model trong `dist/spyre_compile_kit/`

### 3.1. Bảng tổng hợp 9 Target đưa lên Spyre Compile

| STT | Tên gói (`slug`) | Input tĩnh (`FP16`) | Node ONNX gốc | Layer thực thi sau gập tĩnh | TorchDynamo ATen Ops | Dynamo Graph Breaks | Khối lượng tính toán (`B=1`) | Trọng số `FP16` | Nằm gọn 64MB L3 Spyre? | Các Batch tĩnh hỗ trợ ngay |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | **`aroface_webface12m`** | `[B, 3, 112, 112]` | 255 | **255** | **306** | **0** | **24.18 GFLOPs** | 124.23 MB | Không *(LPDDR5)* | `B = 1, 4, 8, 16` |
| 2 | **`faces_yolov5_spyre_cut`** | `[B, 3, 640, 640]` | 674 | **296** | **297** | **0** | **48.19 GFLOPs** | 40.14 MB | **Có** | `B = 1, 4, 8` |
| 3 | **`scrfd_10g_spyre_cut`** | `[B, 3, 640, 640]` | 273 | **121** | **121** | **0** | **26.68 GFLOPs** | 8.06 MB | **Có** | `B = 1, 4, 8` |
| 4 | **`person_face_640`** | `[B, 3, 640, 640]` | 188 | **166** | **166** | **0** | **28.86 GFLOPs** | 8.80 MB | **Có** | `B = 1, 4, 8` |
| 5 | **`rtdetrv2_r18_base_encoder`** | `[1, 3, 640, 640]` | 313 *(cắt)* | **251** | **251** | **0** | **54.77 GFLOPs** *(90.5%)* | 31.50 MB | **Có** | `B = 1` |
| 6 | **`rtdetrv2_r18_base_full`** | `[1, 3, 640, 640]` | 970 | **680** | **684** | **0** | **60.50 GFLOPs** *(100%)* | 38.25 MB | **Có** | `B = 1` |
| 7 | **`yolo11m_traffic`** | `[1, 3, 640, 640]` | 403 | **403** | **424** | **0** | **67.78 GFLOPs** | 38.29 MB | **Có** | `B = 1` |
| 8 | **`rfdetr_medium_traffic_encoder`** | `[1, 3, 576, 576]` | 875 *(cắt)* | **626** | **628** | **0** | **73.51 GFLOPs** *(94.0%)* | 45.04 MB | **Có** | `B = 1` |
| 9 | **`rfdetr_medium_traffic_full`** | `[1, 3, 576, 576]` | 1.666 | **1.059** | **1.066** | **0** | **78.20 GFLOPs** *(100%)* | 57.30 MB | **Có** | `B = 1` |

---

### 3.2. Phân rã cấu trúc Layer theo từng Model

#### (1) `aroface_webface12m` — Nhận dạng khuôn mặt (Aroface / AdaFace iResNet101, `112×112`)
* **Đầu ra:** `embedding [B, 512]` (`float16`).
* **Thống kê Layer thực thi (255 ONNX layers → 306 Dynamo ops):**
  * Tính toán đại số tuyến tính (`24.18 GFLOPs`): `Conv2d` × **103** (`24.1535 GFLOPs`), `Linear (Gemm)` × **1** (`0.0257 GFLOPs`).
  * Chuẩn hóa & Kích hoạt: `BatchNormalization` (đã hạ thành cặp `Mul` + `Add` tĩnh) × **51**, `PRelu` × **50**.
  * Cộng nhánh tắt Residual & Duỗi phẳng: `Add` × **49**, `Flatten` × **1**.
* **Đánh giá Compile Spyre:** Đồ thị tuyến tính thuần khiết 100%, không có bất kỳ phép thay đổi kích thước hay rẽ nhánh nào. Toán tử duy nhất cần xác nhận trên `torch_sendnn` là `F.prelu` (đã có bài test riêng `PRelu_Aroface` trong `--probe-ops`). Vì trọng số `124.23 MB` lớn hơn bộ đệm L3 `64 MB` trên chip của 1 card Spyre, model này hưởng lợi cực lớn khi compile với `Batch = 8` hoặc `16`.

#### (2) `faces_yolov5_spyre_cut` — Phát hiện khuôn mặt (`face/faces.onnx`, `640×640`)
* **Điểm cắt đồ thị:** Cắt ngay sau 3 lớp tích chập chiếu đầu ra của `Detect` (`/model.23/m.{0,1,2}/Conv_output_0`), xuất 3 tensor tĩnh `[B, 48, 80, 80]`, `[B, 48, 40, 40]`, `[B, 48, 20, 20]`; loại bỏ trọn vẹn 378 nút hằng số & giải mã lưới động phía sau (giống hệt kiến trúc `spyre_yolo.py` đã thành công trong báo cáo trước, nhưng `faces.onnx` là bản lớn **48.19 GFLOPs / 40.14 MB FP16**).
* **Thống kê Layer thực thi (296 layers → 297 Dynamo ops):**
  * `Conv2d` × **88** (`48.1886 GFLOPs`), `Sigmoid` × **85** + `Mul` × **85** (hàm kích hoạt `SiLU`), `Add` × **14**, `Concat` × **14**, `MaxPool2d` × **4** (SPPF), `Interpolate (nearest)` × **2**, `Pad` × **1**, `Cast` × **4**.

#### (3) `scrfd_10g_spyre_cut` (`face`) & (4) `person_face_640` (`person` + `face`)
* **`scrfd_10g_spyre_cut` (121 layers, `26.68 GFLOPs`, chỉ `8.06 MB` FP16):**
  * Cắt bỏ hoàn toàn 152 nút hậu xử lý/NMS (`post_0 .. NonMaxSuppression .. GatherND`), giữ lại 9 đầu ra tích chập tĩnh cho 3 mức tỉ lệ (`80×80`, `40×40`, `20×20` × `cls, reg, kps`).
  * Chỉ gồm 7 toán tử cơ bản nhất: `Conv2d` (58), `Relu` (36), `Add` (17), `Mul` (4), `AvgPool2d` (3), `Interpolate` (2), `MaxPool2d` (1).
* **`person_face_640` (166 layers, `28.86 GFLOPs`, chỉ `8.80 MB` FP16):**
  * Mô hình gộp phát hiện đồng thời **Người + Khuôn mặt** đã cắt sạch NMS ngay từ gốc: xuất 9 tensor mặt (SCRFD) + 3 tensor người (`[B, 65, 80, 80]`, `[B, 65, 40, 40]`, `[B, 65, 20, 20]`).
  * Toàn bộ trọng số chỉ `8.80 MB` — nhỏ hơn **7 lần** so với `64 MB` L3 scratchpad trên chip Spyre!
  * Chỉ gồm 9 toán tử tĩnh: `Conv2d` (76), `Relu` (36), `Add` (17), `Mul` (16), `Sigmoid` (12), `AvgPool2d` (3), `Concat` (3), `Interpolate` (2), `MaxPool2d` (1).

#### (5) & (6) `rtdetrv2_r18_base_encoder` vs. `rtdetrv2_r18_base_full` — RT-DETR Base (COCO 80 lớp cho Giao thông & Người, `640×640`)
Đây là phát hiện quan trọng nhất phục vụ quyết định kiến trúc RT-DETR trên IBM Spyre:
* **Phân bổ khối lượng tính toán giữa Encoder và Decoder:**
  * **Phần 1 — `rtdetrv2_r18_base_encoder` (ResNet18vd Backbone + AIFI Transformer Encoder + CCFPN + Encoder Score/BBox Heads, 251 layers):** Gánh tới **`54.77 GFLOPs` / `60.50 GFLOPs` = `90.5%` tổng khối lượng tính toán của toàn mô hình!** Trong đó `Conv2d` (57 lớp) chiếm `50.31 GFLOPs`, `MatMul` Self-Attention (12 lớp) chiếm `4.40 GFLOPs`, `Linear` chiếm `0.05 GFLOPs`. Phần này **100% tĩnh, KHÔNG chứa `TopK` và KHÔNG chứa `GridSample`**.
  * **Phần 2 — Khối 3-layer MSDeformAttn Decoder (nằm trong `rtdetrv2_r18_base_full`, 429 layers còn lại):** Chỉ tiêu tốn đúng **`5.73 GFLOPs` (`9.5%` tổng FLOPs)**, nhưng chứa `TopK` × **1** (`k=300` chọn query), `GatherElements` × **2** và `GridSample` × **9** (lấy mẫu song tuyến tính Deformable Attention trên 3 tầng đặc trưng).
* **Chiến lược biên dịch trên Spyre:**
  * Bộ probe sẽ biên dịch thử **`rtdetrv2_r18_base_full` trước**. Nếu `torch_sendnn` hỗ trợ `F.grid_sample` và `torch.topk`, toàn bộ 100% RT-DETRv2 chạy gọn trên Spyre!
  * Ngay cả trong trường hợp `torch_sendnn` báo chưa hỗ trợ `grid_sample`, ta dùng ngay gói **`rtdetrv2_r18_base_encoder`** để đẩy **90.5% khối lượng tính toán (`54.77 GFLOPs`)** xuống Spyre, và chỉ để `5.73 GFLOPs` phần Decoder chạy gối đầu trên CPU Power11 MMA!

#### (7) `yolo11m_traffic` (`640×640`) & (8, 9) `rfdetr_medium_traffic` (`576×576`)
* **`yolo11m_traffic` (403 layers → 424 Dynamo ops, `67.78 GFLOPs`, `38.29 MB` FP16):**
  * Bao gồm cả khối tích chập lẫn khối Self-Attention `C2PSA` (`Conv2d` × 113 = `67.65 GFLOPs`, `MatMul` × 2 = `0.12 GFLOPs`, `Softmax` × 2, `Sigmoid` × 102, `Mul` × 103, `Concat` × 26, `Split` × 10). Không có NMS hay bất kỳ toán tử động nào trong đồ thị.
* **`rfdetr_medium_traffic_encoder` (`73.51 GFLOPs` = `94.0%` tổng FLOPs) vs. `rfdetr_medium_traffic_full` (`78.20 GFLOPs`):**
  * Khác với RT-DETRv2 nặng về `Conv2d`, RF-DETR Medium nặng về nhân ma trận Transformer: `MatMul` chiếm tới **`73.54 GFLOPs` (`94%`)**, `Conv2d` chỉ `4.50 GFLOPs`, đi kèm `LayerNorm` × **51**, `Softmax` × **20**, `Erf (GELU)` × **12**.
  * Việc gập hằng số tĩnh đã loại bỏ **607 nút rác tính toán shape** (từ 1.666 nút ONNX xuống còn 1.059 layer sạch), và bản `_encoder` tách riêng toàn bộ 94% FLOPs tĩnh trước `TopK` (1) và `GridSample` (4).

---

## 4. Quy trình Đẩy lên Server IBM Power11 & Chạy Compile-Only (Không chạy suy luận)

Toàn bộ gói `dist/spyre_compile_kit/` đã có sẵn `spyre_env.sh`, `spyre_compile_probe.py`, `kit_index.json` và 9 thư mục model PyTorch `FP16`.

### Bước 1: Đẩy bộ Kit từ máy hiện tại lên Server Power11
Từ thư mục gốc dự án `/home/doanh/power11-rfdetr-baseline`, chạy lệnh:

```bash
bash scripts/push_spyre_kit.sh <user@dia-chi-ip-power11> /home/models/spyre_compile_kit
```

*(Hoặc nếu copy thủ công qua máy trung gian: nén `tar -czf spyre_compile_kit.tar.gz -C dist spyre_compile_kit` rồi giải nén tại `/home/models/spyre_compile_kit` trên server).*

### Bước 2: Thực hiện Compile-Only & Thống kê Layer trong Container `vllm-spyre`
SSH vào server Power11, chọn 1 card Spyre đang rảnh (ví dụ `0484:70:00.0` trong dải `0483`–`0486`) và chạy:

```bash
podman run --rm -it --user 0 --privileged \
  -v /dev/vfio:/dev/vfio \
  -v /home/models/spyre_compile_kit:/workspace/spyre_compile_kit \
  registry.redhat.io/rhaiis/vllm-spyre-rhel9:3.3 \
  bash -lc '
    cd /workspace/spyre_compile_kit &&
    source spyre_env.sh 0484:70:00.0 &&
    python3 spyre_compile_probe.py \
      --mode sendnn-compile \
      --probe-ops \
      --batch-sizes 1 4 8 \
      --output-dir /workspace/spyre_compile_kit/results_power11
  '
```

### Bước 3: Kết quả thu về từ Server
Sau khi lệnh biên dịch kết thúc (không cần internet, không cần dataset, không chạy vòng lặp suy luận), thư mục `results_power11/` sẽ sinh ra 2 file báo cáo hoàn chỉnh:
1. `results_power11/compile_probe_summary.md`:
   * Bảng trạng thái `COMPILE_OK` / `COMPILE_FAILED` và **thời gian biên dịch thực tế (giây)** của từng model ở `Batch = 1, 4, 8`.
   * Số lượng Subgraph được `torch_sendnn` nhận và thống kê chi tiết các toán tử ATen bên trong.
   * **Ma trận tương thích 14 toán tử thị giác (`Micro-Operator Compile Matrix`)**: Cho biết chính xác `Conv2d`, `DepthwiseConv`, `Linear`, `MatMul 4D`, `LayerNorm`, `PRelu`, `SiLU`, `GELU (Erf)`, `Softmax`, `MaxPool2d`, `AvgPool2d`, `Interpolate`, `TopK`, `GridSample` toán tử nào pass 100%, toán tử nào cần cắt về CPU.
2. `results_power11/compile_probe_report.json`:
   * Hồ sơ JSON chi tiết kèm trích xuất tự động dòng lỗi C++ gốc từ `/tmp/spyre-ffdc-*` (`DtException` / `what()` / `ERRR`) cho bất kỳ đồ thị nào gặp toán tử chưa hỗ trợ.
