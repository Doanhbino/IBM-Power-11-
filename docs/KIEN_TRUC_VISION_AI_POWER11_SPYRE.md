# Kiến trúc Kỹ thuật Hệ thống Vision AI trên Máy chủ IBM Power11 và Cụm Tăng tốc IBM Spyre

**Tài liệu:** Thiết kế Kiến trúc & Định hướng Kỹ thuật Vision AI (Power11 CPU MMA/VSX + 8× IBM Spyre)  
**Dự án cơ sở:** `power11-rfdetr-baseline`  
**Ngày lập:** 17/12/2026  

---

## Mục lục

1. [Tổng quan bài toán và hạ tầng mục tiêu](#1-tổng-quan-bài-toán-và-hạ-tầng-mục-tiêu)
2. [Đúc kết thực nghiệm từ hai nhánh đã kiểm chứng (CPU Power11 MMA vs. Card IBM Spyre)](#2-đúc-kết-thực-nghiệm-từ-hai-nhánh-đã-kiểm-chứng-cpu-power11-mma-vs-card-ibm-spyre)
3. [Phân tích chuyên sâu 3 trụ cột tối ưu hiệu năng](#3-phân-tích-chuyên-sâu-3-trụ-cột-tối-ưu-hiệu-năng)
   - [3.1. Trụ cột 1: Kiến trúc Pipeline gối đầu bất đồng bộ (Asynchronous Pipelining)](#31-trụ-cột-1-kiến-trúc-pipeline-gối-đầu-bất-đồng-bộ-asynchronous-pipelining)
   - [3.2. Trụ cột 2: Khai thác 32 lõi Spyre bằng Dynamic Micro-Batching (Batch = 4, 8, 16)](#32-trụ-cột-2-khai-thác-32-lõi-spyre-bằng-dynamic-micro-batching-batch--4-8-16)
   - [3.3. Trụ cột 3: Tối ưu tập lệnh gốc Power ISA 3.1 (VSX) & Fused Zero-Copy Preprocessing](#33-trụ-cột-3-tối-ưu-tập-lệnh-gốc-power-isa-31-vsx--fused-zero-copy-preprocessing)
4. [Kiến trúc tổng thể hệ thống Vision AI lai (Hybrid Power11 + 8× Spyre)](#4-kiến-trúc-tổng-thể-hệ-thống-vision-ai-lai-hybrid-power11--8-spyre)
   - [4.1. Sơ đồ kiến trúc luồng dữ liệu 4 tầng](#41-sơ-đồ-kiến-trúc-luồng-dữ-liệu-4-tầng)
   - [4.2. Phân bổ phần cứng lai (Hybrid Compute Mapping) cho Pipeline 9 bước](#42-phân-bổ-phần-cứng-lai-hybrid-compute-mapping-cho-pipeline-9-bước)
   - [4.3. Mẫu thiết kế Tách đồ thị (Graph Partitioning Pattern) trên `torch_sendnn`](#43-mẫu-thiết-kế-tách-đồ-thị-graph-partitioning-pattern-trên-torch_sendnn)
   - [4.4. Chiến lược giải quyết nút thắt Giải mã Video (RTSP H.264/H.265)](#44-chiến-lược-giải-quyết-nút-thắt-giải-mã-video-rtsp-h264h265)
   - [4.5. Quy hoạch NUMA, PowerVM LPAR và Chịu lỗi (Fault Isolation)](#45-quy-hoạch-numa-powervm-lpar-và-chịu-lỗi-fault-isolation)
5. [Mô hình định lượng hiệu năng & Lộ trình triển khai 4 giai đoạn](#5-mô-hình-định-lượng-hiệu-năng--lộ-trình-triển-khai-4-giai-đoạn)

---

## 1. Tổng quan bài toán và hạ tầng mục tiêu

### 1.1. Yêu cầu nghiệp vụ và SLA hệ thống
Hệ thống hướng tới bài toán phân tích video thông minh quy mô lớn (tham chiếu bài toán **2.000 camera giao thông**, vận hành liên tục 24/7), trong đó mỗi máy chủ IBM Power11 đóng vai trò một nút xử lý tập trung nhiều luồng camera đồng thời:

| Hạng mục | Thông số kỹ thuật & Mục tiêu SLA |
|---|---|
| **Nguồn video đầu vào** | RTSP, chuẩn nén H.264/H.265 (ưu tiên H.265), độ phân giải tối thiểu 4MP (`2560×1440`), 20–25 FPS, bitrate 4–8 Mbps/camera |
| **Pipeline AI đầy đủ (9 bước)** | (1) Decode video → (2) Phát hiện phương tiện (`RT-DETR` / `RF-DETR` / `YOLO`) → (3) Tracking đối tượng → (4) Phát hiện biển số (`RT-DETR`) → (5) Nhận dạng ký tự biển số (`Attention OCR`) → (6) Phân loại màu xe → (7) Phân loại màu biển số → (8) Nhận dạng hãng/mẫu xe → (9) Xử lý logic nghiệp vụ & sinh cảnh báo |
| **Tần suất xử lý AI mục tiêu** | Khởi điểm `5 FPS/camera`, mở rộng dần `10 → 15 → 20 FPS/camera` |
| **Độ trễ xử lý End-to-End** | `p95 ≤ 1.000 ms` (1 giây) |
| **Độ trễ sinh sự kiện cảnh báo** | `p95 ≤ 3.000 ms` (3 giây) kể từ khi đủ điều kiện nghiệp vụ |
| **Tỷ lệ rớt khung hình ngoài chủ đích** | `≤ 5%` trên tổng số khung hình mục tiêu cần suy luận |

### 1.2. Kiến trúc phần cứng máy chủ IBM Power11 & Cụm IBM Spyre
Máy chủ thử nghiệm sở hữu **hai tầng năng lực tính toán AI độc lập nhưng bổ trợ chặt chẽ cho nhau** (chi tiết theo tài liệu IBM Redbooks `SG24-8590`, `SG24-8592` và `REDP-5612`):

```mermaid
flowchart TB
    subgraph HOST["Máy chủ IBM Power11 (ppc64le, RHEL 9.x, PowerVM)"]
        direction LR
        subgraph NUMA0["NUMA Node 0 (Chip Power11)"]
            C0["Các Core SMT8\n4× MMA Engine + SIMD VSX/core\nL2 2MB/core, L3 dùng chung"]
            M0["RAM DDR5 (OMI) cục bộ Node 0"]
            C0 --- M0
        end
        subgraph NUMA1["NUMA Node 1..3 (Chip Power11)"]
            C1["Các Core SMT8\n4× MMA Engine + SIMD VSX/core\nL2 2MB/core, L3 dùng chung"]
            M1["RAM DDR5 (OMI) cục bộ Node 1..3"]
            C1 --- M1
        end
    end

    subgraph DRAWER["Khay mở rộng ENZ0 PCIe Gen4 (2× Fanout ENZA)"]
        direction LR
        S1["Card IBM Spyre #1..#4\n32 AI Cores / card\n128 GB LPDDR5, 75W, >300 TOPS"]
        S2["Card IBM Spyre #5..#8\n32 AI Cores / card\n128 GB LPDDR5, 75W, >300 TOPS"]
    end

    HOST <==>|"Bus PCIe x16 (hoạt động ở tốc độ Gen4 16 GT/s, driver vfio-pci)"| DRAWER
```

| Đặc tính kỹ thuật | Tầng CPU IBM Power11 (On-chip AI) | Tầng Card IBM Spyre (Off-chip PCIe AI Accelerator) |
|---|---|---|
| **Vi kiến trúc tính toán** | Tối đa 16 core/chip, SMT8 (8 luồng phần cứng/core), tần số 3.8–4.4 GHz; mỗi core tích hợp **4 bộ nhân ma trận MMA** (8 thanh ghi tích lũy 512-bit) và các đơn vị vector **VSX 128-bit** (ISA 3.1) | Chip Samsung 5nm, 75W; mỗi card có 34 core (trong đó **32 AI core hoạt động**). Mỗi AI core gồm **2 corelet**, mỗi corelet chứa mảng `8×8 Processing Tile (PT)` + `2 MB` L3 scratchpad + mảng PE/SFP (xử lý hàm kích hoạt, chuẩn hóa), nối qua **vòng dữ liệu 128-byte data ring** |
| **Cấu hình thực tế trên LPAR** | 240 CPU logic (SMT8), 30 vCPU trên shared pool **15 core vật lý** (entitlement 14.5), 4 NUMA node, ~954 GiB RAM | **8 card IBM Spyre** (`1014:06a7`, gắn `vfio-pci`, ví dụ `0483:70:00.0`..`0486`). Tổng cụm: **256 AI core**, **1 TB LPDDR5**, băng thông nhớ cụm **1.6 TB/s**, tổng hiệu năng đỉnh **>2.400 TOPS** |
| **Độ chính xác số hỗ trợ** | `FP64`, `FP32`, `FP16`, `BF16`, `INT8` | Tối ưu phần cứng cho suy luận độ chính xác thấp: **`FP16`**, `FP8` (trọng số model nạp trên Spyre chạy `FP16`) |
| **Bộ giải mã video phần cứng** | **Không có** ASIC giải mã video riêng; giải mã bằng phần mềm (FFmpeg/CPU VSX) | **Không có** bộ giải mã video (khác với GPU NVIDIA có NVDEC) |
| **Đặc tính lập trình & Runtime** | Linh hoạt tuyệt đối (C++17, ONNX Runtime `CPUExecutionProvider` / MLAS, PyTorch OpenBLAS), hỗ trợ shape động và mọi toán tử phức tạp | Chạy qua container (`vllm-spyre` / `torch_sendnn`, `COMPILATION_MODE=offline`), **yêu cầu shape tĩnh cố định**, mỗi tiến trình giữ độc quyền 1 card qua VFIO, mất `8–15 giây` biên dịch đồ thị khi khởi động |

---

## 2. Đúc kết thực nghiệm từ hai nhánh đã kiểm chứng (CPU Power11 MMA vs. Card IBM Spyre)

Dự án đã thực hiện hai nhánh thử nghiệm độc lập, cung cấp đầy đủ số liệu định lượng thực tế để quyết định kiến trúc:

### 2.1. Nhánh 1: Chạy thuần trên CPU Power11 khai thác MMA & VSX (`power11-rfdetr-baseline`)
Nhóm đã xây dựng toàn bộ pipeline suy luận C++17 (`core/`) kết hợp ONNX Runtime 1.27.0 bản tối ưu cho Power của IBM để chạy mô hình nặng **RF-DETR Medium** (`input 576×576`, 30M tham số, ~86 GFLOP/frame, FP32) trên luồng RTSP trực tiếp:

* **Bằng chứng phần cứng thực thi:** Đã xác minh đủ 3 tầng (`AT_HWCAP2` expose MMA/ISA 3.1 → `libonnxruntime.so` chứa 336 lệnh MMA → `perf` ghi nhận `MlasSgemmKernelPOWER10` chiếm ~58% tổng chu kỳ CPU).
* **Các kỹ thuật tối ưu cốt lõi đã kiểm chứng:**
  1. **Ghim cứng CPU & Bộ nhớ theo NUMA node (`set_mempolicy` + `sched_setaffinity`)** trước khi cấp phát model và tensor, ngăn chặn truy cập bộ nhớ xuyên cáp liên kết chip.
  2. **Bật `allow_spinning=1` cho thread pool ORT:** Xóa bỏ độ trễ đánh thức luồng phụ, giúp tăng **+38% FPS** và triệt tiêu đuôi độ trễ (`p95` giảm 48%).
  3. **Viết Custom Operator C++ `com.rfdetr::VsxLayerNorm` (`core/src/layernorm.cpp`):** Vector hóa bằng lệnh VSX thay thế 51 nút `LayerNormalization` mặc định chưa tối ưu trên Power của ORT, kéo tỷ trọng LayerNorm từ **16.4% xuống 2.1% chu kỳ CPU**, giúp toàn mô hình nhanh thêm **+19%** (khớp tuyệt đối 5.765/5.765 vật thể với IoU ≥ 0.9992).
  4. **Chia mảnh luồng camera (`--shards 3`, 3 worker × 4 thread trên 3 NUMA node) + Rút hàng đợi `queue_capacity=1` (`drop_oldest`):** Đưa tốc độ xử lý 1 camera thật từ **2.73 FPS lên 13.32 FPS** (tăng **4.9 lần**), độ trễ từ lúc đọc frame đến khi ra kết quả `p50 = 316 ms` (`p95 = 383 ms`).
* **Giới hạn vật lý rút ra:**
  * Mỗi frame RF-DETR tiêu tốn `~0.81–0.93 core-giây` trên CPU Power11. Toàn bộ pool 15 core vật lý của LPAR bị bão hòa ở mức **~13.5–15.0 FPS tổng**.
  * Mỗi luồng camera RTSP giải mã bằng FFmpeg trên CPU tiêu tốn **`~0.185 core`** (`~7.4 ms` CPU/frame ở 25 FPS). Nếu mở 50 camera sẽ mất ~9.3 core (62% tổng CPU của LPAR) chỉ để giải mã video trước khi chạy bất kỳ phép suy luận AI nào.

### 2.2. Nhánh 2: Offload mô hình thị giác lên Card IBM Spyre (Báo cáo `yolov5s-face`)
Thử nghiệm trên 1 card IBM Spyre (`0483:70:00.0`) trong container `registry.redhat.io/rhaiis/vllm-spyre-rhel9:3.3` (PyTorch 2.7.1, backend `torch_sendnn`, `COMPILATION_MODE=offline`, input `1×3×640×640` FP16):

* **Vượt rào cản trình biên dịch bằng Tách đồ thị (Graph Partitioning):** Lớp `Detect` nguyên bản của YOLOv5 chứa các phép biến đổi shape/rẽ nhánh không được trình biên dịch Spyre hỗ trợ (`compile_graph failed`). Nhóm đã tách **3 lớp tích chập `Conv 1×1` của đầu `Detect` đưa vào trong đồ thị biên dịch trên Spyre**, và viết lại phần giải mã tọa độ trên CPU theo hướng **chỉ giải mã các ô vượt ngưỡng tin cậy (`conf > 0.3`)** thay vì giải mã toàn bộ 25.200 anchor.
* **Kết quả hiệu năng (chạy tuần tự, Batch = 1):**
  * Tiền xử lý letterbox (CPU, Python): `5.5 ms`
  * Backbone + Neck + Conv Detect (Card Spyre, FP16): **`10.1 ms`** (tương đương năng lực thuần trên card đạt **~99 ảnh/giây**, nhanh gấp **~120 lần** so với chạy mô hình đó trên CPU ở mức `1.233 ms/ảnh`)
  * Giải mã các ô vượt ngưỡng (CPU): `1.6 ms` (giảm từ `35.4 ms` nhờ lọc ngưỡng trước)
  * Hậu xử lý NMS (CPU): `3.9 ms`
  * **Tổng thời gian tuần tự:** **`21.2 ms/ảnh` (`47.2 ảnh/giây`)** trên 1 card Spyre.
* **Kết quả độ chính xác:** Suy luận `FP16` trên Spyre đạt chuẩn tuyệt đối trên 3.226 ảnh WIDER FACE val (`Easy 94.42% / Medium 92.70% / Hard 83.84%`), ngang bằng hoặc nhỉnh hơn thông số công bố; so khớp với CPU `FP32` đạt IoU trung bình `0.995`, sai lệch tọa độ hộp chỉ `0.05 px`.

### 2.3. Kết luận đối chiếu: Tại sao bắt buộc phải đi theo Kiến trúc Lai (Hybrid CPU + Spyre)?

| Tiêu chí | Thuần CPU Power11 (MMA + VSX) | Thuần Spyre (theo cách chạy tuần tự hiện tại) | Kiến trúc Lai Tối ưu (Power11 C++ VSX/MMA + 8× Spyre) |
|---|---|---|---|
| **Thông lượng suy luận** | Thấp với model lớn (~13–15 FPS tổng trên 15 core) | Trung bình (`47 FPS`/card do CPU chặn đường găng & `Batch=1`) | **Rất cao** (mục tiêu `150–300+ FPS`/card; cụm 8 card đạt **>1.200–2.000 FPS**) |
| **Độ linh hoạt toán tử** | Tuyệt đối (chạy mọi op động: TopK, NMS, GridSample, Tracking) | Hạn chế (chỉ nhận shape tĩnh FP16, kén op điều khiển động) | **Tối ưu cả hai:** 95% FLOPs tĩnh chạy trên Spyre, 5% op động chạy trên C++ CPU |
| **Tận dụng tài nguyên** | Nghẽn CPU khi vừa giải mã RTSP vừa chạy AI | Spyre nghỉ >50% thời gian chờ CPU, 32 core Spyre đói dữ liệu ở Batch=1 | **CPU chuyên trách Decode + Fused Preprocess/Postprocess; Spyre chạy 100% chu kỳ** |

---

## 3. Phân tích chuyên sâu 3 trụ cột tối ưu hiệu năng

Từ số liệu đo `21.2 ms/ảnh` (`Spyre ~10.1 ms` + `CPU ~11.0 ms`) ở `Batch = 1` của báo cáo Spyre, có **ba nút thắt kiến trúc lớn** đang kìm hãm hiệu năng thực sự của phần cứng. Dưới đây là phân tích cơ chế vật lý và thiết kế giải pháp cho từng trụ cột.

---

### 3.1. Trụ cột 1: Kiến trúc Pipeline gối đầu bất đồng bộ (Asynchronous Pipelining)

#### A. Bản chất điểm nghẽn hiện tại (Synchronous Serial Execution)
Trong kịch bản đo hiện tại, một luồng điều khiển duy nhất thực thi nối tiếp 3 chặng cho từng bức ảnh:
1. **Chặng 1 (CPU):** Tiền xử lý ảnh `N` mất `T_pre = 5.5 ms` *(lúc này Card Spyre nhàn rỗi 100%)*.
2. **Chặng 2 (Spyre):** Truyền tensor và chạy Backbone ảnh `N` mất `T_spyre = 10.1 ms` *(lúc này luồng CPU đứng chờ kết quả đồng bộ)*.
3. **Chặng 3 (CPU):** Giải mã hộp (`1.6 ms`) + NMS (`3.9 ms`) cho ảnh `N` mất `T_post = 5.5 ms` *(lúc này Card Spyre tiếp tục nhàn rỗi 100%)*.

Tổng thời gian chu kỳ giữa hai ảnh liên tiếp bị cộng dồn tuyến tính:
* `T_chu_kỳ_tuần_tự = T_pre + T_spyre + T_post = 5.5 + 10.1 + 5.5 = 21.1 ~ 21.2 ms` → Thông lượng chỉ đạt `1000 / 21.2 ≈ 47.2 ảnh/s`.
* Hiệu suất bận (Hardware Utilization) của card Spyre chỉ đạt `10.1 / 21.2 ≈ 47.6%`!

#### B. Cơ chế Pipeline gối đầu 3 chặng (3-Stage Overlapped Pipeline)
Khi tách đường ống thành **3 trạm bất đồng bộ nối với nhau qua hàng đợi giới hạn không khóa / ít khóa (Bounded Ring Buffer)**, tại cùng một lát cắt thời gian `t` khi đường ống đã đi vào trạng thái ổn định (steady-state):
* **Trạm 1 (Luồng CPU Preprocess):** Chuẩn bị tensor đầu vào cho ảnh/lô **`N + 1`**.
* **Trạm 2 (Luồng Spyre Executor):** Thực thi suy luận trên card Spyre cho ảnh/lô **`N`**.
* **Trạm 3 (Luồng CPU Postprocess):** Giải mã ô vượt ngưỡng, chạy NMS và xuất kết quả cho ảnh/lô **`N - 1`**.

```mermaid
sequenceDiagram
    participant CPU_PRE as Trạm 1: CPU Preprocess
    participant Q1 as Ring Buffer In (FP16)
    participant SPYRE as Trạm 2: Card IBM Spyre
    participant Q2 as Ring Buffer Out
    participant CPU_POST as Trạm 3: CPU Decode + NMS

    Note over CPU_PRE,CPU_POST: Trạng thái ổn định (Steady-State Overlapped Execution)
    par Chu kỳ K ( ~10.1 - 11.0 ms )
        CPU_PRE->>Q1: Tiền xử lý Ảnh N+1 (5.5 ms)
    and
        Q1->>SPYRE: Nạp Ảnh N
        SPYRE->>Q2: Suy luận Backbone Ảnh N (10.1 ms)
    and
        Q2->>CPU_POST: Nhận feature Ảnh N-1
        CPU_POST->>CPU_POST: Giải mã + NMS Ảnh N-1 (5.5 ms)
    end
```

#### C. Phân tích Toán học: Độ trễ (Latency) vs. Thông lượng (Throughput)
Cần tách bạch hai chỉ số kỹ thuật để thiết kế và đo kiểm chính xác:
1. **Độ trễ đầu-cuối của 1 bức ảnh đơn lẻ (`Latency`):** Bản thân bức ảnh `N` vẫn phải đi qua đủ 3 trạm nối tiếp cộng một lượng nhỏ chi phí đồng bộ hàng đợi (`~0.3–0.5 ms`), nên độ trễ của riêng ảnh `N` vẫn là `~21.5–22.0 ms` (thấp hơn hàng chục lần so với ngưỡng SLA `1.000 ms`).
2. **Chu kỳ xuất kết quả liên tiếp (`Initiation Interval` / `Cycle Time`) và Thông lượng (`Throughput`):**
   * Khi chạy gối đầu, tốc độ xuất kết quả của cả đường ống không còn là tổng thời gian các trạm, mà được quyết định duy nhất bởi **trạm chậm nhất (đường găng / bottleneck)**:
     * **Phương án 2 luồng** *(1 luồng CPU làm cả Preprocess `N+1` lẫn Postprocess `N-1` = `5.5 + 5.5 = 11.0 ms`, chạy song song với 1 luồng Spyre = `10.1 ms`)*: Chu kỳ xuất ảnh = `max(11.0, 10.1) + overhead ≈ 11.5–12.5 ms/ảnh` (~80–87 ảnh/s, tiết kiệm **~42–45%** thời gian chu kỳ).
     * **Phương án 3 luồng độc lập** *(Thread CPU 1 làm Preprocess `5.5 ms` || Thread Spyre làm Backbone `10.1 ms` || Thread CPU 2 làm Postprocess `5.5 ms`)*: Chu kỳ xuất ảnh = `max(5.5, 10.1, 5.5) + overhead ≈ 10.5–11.0 ms/ảnh` → Thông lượng trên **1 card Spyre** tăng vọt từ **`47.2 ảnh/s` lên `~91–95 ảnh/s`** (tăng **gần gấp đôi**, đạt >95% giới hạn vật lý Batch=1 của Spyre)!

#### D. Hai ràng buộc kỹ thuật bắt buộc khi hiện thực hóa trên Spyre
1. **Ràng buộc khóa độc quyền VFIO trên mỗi card Spyre:**
   * Mỗi card Spyre được gắn qua `/dev/vfio` cho **duy nhất 1 tiến trình (process)** tại một thời điểm (mở tiến trình thứ 2 vào cùng địa chỉ PCIe sẽ báo lỗi `RAS::VFIO::DeviceOpenFail: Device or resource busy`), và mỗi lần khởi tạo đồ thị mất `8–15 giây` biên dịch offline.
   * **Giải pháp:** Không bao giờ tạo nhiều tiến trình tranh cùng 1 card, và không khởi chạy lại script theo từng request. Mỗi card Spyre phải được quản lý bởi **1 Tiến trình Daemon duy nhất sống xuyên suốt (Long-lived Spyre Worker Process)**, bên trong có **1 thread chuyên trách gọi `torch_sendnn` liên tục không nghỉ**. Với 8 card trên server (`0483`..`0486`...), hệ thống khởi chạy **8 Daemon độc lập** ghim cố định vào 8 card.
2. **Loại bỏ nghẽn Python GIL (Global Interpreter Lock):**
   * Nếu cả 3 luồng (Preprocess, Spyre, Postprocess) cùng viết bằng Python thuần trong 1 process, việc tranh chấp Python GIL khi thao tác mảng nhỏ sẽ gây trễ (jitter) `1–3 ms` và cản trở sự song song thực sự.
   * **Giải pháp:** Toàn bộ việc đọc RTSP, tiền xử lý, quản lý hàng đợi gối đầu và hậu xử lý NMS được thực thi trong **C++17 Native Threads** (kế thừa trực tiếp `BoundedQueue` trong `core/include/rfdetr/bounded_queue.hpp`), giao tiếp với tiến trình Spyre qua **POSIX Shared Memory (`/dev/shm`) Ring Buffer** hoặc nhúng C++ extension nhả GIL hoàn toàn (`py::gil_scoped_release`).

---

### 3.2. Trụ cột 2: Khai thác 32 lõi Spyre bằng Dynamic Micro-Batching (`Batch = 4, 8, 16`)

#### A. Vì sao `Batch = 1` làm lãng phí 32 lõi tính toán của IBM Spyre?
Theo thiết kế vi kiến trúc của IBM (`SG24-8592` §4.3), mỗi card Spyre sở hữu:
* **32 AI Core hoạt động** = **64 Corelets** (mỗi corelet có mảng nhân tích lũy `8×8 Processing Tiles` + `2 MB` bộ nhớ đệm L3 scratchpad tốc độ cao), liên kết qua vòng dữ liệu `128-byte data ring`, tổng công suất đỉnh **>300 TOPS (FP16)**.
* Card giao tiếp với host Power11 thông qua khay mở rộng **ENZ0 chạy ở tốc độ PCIe Gen4 x16 (`16 GT/s`, băng thông thực tế ~24–28 GB/s)** chứ không phải Gen5.

Khi đưa **1 ảnh lẻ (`Batch = 1`, shape `1×3×640×640`)** của một mô hình gọn như `yolov5s-face` (~16 GFLOPs) xuống Spyre:
1. **Thời gian tính toán thực trên mảng PT là cực nhỏ, phần lớn `10.1 ms` là chi phí cố định (Fixed Overhead):** Với 300 TOPS, 16 tỷ phép tính về mặt lý thuyết chỉ mất chưa tới `0.1–0.3 ms` nếu toàn bộ 64 corelet chạy hết công suất. Con số `10.1 ms` ở `Batch = 1` chủ yếu bị chi phối bởi độ trễ kích hoạt runtime `torch_sendnn` qua VFIO, đồng bộ DMA qua PCIe Gen4 drawer ENZ0, và chi phí điều phối qua hàng chục tầng tích chập nhỏ nối tiếp nhau.
2. **Đói dữ liệu trên 32 lõi (Core Under-utilization) & Nghẽn đọc trọng số (Memory-bound):** Ở `Batch = 1`, khi đi sâu vào các tầng cuối của Backbone/Neck (kích thước không gian co lại còn `40×40` hoặc `20×20`), tensor kích hoạt quá nhỏ để chia đều các tile lắp đầy đồng thời 32 AI Core × 2 Corelet. Tệ hơn, toàn bộ trọng số (weights) của mô hình được nạp vào `2 MB` scratchpad chỉ để nhân với **1 ảnh duy nhất** rồi bỏ, làm cường độ số học (*Arithmetic Intensity = FLOPs / Bytes đọc*) rất thấp.

#### B. Hiệu quả đột biến khi tăng lên `Batch = 4, 8, 16`
Khi gộp `B` khung hình từ nhiều luồng camera thành một tensor duy nhất `(B, 3, H, W)` ở `FP16`:
* **Khấu hao chi phí truyền & gọi hàm (Overhead Amortization):** Chỉ tốn 1 lần gọi `sendnn` và 1 lần đồng bộ DMA PCIe cho cả `B` ảnh.
* **Tái sử dụng trọng số trong Scratchpad & Phủ kín 32 AI Core:** Trọng số đọc vào `2 MB` L3 scratchpad của từng core được tái sử dụng ngay tại chỗ cho `B` ảnh; trình biên dịch `torch_sendnn` có thể chia song song chiều Batch kết hợp chiều Kênh/Không gian lên toàn bộ 32 AI Core. (Thực tế trong `SG24-8592` mục 4.5, các cấu hình chuẩn của IBM cho Spyre luôn biên dịch với `BATCH_SIZES = 4, 16, 32`).
* **Quy luật mở rộng thời gian:** Thời gian chạy trên Spyre với `Batch = B` tuân theo dạng hàm tuyến tính có hằng số khởi tạo lớn: `T_spyre(B) ≈ T_overhead + B × T_compute_per_img`.
  * Ở `B = 1`: `T_spyre(1) = 10.1 ms` (`~99 ảnh/s`).
  * Khi nâng lên `B = 4` hoặc `B = 8`: Vì `T_compute_per_img` thực sự trên 32 core rất nhỏ (đặc biệt với YOLO hoặc RT-DETR/RF-DETR), tổng thời gian xử lý cả lô 8 ảnh thường chỉ rơi vào khoảng **`18–28 ms` cho cả 8 ảnh** (tức chỉ **`~2.3–3.5 ms/ảnh`**), đẩy thông lượng của 1 card từ `99 FPS` lên **`220–350+ FPS`**! *(Giá trị chính xác sẽ được chốt bằng phép đo quét `B ∈ {1, 2, 4, 8, 16}` cho từng model).*

#### C. Giải bài toán "Shape cố định" của Spyre bằng Bộ gom lô động (Time-bounded Dynamic Micro-Batcher)
Trình biên dịch `torch_sendnn` ở chế độ `COMPILATION_MODE=offline` biên dịch đồ thị cứng cho một kích thước cố định `(B_fixed, 3, H, W)`. Nếu đổi `B` ở runtime sẽ kích hoạt biên dịch lại mất `8–15 giây`. Để chạy mượt trên hệ thống camera trực tiếp (nơi các frame đến không đều nhau):

```mermaid
flowchart LR
    C1["Cam 1 (Frame)"] --> MB
    C2["Cam 2 (Frame)"] --> MB
    CN["Cam M (Frame)"] --> MB

    subgraph MB["Dynamic Micro-Batcher (C++ Memory Pool)"]
        direction TB
        ACC["Gom frame vào vùng nhớ liên tục\nShape cố định: [B_fixed, 3, H, W] FP16"]
        TMR["Điều kiện kích hoạt:\n1. Đủ B_fixed ảnh (ví dụ B=8), HOẶC\n2. Chạm ngưỡng chờ Δt_max = 10 ms\n(tự động pad slot rỗng còn thiếu)"]
        ACC --- TMR
    end

    MB ==>|"Đẩy 1 Tensor [B_fixed, 3, H, W] hoàn chỉnh"| SPYRE["Spyre Worker Daemon"]
```

* **Tính toán ngân sách thời gian (Timing Budget):**
  * Giả sử một worker phục vụ `16 camera` ở tốc độ mục tiêu `10 FPS/camera` → Tổng tốc độ frame đổ về là `160 frame/s` (trung bình cứ `6.25 ms` có 1 frame mới; gom đủ `Batch = 8` chỉ mất trung bình **`50 ms`** ở tải nhẹ, hoặc với `32 camera × 10 FPS = 320 frame/s` chỉ mất **`25 ms`** để đầy `Batch = 8`!).
  * Đặt ngưỡng `timeout = 12–15 ms`: Ngay cả khi nửa đêm ít chuyển động hoặc một số camera rớt mạng, lô chưa đầy vẫn được đóng gói (kèm đánh dấu số ảnh hợp lệ `valid_count <= B_fixed`, các slot dư giữ nguyên dữ liệu rỗng không giải mã ở bước hậu xử lý) và bắn xuống Spyre đúng hạn.
  * Độ trễ cộng thêm do chờ gom batch (`12–25 ms`) chỉ chiếm **`~1.5–2.5%`** tổng ngân sách SLA (`p95 ≤ 1.000 ms`), nhưng giúp mở khóa toàn bộ 32 lõi tính toán của Spyre!

#### D. Điều kiện tiên quyết khi kết hợp Batching + Pipelining
Khi `Batch = 8` giúp Spyre rút thời gian trung bình xuống còn `~3 ms/ảnh` (`24 ms` cho lô 8 ảnh), thì để giữ cho đường ống gối đầu (Trụ cột 1) cân bằng (`T_pre_batch ≤ T_spyre_batch`), khâu tiền xử lý và hậu xử lý của cả 8 ảnh trên CPU cũng **phải hoàn thành trong vòng `≤ 24 ms`** (tức `≤ 3 ms/ảnh`). Nếu giữ nguyên code tiền xử lý Python hiện tại (`5.5 ms/ảnh` × 8 = `44 ms` tiền xử lý + `44 ms` hậu xử lý = `88 ms`), CPU sẽ bóp nghẹt Spyre. Đây chính là lý do **Trụ cột 3** trở thành mảnh ghép bắt buộc.

---

### 3.3. Trụ cột 3: Tối ưu tập lệnh gốc Power ISA 3.1 (VSX) & Fused Zero-Copy Preprocessing

#### A. Làm rõ bản chất kiến trúc `ppc64le` vs. `x86_64` trên Linux
Trước hết cần làm rõ cơ chế nạp thư viện trên máy chủ Power11 để chẩn đoán đúng gốc rễ con số `5.5 ms` tiền xử lý ảnh `640×640`:
1. **Không có chuyện tiến trình native nạp nhầm file nhị phân (`.so`) biên dịch cho `x86_64`:** Container `registry.redhat.io/rhaiis/vllm-spyre-rhel9:3.3` chạy trực tiếp trên nhân RHEL 9 `ppc64le` và giao tiếp phần cứng VFIO PCIe với card Spyre. Trình nạp động của Linux (`ld.so`) chỉ chấp nhận định dạng ELF `EM_PPC64` (64-bit PowerPC Little Endian); bất kỳ thư viện x86 nào nếu lọt vào đều sẽ bị từ chối ngay với lỗi `wrong ELF machine` chứ không thể chạy chậm.
2. **TUY NHIÊN, nhận định *"thư viện đang chạy chưa sử dụng mã máy tối ưu riêng cho tập lệnh của chip Power"* là HOÀN TOÀN CHÍNH XÁC ở tầng mã nguồn C/C++ và cờ biên dịch (Compiler Flags)!**
   * Trên hệ sinh thái phần mềm nguồn mở (OpenCV, NumPy, Pillow, PyTorch CPU ops, ONNX Runtime CPU ops), các tác giả thường viết tối ưu hóa SIMD cấp thấp rất kỹ bằng intrinsics **`AVX2` / `AVX-512` cho x86** hoặc **`NEON` cho ARM**.
   * Khi chính mã nguồn đó được biên dịch sang `ppc64le`, có **hai cạm bẫy phổ biến** khiến hiệu năng CPU Power11 tụt giảm 2–8 lần:
     * **Cạm bẫy 1 — Rơi về nhánh C++ vô hướng (Generic Scalar Fallback):** Mã nguồn thư viện có khối `#ifdef __AVX2__ ... #else /* vòng lặp for đơn thuần chạy từng phần tử */ #endif` mà thiếu nhánh `#ifdef __VSX__` (Vector Scalar Extension của Power).
     * **Cạm bẫy 2 — Biên dịch với cờ kiến trúc đời cũ (`-mcpu=power8` hoặc `power9`) để tương thích rộng:** Ngay trong tài liệu chính thức của IBM (`SG24-8592` §5.5.2) đã cảnh báo một số gói Python wheel trên `ppc64le` đóng gói thư viện toán học biên dịch cho kiến trúc cũ làm mất hoàn toàn tập lệnh ISA 3.1 của Power10/Power11.
   * **Bằng chứng thực nghiệm sống động ngay trong dự án `power11-rfdetr-baseline`:**
     * Trên x86, toán tử `LayerNormalization` mặc định của ONNX Runtime chạy rất nhanh nhờ đã vector hóa AVX. Nhưng khi chạy gói ONNX Runtime trên Power11, chính toán tử này ngốn tới **16.39% tổng chu kỳ CPU** (`~53 ms/frame`).
     * Khi nhóm dự án tự viết lại `core/src/layernorm.cpp` ép trình biên dịch sinh lệnh **Power VSX 128-bit (`lxv`, `stxv`, `xvaddsp`, `xvsubsp`, `xvmulsp`)**, thời gian chạy LayerNorm giảm gần **8 lần** (từ `16.39%` xuống còn **`2.07%` chu kỳ CPU**)!.

#### B. Giải phẫu vì sao Tiền xử lý Letterbox `640×640` trong báo cáo mất tới `5.5 ms`?
Trong báo cáo đối chứng (`docs/EVIDENCE.md`), cùng bước tiền xử lý ảnh cho `yolov5s-face`: trên máy x86 mất `2.4 ms`, trên CPU Power11 mất **`5.5 ms`**. Con số `5.5 ms` này **chậm hơn nhiều so với năng lực thực của Power11** vì 4 nguyên nhân cộng hưởng:
1. **Kích thước ảnh nguồn lớn hơn nhiều so với `640×640`:** `640×640` là kích thước đầu ra sau thu nhỏ; ảnh gốc từ tập WIDER FACE hoặc khung hình camera 1080p / 4MP (`2560×1440×3 ≈ 11 MB`) lớn gấp 5–9 lần ảnh đích.
2. **Chuỗi thao tác rời rạc trên Python gây 4–5 lượt đọc/ghi qua lại RAM (Multi-pass Memory Thrashing):**
   Đoạn mã tiền xử lý chuẩn của họ YOLO trên Python thực hiện tuần tự các bước tách rời, mỗi bước lại cấp phát một mảng mới trên Heap và quét lại toàn bộ RAM:
   * *Bước 1:* `cv2.resize()` từ ảnh gốc về kích thước co tỷ lệ (ví dụ `640×360`, `uint8` BGR).
   * *Bước 2:* `cv2.copyMakeBorder()` chèn viền xám `114` thành `640×640×3` (`uint8` BGR).
   * *Bước 3:* `img[:, :, ::-1].transpose(2, 0, 1)` rồi `np.ascontiguousarray()` — đảo kênh `BGR → RGB` và xoay trục `HWC → CHW` bằng cách copy toàn bộ `1.228.800 byte` sang mảng NumPy mới trên Python.
   * *Bước 4:* `torch.from_numpy(img).float()` rồi `/ 255.0` — ép từ `uint8` sang `FP32` (phình kích thước lên `4.91 MB`) rồi quét chia toàn mảng cho `255.0`.
   * *Bước 5:* `.half()` — lại quét toàn bộ `4.91 MB` `FP32` để hạ xuống `2.45 MB` `FP16` trước khi gửi cho Spyre!
3. **Chi phí cấp phát bộ nhớ động lặp lại ở mỗi ảnh** thay vì ghi đè lên vùng đệm cố định (Pre-allocated Arena).
4. **Chưa gộp phép tính (Unfused) và chưa biên dịch C++ với cờ tối ưu Power10/11 (`-O3 -mcpu=power10 -mvsx`)**: Ngay cả class `LetterboxPreprocessor` hiện có trong `core/src/yolo.cpp` của repo hiện mới chỉ viết vòng lặp vô hướng xuất `FP32` và chỉ mới bật cờ `-mcpu=power10` cho duy nhất file `gemm_mma.cpp`.

#### C. Thiết kế Fused Zero-Copy VSX Preprocessor (Mục tiêu: Kéo từ `5.5 ms` xuống `~0.7 – 1.2 ms/ảnh`)
Thay vì 5 bước rời rạc trên Python, toàn bộ khâu tiền xử lý cho Spyre được viết thành **một kernel C++17 hợp nhất (Single-pass Fused Kernel)** biên dịch riêng cho Power11:

* **Gộp 5 bước thành 1 lượt ghi bộ nhớ duy nhất (Single-pass Write thẳng vào khe Batch FP16):**
  1. Khởi tạo trước vùng nhớ đệm vòng (Ring Buffer) chứa các lô `FP16` kích thước `[B, 3, H, W]`, căn chỉnh biên `64-byte` (`alignas(64)`), gắn cố định vào NUMA node và điền sẵn giá trị nền chuẩn hóa (`114.0f / 255.0f` ở định dạng IEEE-754 `FP16`) ở vùng viền letterbox.
  2. Tính sẵn bảng tra tọa độ nội suy song tuyến tính theo hàng và cột (`ys_[H]`, `xs_[W]`) một lần duy nhất cho mỗi độ phân giải camera (như cách `core/src/preprocess.cpp` đã làm).
  3. Trong **duy nhất 1 vòng lặp quét theo hàng đích `y`** (có thể chia song song OpenMP/thread pool nếu chạy Batch lớn):
     * Đọc pixel `BGR uint8` từ 2 dòng ảnh nguồn `row0`, `row1`.
     * Dùng thanh ghi vector **128-bit VSX (`__vector float`)** tính nội suy song tuyến tính 4 điểm ảnh cùng lúc, nhân hằng số nghịch đảo `inv_255 = 1.0f / 255.0f` (và trừ `mean` nhân `inv_std` bằng lệnh FMA `xvmaddasp` nếu là RF-DETR/RT-DETR).
     * Tách kênh `R, G, B` bằng lệnh hoán vị thanh ghi vector (`vec_perm`), chuyển trực tiếp từ vector 4 số `FP32` sang định dạng `FP16` bằng phần cứng VSX ISA 3.1 (`xvcvspdp` / `xscvdphp` hoặc intrinsic chuyển đổi half-precision của Power9/10/11) và ghi thẳng (`stxv`) vào 3 mặt phẳng `R`, `G`, `B` của slot thứ `b` trong tensor Batch!
* **Cờ biên dịch bắt buộc trên Power11:**
  * Với GCC 11.5 trên RHEL 9.8: sử dụng `-O3 -mcpu=power10 -mtune=power10` (do Power10 và Power11 dùng chung tập lệnh Power ISA 3.1; khi nâng lên GCC 13/14 thuộc Red Hat GCC Toolset thì bật thẳng `-mcpu=power11`).
  * Bắt buộc kiểm chứng thư viện sinh ra bằng `objdump -d` để xác nhận sự hiện diện của các lệnh vector VSX (`lxv`, `stxv`, `xvmaddasp`, `xxperm`) thay vì lệnh vô hướng (`lfs`, `fmadds`).

---

## 4. Kiến trúc tổng thể hệ thống Vision AI lai (Hybrid Power11 + 8× Spyre)

Kết hợp toàn bộ nền tảng C++ của dự án `power11-rfdetr-baseline` với năng lực của cụm **8 card IBM Spyre** và **3 trụ cột tối ưu** ở Phần 3, kiến trúc đích cho hệ thống Vision AI trên máy chủ IBM Power11 được thiết kế như sau:

### 4.1. Sơ đồ kiến trúc luồng dữ liệu 4 tầng

```mermaid
flowchart TB
    subgraph CAM["Nguồn Camera Giao thông (N Luồng RTSP 4MP H.264/H.265, 25 FPS)"]
        RTSP1["Nhóm Camera 1..K"]
        RTSP2["Nhóm Camera K+1..M"]
    end

    subgraph T1["TẦNG 1: Ingest & Smart Video Decode (C++17 trên CPU Power11 - Ghim NUMA)"]
        DEC1["Capture & FFmpeg Decode Pool\n- Chỉ grab/retrieve đúng FPS mục tiêu (5-15 FPS)\n- Hỗ trợ Dual-Stream: Sub-stream để Detect, Main-stream để Crop OCR"]
    end

    subgraph T2["TẦNG 2: Fused VSX Preprocessor & Shared Memory Arena (C++17, -mcpu=power10)"]
        PRE["Single-Pass Fused Kernel (Zero-Copy)\nResize/Letterbox + BGR->RGB + NCHW + Normalize + Cast FP16 (~1 ms/ảnh)"]
        BATCH["Time-bounded Dynamic Micro-Batcher\nĐóng gói Tensor tĩnh [B, 3, H, W] FP16 (B = 4..16, timeout 10-15 ms)"]
        PRE --> BATCH
    end

    subgraph T3["TẦNG 3: Cụm 8× IBM Spyre Worker Daemons (Gối đầu Bất đồng bộ qua /dev/shm Ring Buffer)"]
        direction LR
        SP1["Spyre Card #1..#4\nPhát hiện Phương tiện & Biển số\n(RT-DETR / YOLO Backbone+Head FP16)"]
        SP2["Spyre Card #5..#7\nAttention OCR & Nhận dạng Hãng/Mẫu xe\n(Batch Crop FP16)"]
        SP3["Spyre Card #8\nDự phòng nóng / Phân tải đỉnh\n(Hot-Standby / Overflow)"]
    end

    subgraph T4["TẦNG 4: Postprocess, Tracking, Micro-Models & Nghiệp vụ (C++17 CPU VSX + MMA)"]
        POST["Hậu xử lý Vector hóa (Song song gối đầu với Tầng 2 & 3)\n- Lọc ngưỡng conf + Giải mã Box / Top-K / NMS C++\n- ByteTrack / Kalman Filter đa đối tượng"]
        MMA_CLS["Micro-Classifiers chạy trực tiếp trên CPU Power11 MMA\n- Phân loại màu xe / màu biển số (ảnh crop nhỏ 64×64, INT8/FP32 MLAS MMA)"]
        EVT["Engine Sự kiện Giao thông & Lưu trữ Cảnh báo"]
        POST --> MMA_CLS --> EVT
    end

    CAM ==> T1 ==> T2
    BATCH ==>|"POSIX Shared Memory\nQueue In (Batch K)"| T3
    T3 ==>|"POSIX Shared Memory\nQueue Out (Batch K-1)"| T4
    POST -.->|"Tọa độ ROI Biển số / Xe\n(chỉ crop khi Track mới/rõ nhất)"| PRE
```

---

### 4.2. Phân bổ phần cứng lai (Hybrid Compute Mapping) cho Pipeline 9 bước

Một sai lầm phổ biến là cố gắng nhồi *tất cả* các bước (kể cả những model siêu nhỏ hoặc thuật toán tuần tự) xuống card PCIe rời, gây tắc nghẽn bus PCIe Gen4 và phải biên dịch quá nhiều đồ thị trên Spyre. Trên máy chủ IBM Power11, ta có lợi thế độc nhất là **CPU cũng có 4 bộ nhân ma trận MMA mỗi core**. Do đó, bảng phân công tài nguyên tối ưu nhất là:

| Bước | Thành phần Pipeline | Đặc điểm tính toán | Phần cứng thực thi tối ưu | Cấu hình Batch & Độ chính xác |
|---|---|---|---|---|
| **1** | **Decode Video RTSP** | Giải nén bitstream H.264/H.265, nặng xử lý bit tuần tự + SIMD | **CPU Power11** (ghim cụm `capture_cpus` riêng theo NUMA) | Luồng liên tục, `grab()` bỏ qua chuyển màu các frame không cần suy luận |
| **2** | **Phát hiện phương tiện** (`RT-DETR` / `RF-DETR` / `YOLO11`) | Rất nặng FLOPs (`15–86 GFLOP/frame`), chạy trên **mọi** frame được chọn | **Card IBM Spyre** (Nhóm Card #1–#4) + Phần giải mã cuối trên **CPU C++** | `FP16` trên Spyre, Static `Batch = 4` hoặc `8`, input `576×576` / `640×640` |
| **3** | **Tracking phương tiện** (`ByteTrack` / `SORT`) | Ma trận khoảng cách IoU, Kalman Filter, thuật toán Hungarian (nhẹ, nhiều rẽ nhánh) | **CPU Power11** (C++17) | Chạy tức thời (`< 0.3 ms/frame`), đồng thời **lọc bỏ suy luận dư thừa** cho các bước 4–8! |
| **4** | **Phát hiện biển số** (`RT-DETR` / `YOLO-plate`) | Nặng vừa, chạy trên ảnh crop chiếc xe (chỉ kích hoạt 1–3 lần cho mỗi `track_id` xe khi xe vào vùng rõ nhất!) | **Card IBM Spyre** (Card chuyên trách #5–#6) | `FP16` trên Spyre, gom nhiều crop xe thành `Batch = 8` hoặc `16` |
| **5** | **Nhận dạng biển số** (`Attention OCR`) | Mạng trích xuất đặc trưng CNN/ViT + Attention Decoder đọc chuỗi ký tự | **Hybrid:** Feature Extractor + Encoder trên **Card Spyre (#7)**; phần giải mã chuỗi ký tự ngắn (7–10 ký tự) trên **CPU** nếu có vòng lặp tự hồi quy động | `FP16`, gom nhiều ảnh biển số thành `Batch = 16` hoặc `32` |
| **6 & 7** | **Phân loại màu xe & màu biển số** | Mạng CNN siêu nhẹ (MobileNet/ResNet nhỏ, ảnh crop chỉ `64×64` hoặc `128×128`, vài chục MFLOPs) | **CPU Power11 MMA** (`ONNX Runtime MLAS` `FP32` hoặc `INT8`) | **Không đẩy xuống Spyre!** Chi phí đi qua PCIe tốn hơn thời gian CPU Power11 MMA tính trực tiếp ngay trong L2/L3 cache (`< 1 ms`) |
| **8** | **Nhận dạng hãng & mẫu xe** | Mạng phân loại trung bình (`224×224`), chỉ chạy **1 lần duy nhất** cho mỗi `track_id` phương tiện | **Card IBM Spyre** (chung nhóm card OCR/Crop) hoặc **CPU Power11 MMA** tùy tải thực tế | `FP16` (Spyre `Batch = 8..16`) hoặc `FP32/INT8` (CPU MMA) |
| **9** | **Logic nghiệp vụ & Cảnh báo** | Kiểm tra làn đường, đèn tín hiệu, ghép sự kiện, ghi DB/Kafka | **CPU Power11** | Bất đồng bộ (Async I/O) |

> **Điểm mấu chốt về kiến trúc (Track-Triggered Cascaded Inference):** Bước 3 (**Tracking trên CPU**) đóng vai trò "van tiết lưu" cực kỳ quan trọng: Một chiếc xe đi qua khung hình trong 4 giây (40 frame ở 10 FPS) chỉ cần chạy Bước 2 (Phát hiện xe) 40 lần, nhưng **chỉ cần chạy Bước 4, 5, 6, 7, 8 từ 1 đến 3 lần** trên frame có diện tích bounding box lớn và sắc nét nhất! Kỹ thuật này cắt giảm **85–90% khối lượng tính toán** của toàn bộ nửa sau pipeline.

---

### 4.3. Mẫu thiết kế Tách đồ thị (Graph Partitioning Pattern) trên `torch_sendnn`

Từ kinh nghiệm thực tế khi port `yolov5s-face` lên Spyre (lỗi `what(): map::at / compile_graph failed` ở lớp `Detect`, và lỗi `Detect trên CPU mất ~99 ms` nếu rút cả Conv `1×1` về CPU), ta chuẩn hóa quy tắc **Tách đồ thị 3 bước** cho tất cả mô hình thị giác mới (`RT-DETR`, `RF-DETR`, `YOLO11`, `Attention OCR`) khi đưa lên Spyre:

1. **Nguyên tắc ranh giới cắt (Cut-point Principle):**
   * **Giữ trên Spyre (`FP16`, Static Graph):** Toàn bộ các khối tính toán đại số tuyến tính thuần nhất có kích thước tensor bất biến: `Conv2d`, `BatchNorm` (đã fuse), `SiLU`/`GELU`/`ReLU`, `Linear`/`MatMul`, `LayerNorm`, `Softmax`, kể cả các lớp chiếu `Conv 1×1` hoặc `Linear` cuối cùng tạo ra logits và tọa độ hộp thô. Phần này chiếm **>95–99% tổng FLOPs**.
   * **Đẩy về C++ trên CPU Power11 (`FP32`, Vector hóa VSX):** Mọi phép toán có kích thước đầu ra phụ thuộc dữ liệu (data-dependent shapes), lập chỉ mục gián tiếp hoặc sắp xếp: lọc ngưỡng `where(score > conf_thresh)`, `NonMaxSuppression (NMS)`, `TopK` động, khôi phục tọa độ anchor/grid (`meshgrid` + lũy thừa/nhân scale), `Beam Search` / `CTC Greedy Decode` của OCR.
2. **Tối giản lượng dữ liệu truyền ngược từ Spyre qua PCIe về CPU:**
   * Với họ **YOLO (`yolov5`, `yolo11`)**: Trả về tensor đã qua Conv `1×1` cuối (ví dụ `[B, 4+C, 8400]` ở `FP16`, chỉ khoảng `134 KB/ảnh` với 4 lớp). Trên CPU C++, quét lọc ngay các cột có `max_class_score > conf_threshold` (thường loại bỏ được **>98% số ô** ngay lập tức như báo cáo Spyre đã chứng minh: giảm thời gian giải mã từ `35.4 ms` xuống `1.6 ms`!), sau đó mới giải mã hộp và chạy NMS.
   * Với họ **DETR (`RT-DETR`, `RF-DETR`)**: Đồ thị Transformer Encoder + Decoder vốn cho ra chỉ 300 query cố định (`dets [B, 300, 4]` và `labels [B, 300, C]`, dung lượng siêu nhỏ `< 10 KB/ảnh`). Nếu trình biên dịch `torch_sendnn` vướng ở toán tử `DeformableAttention` / `GridSample` hoặc `TopK` chọn query giữa Encoder và Decoder:
     * *Ưu tiên 1:* Kiểm tra viết lại phép lấy mẫu bằng tổ hợp toán tử tĩnh chuẩn mà `sendnn` hỗ trợ.
     * *Ưu tiên 2:* Nếu `GridSample` không biên dịch được, ưu tiên chọn kiến trúc dùng chuẩn `Conv + Multi-Head Self/Cross Attention` thuần (như các biến thể ViT/RT-DETR không dùng custom deformable op hoặc dòng `YOLO11m/l`) cho tầng phát hiện tốc độ cao trên Spyre, giữ `decoder.cpp` (sigmoid + global top-k, không NMS) trên C++ CPU.

---

### 4.4. Chiến lược giải quyết nút thắt Giải mã Video (RTSP H.264/H.265)

Số liệu thực nghiệm trong `docs/BAO_CAO_KY_THUAT_POWER11.md` (mục 6.8) chỉ ra một sự thật rất quan trọng: **Card Spyre giải quyết triệt để nút thắt AI Compute, nhưng KHÔNG giải mã được video.** Nếu 1 camera 25 FPS tốn `0.185 core` CPU để giải mã phần mềm, thì khi 8 card Spyre có khả năng xử lý hàng trăm FPS AI, chính CPU giải mã video sẽ chạm trần trước tiên.

Để tối đa hóa số camera trên 1 server IBM Power11, kiến trúc Tầng 1 áp dụng **3 kỹ thuật giảm tải giải mã**:

1. **Tách `grab()` và `retrieve()` tại tầng Demux/Decode (Đã có nền tảng trong `core/src/camera_pipeline.cpp` dòng 353–356):**
   * Camera phát 25 FPS nhưng nếu SLA giai đoạn đầu chỉ cần xử lý AI ở `5–10 FPS/camera`, luồng đọc chỉ gọi `grab()` và **bỏ qua hoàn toàn bước chuyển đổi không gian màu `YUV420p → BGR24` (`retrieve()`)** đối với các frame không được chọn.
   * Xa hơn, sử dụng trực tiếp API C của `libavcodec` (`FFmpeg`): đặt cờ `AVCodecContext::skip_frame = AVDISCARD_NONREF` để bộ giải mã H.264/H.265 **bỏ qua không giải mã các frame B (B-frames)** khi chỉ cần lấy mẫu 5–10 FPS, giảm ngay **35–50% chu kỳ CPU giải mã** mà không làm hỏng luồng tham chiếu P/I-frame!
2. **Kiến trúc Luồng kép (Dual-Stream RTSP Ingestion) cho Camera 4MP:**
   * Mọi camera giao thông chuyên dụng 4MP đều phát đồng thời **Main-stream** (`2560×1440`, H.265, 4–8 Mbps) và **Sub-stream** (`640×360` hoặc `1280×720`, H.264, 0.5–1 Mbps).
   * Nếu đưa ảnh 4MP vào bước Phát hiện phương tiện rồi đằng nào cũng thu nhỏ xuống `640×640`, ta đã lãng phí **gấp 9 lần chi phí CPU giải mã H.265** và băng thông RAM!
   * **Thiết kế tối ưu:**
     * Giải mã liên tục **Sub-stream (`720p` / `640p`)** ở 10–15 FPS để chạy **Phát hiện phương tiện + Tracking** (giảm ~4–6 lần CPU decode mỗi camera!).
     * Với **Main-stream (`4MP`)**: Chỉ giữ bộ đệm gói tin GOP dạng nén (compressed packet ring buffer trong RAM, không tốn CPU decode!) và **chỉ kích hoạt giải mã đúng GOP/khung hình 4MP tại thời điểm chiếc xe đạt vị trí rõ nhất** để cắt ảnh độ phân giải gốc phục vụ **Phát hiện biển số & Attention OCR**!
3. **Biên dịch riêng `FFmpeg` với tối ưu hóa Power VSX (`--cpu=power10 --enable-altivec --enable-vsx`):**
   * Đảm bảo `libavcodec` và `libswscale` trong `/home/models/stack/` dùng trọn vẹn tập lệnh SIMD VSX 128-bit cho biến đổi IDCT, bù chuyển động H.264/HEVC và chuyển màu YUV→RGB.

---

### 4.5. Quy hoạch NUMA, PowerVM LPAR và Chịu lỗi (Fault Isolation)

#### A. Quy hoạch Topo NUMA & LPAR trên Power11 (theo IBM `SG24-8592` §5.2)
* **Làm việc với Quản trị PowerVM:**
  * Yêu cầu xem xét chuyển từ LPAR *Shared Pool* (hiện 30 vCPU tranh chấp trên 15 core vật lý cùng các LPAR khác có tải nền load 4–8) sang **Dedicated Cores** hoặc tăng `Entitlement` tương xứng với số luồng camera mục tiêu, đồng thời sử dụng tính năng **Power11 Resource Groups** để gom core CPU và RAM của LPAR nằm gọn trên ít NUMA node nhất, ưu tiên các NUMA node nối trực tiếp với PCIe controller của khay mở rộng ENZ0 chứa 8 card Spyre.
  * Tỷ lệ `Virtual Processors (vCPU)` không được đặt cao gấp đôi số core vật lý thực cấp (tránh hypervisor context-switch overhead).
* **Gán Affinity theo từng cụm Worker:**
  * Mỗi tiến trình **Spyre Daemon** (quản lý 1 card PCIe, ví dụ `0483:70:00.0`) và nhóm luồng **C++ Preprocess/Postprocess** nuôi card đó phải được ghim (`sched_setaffinity` + `set_mempolicy(MPOL_BIND)`) vào **cùng một NUMA node** gần khe PCIe của card đó nhất (kiểm tra qua `/sys/bus/pci/devices/<bdf>/numa_node`).
  * Tuyệt đối không bật `allow_spinning=1` tràn lan vượt quá tổng số core vật lý thực của LPAR.

#### B. Cô lập lỗi (Fault Isolation) và Vận hành Liên tục 24/7
Khắc phục triệt để hạn chế hiện tại của bản thử nghiệm (nơi 1 kết nối RTSP lỗi làm dừng cả chiến dịch, hoặc khởi động lại tiến trình làm mất 15s biên dịch Spyre):
1. **Tách rời vòng đời Camera Ingest và Spyre Daemon:**
   * **8 Tiến trình Spyre Daemon** khởi động một lần duy nhất khi bật dịch vụ, biên dịch sẵn đồ thị (`8–15s`), thực hiện warmup, khóa VFIO và đứng trực ở trạng thái sẵn sàng đọc từ Shared Memory Ring Buffer.
   * **Các Tiến trình Camera Ingest & Preprocess C++** hoạt động độc lập hoàn toàn. Nếu 1 camera đứt cáp mạng hoặc mất kết nối RTSP, chỉ luồng `Camera` đó chuyển sang trạng thái exponential-backoff reconnect; các camera khác và toàn bộ 8 Spyre Daemon **không hề bị gián đoạn hay phải biên dịch lại**.
2. **Watchdog & Cơ chế dự phòng Card (`N+1` Redundancy):**
   * Nếu 1 tiến trình Spyre Daemon gặp lỗi phần cứng/VFIO hang, Supervisor thu hồi tiến trình đó, giải phóng VFIO group, khởi tạo lại riêng card đó ở nền trong khi bộ điều phối (Dispatcher) tự động định tuyến các lô `Batch` sang 7 card Spyre còn lại.

---

## 5. Mô hình định lượng hiệu năng & Lộ trình triển khai 4 giai đoạn

### 5.1. Bảng ước lượng tiến trình mở khóa hiệu năng (Tham chiếu mô hình phát hiện 640×640)

Bảng dưới đây minh họa tác động định lượng của từng trụ cột kỹ thuật từ mốc đo thực tế hiện tại (`47.2 FPS` trên 1 card Spyre) tới kiến trúc mục tiêu:

| Cấp độ kiến trúc | Tiền xử lý CPU (ms/ảnh) | Suy luận Spyre (ms/ảnh quy đổi) | Hậu xử lý CPU (ms/ảnh) | Chu kỳ đường găng (ms/ảnh) | Thông lượng 1 Card Spyre | Thông lượng Cụm 8 Card Spyre |
|---|---|---|---|---|---|---|
| **Mốc 0: Hiện trạng báo cáo** *(Tuần tự Python, Batch = 1)* | `5.5 ms` | `10.1 ms` | `5.5 ms` *(1.6 + 3.9)* | `21.2 ms` *(cộng dồn)* | **47.2 FPS** | ~377 FPS *(lý thuyết)* |
| **Mốc 1: Áp dụng Trụ cột 1** *(Pipeline gối đầu 3 luồng, Batch = 1)* | `5.5 ms` *(chạy song song)* | `10.1 ms` *(đường găng)* | `5.5 ms` *(chạy song song)* | `~10.6 ms` *(`max` + queue)* | **~90 – 95 FPS** *(×2.0)* | ~720 – 760 FPS |
| **Mốc 2: + Trụ cột 3** *(C++17 Fused VSX `-mcpu=power10` FP16 + C++ NMS)* | **`~1.0 ms`** | `10.1 ms` *(đường găng)* | **`~1.2 ms`** | `~10.3 ms` *(tiết kiệm 80% tải CPU)* | **~95 – 97 FPS** *(giải phóng CPU cho Decode)* | ~760 – 780 FPS |
| **Mốc 3: + Trụ cột 2** *(Dynamic Micro-Batching `B = 8` + Gối đầu + Đa luồng C++ VSX)* | `~1.0 ms` *(~2–3 ms/lô 8 ảnh với 4 luồng)* | **`~2.5 – 4.0 ms`** *(~20–32 ms/lô 8 ảnh trên 32 lõi)* | `~1.2 ms` *(song song)* | **`~2.8 – 4.2 ms`** | **~240 – 350 FPS** *(×5 – ×7)* | **~1.900 – 2.800 FPS** *(hoặc chia tải cho toàn bộ chuỗi Detect + Plate + OCR)* |

*(Lưu ý kỹ thuật: Mốc 0 là số đã đo thực tế trên server; Mốc 1–3 là mô hình kiến trúc dựa trên thông số đo từng chặng, cần được nghiệm thu bằng quy trình benchmark xen kẽ A/B trên đúng phần cứng theo chuẩn của repo).*

---

### 5.2. Lộ trình triển khai thực nghiệm 4 giai đoạn

#### Giai đoạn 1: Mở khóa Thông lượng 1 Card Spyre (Kiểm chứng Batching & Gối đầu — 1 đến 2 tuần)
1. **Quét Batch Size trên Spyre (`B = 1, 2, 4, 8, 16, 32`):**
   * Viết script benchmark cô lập phần đồ thị trên Spyre (`torch_sendnn`, `COMPILATION_MODE=offline`, `FP16`) trên card rảnh (`0484:70:00.0`).
   * Ghi nhận thời gian biên dịch, bộ nhớ scratchpad/LPDDR5 tiêu thụ, latency mỗi lô `T_batch(B)` và thông lượng `B / T_batch(B)` để tìm **điểm ngọt bão hòa 32 lõi Spyre**.
2. **Dựng Prototype Pipeline Gối đầu 3 luồng + Dynamic Micro-Batcher:**
   * Tách 3 trạm (Preprocess → Spyre Worker → Postprocess) chạy đồng thời, đo so sánh trực tiếp `Throughput (FPS)` và `Latency p50/p95/p99` với bản chạy tuần tự `47.2 FPS`.
   * Kiểm chứng tính bất biến của kết quả phát hiện (`compare_detections.py`: IoU ≥ 0.995 so với bản tuần tự).

#### Giai đoạn 2: Tối ưu hóa Tập lệnh Gốc Power11 VSX & Cầu nối C++ Zero-Copy (1 đến 2 tuần)
1. **Kiểm toán cờ biên dịch & tập lệnh trên môi trường server:**
   * Dùng `objdump` và `perf` kiểm tra các thư viện OpenCV, FFmpeg, NumPy, PyTorch trong container `vllm-spyre` và trên host để xác định chính xác thành phần nào đang chạy scalar fallback hoặc Power8/9.
2. **Phát triển `FusedVsxPreprocessor` trong `core/`:**
   * Nâng cấp `core/src/preprocess.cpp` và `core/src/yolo.cpp` thành bộ tiền xử lý hợp nhất xuất trực tiếp `FP16`, biên dịch với `-O3 -mcpu=power10`, tái sử dụng vùng đệm căn chỉnh 64-byte.
   * Xây dựng cầu nối **POSIX Shared Memory Ring Buffer** giữa tiến trình C++ (`rfdetr_camera`) trên host/container và tiến trình Python `torch_sendnn` Spyre Daemon để loại bỏ hoàn toàn Python GIL và chi phí serialize dữ liệu.
   * Nghiệm thu: Thời gian tiền xử lý `640×640` giảm từ `5.5 ms` xuống `≤ 1.5 ms`; độ lệch số học `FP16` nằm trong ngưỡng chuẩn.

#### Giai đoạn 3: Port & Tách đồ thị bộ Model Giao thông lên Cụm 8 Card Spyre (2 đến 3 tuần)
1. **Đưa lần lượt các model trong Pipeline 9 bước lên Spyre:**
   * Bắt đầu với mô hình **Phát hiện phương tiện** (`YOLO11m` hoặc `RT-DETR` / `RF-DETR`) và **Phát hiện biển số**, tiếp theo là **Attention OCR**.
   * Với mỗi model: xác định ranh giới cắt đồ thị tối ưu (nếu gặp toán tử `torch_sendnn` chưa hỗ trợ), đo thời gian biên dịch, kiểm chứng độ chính xác `FP16` trên tập dữ liệu giao thông gán nhãn thực tế (Gate mAP/Recall theo `docs/ACCURACY.md`).
2. **Phân bổ Multi-Card & Multi-Model:**
   * Dựng cấu hình điều phối cả **8 card Spyre** (`spyre_env.sh` cho từng địa chỉ PCIe, gắn NUMA tương ứng), kết hợp chạy các model phân loại màu siêu nhỏ trực tiếp trên **CPU Power11 MMA** (`ONNX Runtime + VsxLayerNorm`).

#### Giai đoạn 4: Tối ưu Giải mã Đa luồng RTSP, Tinh chỉnh LPAR & Soak Test 24/7 (2 tuần)
1. **Tối ưu Tầng Giải mã Video:**
   * Triển khai cơ chế bỏ giải mã B-frame (`AVDISCARD_NONREF`) và thử nghiệm kiến trúc **Dual-Stream** (Sub-stream cho Detect/Track + Main-stream 4MP on-demand cho Biển số/OCR).
   * Ghim tách biệt `capture_cpus` với các core tiền/hậu xử lý và phối hợp với quản trị viên PowerVM cấu hình lại LPAR (Dedicated cores / Power11 Resource Group).
2. **Kiểm thử tải tăng dần (Scale-up Benchmark) & Soak Test:**
   * Tăng dần số luồng camera giả lập RTSP đồng thời (`10 → 20 → 40 → 60+ camera`) chạy full pipeline 9 bước để xác định **số camera tối đa đạt chuẩn SLA (`p95 ≤ 1s`, rớt frame `≤ 5%`) trên 1 máy chủ IBM Power11 + 8 card Spyre**.
   * Chạy thử tải liên tục (Soak Test) tối thiểu 24 giờ, giám sát rò rỉ bộ nhớ, nhiệt độ/công suất card Spyre, mức tiêu thụ core vật lý (`PURR/SPURR` qua `telemetry.py`) và khả năng tự phục hồi khi ngắt/nối lại luồng RTSP.

---

### 5.3. Kỷ luật đo đạc và Nghiệm thu kỹ thuật (Engineering Gates)
Kế thừa phương pháp luận nghiêm ngặt đã thiết lập trong `power11-rfdetr-baseline`, mọi bước tối ưu trong lộ trình trên đều phải đi qua **4 cổng kiểm chứng độc lập**:
1. **Cổng Tập lệnh & Phần cứng (Hardware Execution Gate):** Không suy diễn từ tên chip hay cờ compiler; mọi tuyên bố dùng VSX/MMA trên CPU hoặc offload trên Spyre đều phải có bằng chứng `perf` / disassembly (`objdump`) / operator placement log.
2. **Cổng Độ chính xác (Accuracy & Parity Gate):** Mọi thay đổi sang `FP16` (Spyre), `INT8` (CPU MMA) hay viết lại Fused Preprocessor / Custom Op đều phải đo đối chiếu IoU, Recall/Precision theo dải điểm tin cậy (`compare_detections.py --agreement`) và mAP trên tập test giao thông có gán nhãn.
3. **Cổng Đo lường Thống kê (Interleaved A/B Gate):** Tách biệt hoàn toàn thời gian biên dịch/warmup (`8–15s`) khỏi thông lượng steady-state; báo cáo đồng thời cả **Throughput (`FPS` toàn hệ thống)** lẫn **End-to-End Latency (`p50 / p95 / p99` tính từ lúc nhận frame đến khi xong hậu xử lý)** qua tối thiểu 3 lượt đo xen kẽ.
4. **Cổng Ổn định Vận hành (24/7 Soak & Fault Gate):** Không rò rỉ RAM/VRAM LPDDR5, lỗi 1 luồng camera không ảnh hưởng luồng khác, và toàn bộ hash của model/binary/config được khóa truy vết trong `run.json`.
