# Báo cáo Thống kê Layer & Kết quả Compile Probe trên IBM Spyre

- **Chế độ chạy:** `fx-audit` (Chỉ thống kê đồ thị & biên dịch, **không chạy suy luận/benchmark**)
- **PyTorch:** `2.4.1+cpu` | **Kiến trúc máy:** `x86_64`
- **COMPILATION_MODE:** `unset` | **Card PCIe:** `unset`

## 1. Bảng tổng hợp các Model trong Kit

| Model (`slug`) | Nhóm bài toán | Input Shape (FP16) | Số Layer phát sinh | FX / Dynamo Ops | Graph Breaks | GFLOPs (B=1) | Trọng số FP16 | Vừa 64MB L3 Spyre? | Trạng thái Compile |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `aroface_webface12m` | Face Recognition (Aroface) | `[1, 3, 112, 112]` | 255 | 306 / 306 | 0 | 24.18 | 124.23 MB | Không (đọc LPDDR5) | Chưa gọi sendnn (fx-audit) |
| `faces_yolov5_spyre_cut` | Face Detection (YOLOv5-face) | `[1, 3, 640, 640]` | 296 | 297 / 297 | 0 | 48.19 | 40.14 MB | Có | Chưa gọi sendnn (fx-audit) |
| `scrfd_10g_spyre_cut` | Face Detection (SCRFD-10G + 5 Landmarks) | `[1, 3, 640, 640]` | 121 | 121 / 121 | 0 | 26.68 | 8.06 MB | Có | Chưa gọi sendnn (fx-audit) |
| `person_face_640` | Person + Face Joint Detection | `[1, 3, 640, 640]` | 166 | 166 / 166 | 0 | 28.86 | 8.80 MB | Có | Chưa gọi sendnn (fx-audit) |
| `rtdetrv2_r18_base_encoder` | RT-DETR Base (COCO 80-cls: Traffic & Person) - Static Encoder Cut | `[1, 3, 640, 640]` | 251 | 246 / 251 | 0 | 54.77 | 31.50 MB | Có | Chưa gọi sendnn (fx-audit) |
| `rtdetrv2_r18_base_full` | RT-DETR Base (COCO 80-cls: Traffic & Person) - Full Graph Probe | `[1, 3, 640, 640]` | 680 | 664 / 684 | 0 | 60.50 | 38.25 MB | Có | Chưa gọi sendnn (fx-audit) |
| `yolo11m_traffic` | Traffic Detection (YOLO11m 4-cls) | `[1, 3, 640, 640]` | 403 | 424 / 424 | 0 | 67.78 | 38.29 MB | Có | Chưa gọi sendnn (fx-audit) |
| `rfdetr_medium_traffic_encoder` | Traffic Detection (RF-DETR Medium 576) - Static ViT+Projector Cut | `[1, 3, 576, 576]` | 626 | 546 / 628 | 0 | 73.51 | 45.04 MB | Có | Chưa gọi sendnn (fx-audit) |
| `rfdetr_medium_traffic_full` | Traffic Detection (RF-DETR Medium 576) - Full Graph Probe | `[1, 3, 576, 576]` | 1059 | 948 / 1066 | 0 | 78.20 | 57.30 MB | Có | Chưa gọi sendnn (fx-audit) |
