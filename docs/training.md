# Training YOLO26s v8

## Dữ liệu và lần train đã chọn

`multiclass_final_v8` có 18.332 ảnh: 14.818 train, 1.745 validation và 1.769 test. So với v7, v8 thêm 1.477 ảnh đã rà soát vào **train**; validation và test giữ nguyên. Thứ tự lớp là `plastic`, `paper`, `metal`, `glass`, `organic`, `textile`. Xem [kiểm toán dữ liệu](data-audit.md).

Notebook cuối là [wastewise_final_kaggle_v8_fresh_2t4.ipynb](../ml/notebooks/wastewise_final_kaggle_v8_fresh_2t4.ipynb). Notebook dùng hai GPU T4, bắt đầu từ trọng số pretrained `yolo26s.pt`, **không** dùng `best.pt` v7. Dữ liệu v8 phải được gắn riêng vào Kaggle. Thiết lập chính: `imgsz=640`, global batch 16, AMP, 2 worker/GPU. Tham số thời gian 10 giờ ưu tiên giới hạn phiên Kaggle, nên nó có thể ghi nhiều hơn 50 epoch; lần chạy này ghi 123 epoch.

## Kết quả validation

### Tổng hợp `v7` vs `v8` (1.745 ảnh / 8.548 objects)

| Model | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| v7 | 83,60% | 69,39% | 77,43% | 59,43% |
| **v8 (log epoch 108 — `results.csv`)** | **84,21%** | **71,18%** | **78,63%** | **60,66%** |
| **v8 (bảng đánh giá từng lớp — `model.val()`)** | **84,13%** | **71,41%** | **78,47%** | **60,60%** |

### Kết quả chi tiết theo từng lớp của `YOLO26s v8` (tập `val` 1.745 ảnh / 8.548 objects)

| Lớp | Ảnh | Objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plastic | 691 | 1.182 | 91,70% | 77,50% | 87,09% | 68,61% |
| Paper | 320 | 1.014 | 77,07% | 57,00% | 66,51% | 51,15% |
| Metal | 195 | 512 | 79,76% | 80,82% | 83,58% | 62,98% |
| Glass | 268 | 850 | 87,43% | 58,71% | 67,89% | 52,95% |
| Organic | 228 | 4.830 | 79,55% | 60,79% | 68,63% | 39,02% |
| Textile | 147 | 160 | 89,27% | 93,64% | 97,12% | 88,87% |
| **Tổng** | **1.745** | **8.548** | **84,13%** | **71,41%** | **78,47%** | **60,60%** |

Checkpoint tốt nhất của v8 ở epoch 108. Hai bộ được so trên cùng validation: toàn bộ 3.490 file ảnh/nhãn của split này giống nhau ở v7 và v8. Chênh lệch rất nhỏ (~0,1–0,2%) giữa dòng log epoch 108 trong `results.csv` và bảng từng lớp đến từ chế độ đánh giá độc lập `model.val()` của Ultralytics. Manifest model ghi SHA-256 của `best.pt`. Tập test nội bộ 1.769 ảnh chưa mở đánh giá; đánh giá ngoài miền chi tiết của `YOLO26s v8` trên 4 bộ dữ liệu độc lập (8.408 ảnh) được trình bày trong báo cáo chính và [stage2-clip-unknown-gated-override.md](stage2-clip-unknown-gated-override.md).

## Artifact và cách dùng

Kaggle ZIP tải về chứa `weights/best.pt`, `weights/last.pt`, `results.csv`. Máy local đã tạo [manifest model](../ml/model_artifacts/wastewise_yolo26s_v8_fresh_2t4/model_manifest.json) sau khi kiểm tra SHA-256 và đúng sáu tên lớp trong checkpoint. Gói triển khai local `outputs/wastewise_yolo26s_v8_fresh_2t4_deploy.zip` chứa checkpoint, manifest, CSV và checksum; `outputs/` và `weights/` không được commit lên Git.

Dùng `best.pt` cho suy luận. Giữ `last.pt` và CSV để truy vết lần train. Khi thay model trên server, xác minh hash và class map, chạy smoke thật, rồi mới đổi traffic; xem [triển khai](deployment.md). Tập test chỉ nên chấm sau khi chọn checkpoint và ghi rõ kết quả riêng, không dùng để chọn lại model.
