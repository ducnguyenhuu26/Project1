# Training YOLO26s v8

## Dữ liệu và lần train đã chọn

`multiclass_final_v8` có 18.332 ảnh: 14.818 train, 1.745 validation và 1.769 test. So với v7, v8 thêm 1.477 ảnh đã rà soát vào **train**; validation và test giữ nguyên. Thứ tự lớp là `plastic`, `paper`, `metal`, `glass`, `organic`, `textile`. Xem [kiểm toán dữ liệu](data-audit.md).

Notebook cuối là [wastewise_final_kaggle_v8_fresh_2t4.ipynb](../ml/notebooks/wastewise_final_kaggle_v8_fresh_2t4.ipynb). Notebook dùng hai GPU T4, bắt đầu từ trọng số pretrained `yolo26s.pt`, **không** dùng `best.pt` v7. Dữ liệu v8 phải được gắn riêng vào Kaggle. Thiết lập chính: `imgsz=640`, global batch 16, AMP, 2 worker/GPU. Tham số thời gian 10 giờ ưu tiên giới hạn phiên Kaggle, nên nó có thể ghi nhiều hơn 50 epoch; lần chạy này ghi 123 epoch.

## Kết quả validation

| Model | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| v7 | 83,60% | 69,39% | 77,43% | 59,43% |
| **v8 được chọn** | **84,21%** | **71,18%** | **78,63%** | **60,66%** |

Checkpoint tốt nhất của v8 ở epoch 108. Hai bộ được so trên cùng validation: toàn bộ 3.490 file ảnh/nhãn của split này giống nhau ở v7 và v8. Các chỉ số v8 lấy từ `results.csv` của lần train; manifest model ghi SHA-256 của `best.pt`. Chưa chấm tập test, chưa có kiểm tra theo từng lớp cho checkpoint v8 trong artifact được tải về, và chưa chứng minh chất lượng trên ảnh chụp thực tế tại Việt Nam.

## Artifact và cách dùng

Kaggle ZIP tải về chứa `weights/best.pt`, `weights/last.pt`, `results.csv`. Máy local đã tạo [manifest model](../ml/model_artifacts/wastewise_yolo26s_v8_fresh_2t4/model_manifest.json) sau khi kiểm tra SHA-256 và đúng sáu tên lớp trong checkpoint. Gói triển khai local `outputs/wastewise_yolo26s_v8_fresh_2t4_deploy.zip` chứa checkpoint, manifest, CSV và checksum; `outputs/` và `weights/` không được commit lên Git.

Dùng `best.pt` cho suy luận. Giữ `last.pt` và CSV để truy vết lần train. Khi thay model trên server, xác minh hash và class map, chạy smoke thật, rồi mới đổi traffic; xem [triển khai](deployment.md). Tập test chỉ nên chấm sau khi chọn checkpoint và ghi rõ kết quả riêng, không dùng để chọn lại model.
