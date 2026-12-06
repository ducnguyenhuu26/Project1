# Dữ liệu multiclass_final_v8

Dataset v8 gồm **18.332 ảnh** và sáu lớp theo thứ tự: `plastic`, `paper`, `metal`, `glass`, `organic`, `textile`.

| Split | Ảnh | Vai trò |
| --- | ---: | --- |
| Train | 14.818 | Học trọng số |
| Validation | 1.745 | Chọn checkpoint, so model |
| Test | 1.769 | Giữ riêng cho đánh giá cuối |

v8 kế thừa v7 và thêm **1.477 ảnh đã rà soát** từ `trash_detection_hf_cc_by_4` vào train. Validation và test không đổi so với v7; so sánh local xác nhận toàn bộ 3.490 file ảnh/nhãn validation giống hệt theo đường dẫn và SHA-256.

`datasets/multiclass_final_v8/audit_report.json` ghi: mọi ảnh giải mã được; có nhãn tương ứng; box YOLO hợp lệ; hash ảnh khớp manifest; không có ảnh trùng chính xác hoặc rò rỉ nhóm nguồn giữa các split theo quy tắc kiểm toán đã chạy. Báo cáo cũng có ứng viên gần trùng từ sàng lọc dHash; đó là danh sách cần hiểu theo quy trình rà soát, không phải bằng chứng tự động rằng mọi cặp đều trùng.

Nguồn chi tiết, ảnh bị loại và hash từng ảnh nằm trong `datasets/multiclass_final_v8/dataset_manifest.json`. `datasets/` không lưu trong Git; phải chuyển dataset riêng khi cần tái lập train. Chỉ số validation ở [training](training.md) chưa thay thế kiểm tra test hoặc đánh giá ngoài miền dữ liệu.
