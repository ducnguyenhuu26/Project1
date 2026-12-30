# Kiến trúc SOICTERRA hiện tại

## Luồng nhận diện

```text
Ảnh tải lên
  → FastAPI /api/v1/scans
  → kiểm tra ảnh và giới hạn request
  → YOLO26s v8: box + một trong sáu lớp + confidence
  → CLIP ViT-B-32: gọi tên món, sửa nhãn hoặc báo chưa xác định
  → taxonomy và Knowledge Base
  → React: khung ảnh, sửa nhãn, hướng dẫn xử lý
```

Frontend React/Vite gọi FastAPI. Ảnh JPEG, PNG hoặc WebP được giới hạn 10 MB và 24 megapixel trước khi suy luận. API chỉ dùng model khi `DETECTOR_MODE=real` và manifest cạnh checkpoint khớp hash, taxonomy và thứ tự lớp. `/api/v1/health` báo trạng thái; `/api/v1/ready` trả 200 khi model thật đã nạp.

YOLO26s dự đoán sáu lớp `plastic`, `paper`, `metal`, `glass`, `organic`, `textile`. Mô hình không quyết định quy định xử lý rác địa phương. Với vật thể bị bỏ sót, người dùng có thể khoanh vùng và gọi `/api/v1/scans/region`; box mới được đưa về tọa độ ảnh gốc. Người dùng cũng có thể sửa hoặc bỏ phát hiện và tra cứu vật thể ngoài sáu lớp bằng KB.

## Vì sao dùng 640?

Lần train đã chọn dùng `imgsz=640`. Khi suy luận, Ultralytics chuẩn hóa ảnh theo kích thước đầu vào đó và giữ tỉ lệ bằng padding. Kích thước 640 là điểm cân bằng thực dụng giữa chi tiết vật thể nhỏ, bộ nhớ và thời gian xử lý trong thiết lập đã được kiểm thử. Giảm kích thước có thể tăng tốc nhưng cũng có thể mất box nhỏ; cần đo lại trên cùng validation trước khi đổi.

## Các dịch vụ bổ trợ

KB và taxonomy nằm ở backend; hướng dẫn phụ thuộc loại vật thể và tình trạng do người dùng xác nhận. Chatbot gọi Groq khi có key và dùng câu trả lời KB dự phòng khi thiếu key hoặc provider lỗi. Bảng tin môi trường lấy từ nguồn tin công khai và có cache. Lịch sử quét chỉ lưu nhãn tóm tắt trong trình duyệt, không lưu ảnh gốc vào lịch sử đó.

Xem [tính năng](features.md), [training](training.md) và [triển khai](deployment.md).
