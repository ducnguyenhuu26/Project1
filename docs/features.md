# Tính năng phiên bản hiện tại

| Tính năng | Cách hoạt động và giới hạn |
| --- | --- |
| Quét ảnh | FastAPI chạy YOLO26s v8, trả box, sáu lớp và confidence; chỉ hoạt động khi model thật sẵn sàng. |
| Camera trực tiếp | Gửi ảnh JPEG tuần tự tới cùng API, hiện box và thời gian suy luận; có đổi camera, tạm dừng và chốt khung. Trình duyệt phải cấp quyền camera. |
| Khoanh vùng | Quét lại crop của ảnh đã chọn và ghép box về tọa độ ảnh gốc. |
| Hiệu chỉnh | Sửa nhãn hoặc bỏ từng detection; phần sửa của người dùng không được trình bày là dự đoán AI. |
| Hướng dẫn KB | Chọn vật thể, xác nhận tình trạng và xem gợi ý xử lý; thông tin địa phương cần kiểm chứng riêng. |
| Tra cứu thủ công | Vật thể ngoài sáu lớp nhận diện vẫn có thể tra cứu trong KB. |
| Chatbot | Dùng Groq khi có key ở backend; nếu thiếu key hoặc lỗi thì dùng KB dự phòng. |
| Tin môi trường | API tổng hợp bài mới và bài đã lưu, có cache và nút làm mới. |
| Lịch sử | Trình duyệt lưu tóm tắt nhãn; không lưu ảnh vào lịch sử. |

Model v8 đạt mAP50–95 **60,66% trên validation**. Tập test và kiểm tra trên ảnh thực tế chưa hoàn tất, nên kết quả nhận diện cần người dùng xem lại trước khi làm theo hướng dẫn. Camera là luồng ảnh tuần tự, tốc độ có thể thấp trên CPU hoặc mạng chậm.

Chi tiết kỹ thuật: [kiến trúc](architecture.md). Cách chạy và triển khai: [README](../README.md), [deployment](deployment.md).
