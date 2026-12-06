# Chatbot Groq

Frontend chỉ gọi `POST /api/v1/chat` của FastAPI. Key Groq nằm trên **backend**, không đưa vào biến `VITE_`, frontend hoặc Git.

Trong `.env` của backend:

```dotenv
GROQ_API_KEY=your-key
GROQ_MODEL=openai/gpt-oss-20b
```

Khởi động lại API sau khi đổi cấu hình. Backend gửi câu hỏi, tối đa tám lượt hội thoại gần nhất và đoạn KB phù hợp nếu có; ảnh quét không được gửi qua endpoint chat. Khi thiếu key, provider lỗi hoặc vượt hạn mức, API trả lời từ KB dự phòng. Một số câu hỏi an toàn được xử lý trực tiếp bằng hướng dẫn cố định ở backend.

Chatbot có thể đưa thông tin tham khảo; không coi câu trả lời là xác nhận về điểm thu gom, quy định hoặc khả năng tiếp nhận tại địa phương. Không nhập dữ liệu cá nhân nhạy cảm. Trạng thái cấu hình có thể xem tại `GET /api/v1/chat/status`.
