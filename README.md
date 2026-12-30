# SOICTERRA

Dự án hỗ trợ nhận diện và phân loại rác thải thông minh cho mọi nhà.

SOICTERRA là ứng dụng web giúp người dùng biết nên xử lý món đồ sắp bỏ đi như thế nào. Người dùng chọn một tấm ảnh, ứng dụng nhận ra các món trong ảnh và hướng dẫn cách xử lý từng món. Đây là sản phẩm của học phần Project 1.

## Tính năng

- **Quét ảnh:** chọn ảnh từ máy, kéo thả hoặc dán bằng `Ctrl+V`. Ứng dụng làm việc với ảnh chụp, chưa hỗ trợ quay video liên tục.
- **Thẻ hành động:** mỗi món có hướng xử lý, việc nên làm và điều cần tránh, thay đổi theo tình trạng người dùng chọn.
- **Báo "chưa xác định":** khi không đủ chắc chắn, ứng dụng đưa ra gợi ý để người dùng xác nhận.
- **Khoanh vùng và sửa nhãn:** người dùng quét lại món bị bỏ sót hoặc sửa kết quả sai.
- **Tra cứu:** 201 đồ vật, tìm được cả khi gõ không dấu.
- **Trợ lý hỏi đáp và tin tức môi trường.**
- **Giao diện tiếng Việt và tiếng Anh.**

## Cách hoạt động

1. **YOLO26s** tìm vật trong ảnh và xếp vào sáu nhóm: nhựa, giấy, kim loại, thủy tinh, hữu cơ, vải.
2. **CLIP ViT-B-32** gọi tên món đồ, sửa lại nhóm khi có đủ căn cứ, hoặc báo "chưa xác định".
3. **Cơ sở tri thức** chọn hướng xử lý theo các luật có sẵn.

Máy chủ viết bằng FastAPI, giao diện viết bằng React và TypeScript.

## Kết quả chính

| Phép đo | Kết quả |
|---|---|
| YOLO26s trên tập kiểm định (1.745 ảnh) | mAP@0.5 đạt 78,47%; mAP@0.5:0.95 đạt 60,60% |
| Đúng nhóm trên 8.408 ảnh từ bốn nguồn khác | 70,73% (chỉ dùng YOLO: 67,31%) |
| Báo "chưa xác định" với 799 ảnh ngoài sáu nhóm | 85,86% |

Tập để dành 1.769 ảnh chưa được dùng để đánh giá. Hướng dẫn xử lý được biên soạn từ nguồn công khai, chưa qua chuyên gia thẩm định, nên chỉ có giá trị tham khảo.

## Chạy ứng dụng

Yêu cầu Windows, Python 3.11 và Node.js. Mở PowerShell tại thư mục gốc:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend
npm ci
cd ..
Copy-Item .env.example .env
```

Trọng số YOLO26s không nằm trong Git. Đặt `best.pt` và `model_manifest.json` vào `weights/models/wastewise_yolo26s_v8_fresh_2t4/`, rồi sửa `DETECTOR_MODE=demo` thành `DETECTOR_MODE=real` trong tệp `.env`. Mô hình CLIP được tải tự động ở lần chạy đầu, cần có mạng. Khóa `GROQ_API_KEY` không bắt buộc.

```powershell
powershell -ExecutionPolicy Bypass -File .\dev.ps1
```

- Giao diện: http://127.0.0.1:5175
- Trạng thái máy chủ: http://127.0.0.1:8001/api/v1/ready (trả mã 200 khi mô hình đã sẵn sàng)

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
cd frontend
npm test -- --run
```

## Tài liệu

- [Tính năng và giới hạn](docs/features.md)
- [Kiến trúc hệ thống](docs/architecture.md)
- [Dữ liệu và kiểm tra dữ liệu](docs/data-audit.md)
- [Huấn luyện và kết quả](docs/training.md)
- [Cơ chế tự sửa nhãn của CLIP](docs/stage2-clip-unknown-gated-override.md)
- [Triển khai](docs/deployment.md)
- [Cấu hình trợ lý hỏi đáp](docs/CHATBOT_GROQ.md)
- [Bảng tin môi trường](docs/environment-news-feed.md)

## Nhóm thực hiện

Nguyễn Hữu Đức, Nguyễn Sỹ Thành, Nguyễn Hải Yến Nhi
