# SOICTERRA

SOICTERRA là website nhận diện vật thể rác và hướng dẫn xử lý. Bản hiện tại dùng YOLO26s sáu lớp, FastAPI và React. Người dùng có thể quét ảnh, quét camera theo từng khung hình, khoanh lại vật thể bị bỏ sót, sửa nhãn và tra cứu Knowledge Base (KB).

## Trạng thái hiện tại

- Model được chọn: `wastewise_yolo26s_v8_fresh_2t4`, train từ `yolo26s.pt` trên dataset `multiclass_final_v8`.
- Validation mAP50–95: **60,66%** trên 1.745 ảnh. Tập test chưa được đánh giá; đây chưa phải số liệu nghiệm thu ngoài thực tế.
- Model đã được cài và kiểm tra trên backend local. Trọng số bị Git bỏ qua; mã nguồn và [manifest](ml/model_artifacts/wastewise_yolo26s_v8_fresh_2t4/model_manifest.json) được lưu trong repo.
- Nhánh `feat/soicterra-v3-frontend` có giao diện camera. Việc cập nhật website công khai và máy chủ production cần triển khai riêng; không suy ra trạng thái production từ kết quả local.

## Chạy tại máy Windows

Yêu cầu Python 3.11, Node.js và một bản PyTorch phù hợp với máy. Từ thư mục gốc:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend
npm ci
cd ..
```

Tạo `.env` từ `.env.example`. Để dùng model thật, giải nén [gói triển khai](docs/deployment.md) rồi đặt:

```dotenv
DETECTOR_MODE=real
MODEL_PATH=weights/models/wastewise_yolo26s_v8_fresh_2t4/best.pt
INFERENCE_DEVICE=cpu
```

Gói model không nằm trong Git; nếu thiếu checkpoint hoặc manifest, API sẽ báo chưa sẵn sàng. Chạy:

```powershell
.\dev.ps1
```

Website local: [http://127.0.0.1:5175](http://127.0.0.1:5175). API: [http://127.0.0.1:8001/api/v1/health](http://127.0.0.1:8001/api/v1/health). Với chế độ `real`, kiểm tra `/api/v1/ready` trả 200 trước khi thử ảnh. Camera cần quyền truy cập từ trình duyệt; khung hình được gửi tới API để nhận diện.

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_api.py
cd frontend
npm run build
npm test -- --run
```

Để thử model thật qua HTTP, xem lệnh smoke trong [triển khai](docs/deployment.md).

## Tài liệu hiện hành

- [Tính năng và giới hạn](docs/features.md)
- [Kiến trúc hệ thống](docs/architecture.md)
- [Dữ liệu và kiểm toán v8](docs/data-audit.md)
- [Training và kết quả](docs/training.md)
- [Triển khai và rollback](docs/deployment.md)
- [Cấu hình chatbot](docs/CHATBOT_GROQ.md)
- [Bảng tin môi trường](docs/environment-news-feed.md)
