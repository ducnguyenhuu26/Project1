# Triển khai SOICTERRA với model v8

## Artifact cần chuyển

Checkpoint không nằm trong Git. Gói local `outputs/wastewise_yolo26s_v8_fresh_2t4_deploy.zip` chứa `best.pt`, `model_manifest.json`, `results.csv` và `SHA256SUMS.txt`. SHA-256 của `best.pt` phải là:

```text
606c31c1df4861b78854bf6a5d96156bb8b30c4e5cbc31668ff496aa68a6c1f5
```

Manifest bản được theo dõi trong Git: [model_manifest.json](../ml/model_artifacts/wastewise_yolo26s_v8_fresh_2t4/model_manifest.json). Kiểm tra hash và sáu lớp trước khi bật API. Giữ bản model cũ và cấu hình cũ để rollback.

## Backend

Cài checkpoint vào thư mục version mới; helper không ghi đè model đã có:

```powershell
.\.venv\Scripts\python.exe scripts\install_model.py --checkpoint C:\private\soicterra-model\best.pt --manifest C:\private\soicterra-model\model_manifest.json
```

Local `.env` dùng `DETECTOR_MODE=real` và `MODEL_PATH=weights/models/wastewise_yolo26s_v8_fresh_2t4/best.pt`. Với Docker, image chỉ chứa code; mount thư mục có `best.pt` và manifest vào `/models` ở chế độ chỉ đọc. File môi trường của server dùng:

```dotenv
DETECTOR_MODE=real
MODEL_PATH=/models/best.pt
INFERENCE_DEVICE=cpu
CORS_ORIGINS=https://your-frontend.example
MAX_CONCURRENT_INFERENCES=1
ALLOW_LEGACY_MODEL_MANIFEST=false
```

`CORS_ORIGINS` phải đúng origin HTTPS của frontend. Key Groq, nếu dùng, chỉ nằm trong file môi trường riêng của backend. Chạy một worker Uvicorn theo `Dockerfile` hiện tại; ảnh và model không được đưa vào Docker build context.

Sau khi chạy API, kiểm tra `GET /api/v1/health` trả `mode=real`, `model_status=ready` và đúng model v8; `GET /api/v1/ready` phải trả 200. Smoke với ảnh thật có vật thể thuộc sáu lớp:

```powershell
.\.venv\Scripts\python.exe scripts\staging_smoke.py --base-url http://127.0.0.1:8001 --image frontend\public\quick-samples\plastic-bottle.jpg --roi 0 0 416 416
```

Smoke xác minh health, ready, catalog, quét ảnh và quét vùng. Thay URL bằng origin HTTPS của API khi kiểm tra server công khai.

## Frontend

Build tại thư mục `frontend` bằng `npm ci` và `npm run build`. Với Vercel, chọn root directory `frontend`, output `dist`, và đặt `VITE_API_URL` bằng **origin HTTPS của backend**, không thêm `/api`. Biến này được nhúng khi build, nên đổi URL phải build lại. Camera cần quyền trình duyệt và trang HTTPS hoặc môi trường local phù hợp.

Mã nguồn camera/model v8 nằm trên nhánh `feat/soicterra-v3-frontend`. Không giả định website công khai đã cập nhật chỉ vì code được push. Trước khi cho người dùng thật truy cập, triển khai cả backend lẫn frontend, kiểm tra camera trên trình duyệt/thiết bị thật, CORS, phản hồi API và thời gian xử lý. Nhánh `main` hiện đã phát triển khác nhánh này; không force push để thay thế.

## Rollback

Giữ lại image/backend cũ, thư mục model cũ và cấu hình môi trường cũ. Nếu kiểm tra thất bại, đổi `MODEL_PATH` về checkpoint trước đó, khởi động lại API và chạy smoke. Chỉ chuyển traffic khi `/api/v1/ready` và các phép quét thật đều qua.
