# SỔ TAY BẢO VỆ TỪ A–Z — SOICTERRA / WASTEWISE VN

> **Học phần:** Đồ án 1 (Project 1) — Trường CNTT&TT, Đại học Bách khoa Hà Nội  
> **Đề tài:** Hệ thống nhận diện rác thải hai tầng (`YOLO26s` + `CLIP ViT-B-32`) và hướng dẫn phân loại an toàn theo cơ sở tri thức xác định  
> **Nhánh mã nguồn đối chiếu:** `feat/unknown-abstention-grid-search` (kèm sửa UI `ScanStudio.tsx` / `ActionCard.tsx`, bộ kiểm thử lõi **372/372 PASS**)  
> **Phiên bản tài liệu:** Chuẩn hóa sau vòng rà soát chéo (`REVIEW.md`, `check_eval.py`, `check_merge.py`, kiểm tra trực tiếp `outputs/best.pt`). Mọi con số dưới đây đã được đối chiếu đúng mẫu số, đúng đơn vị và **không chứa các kết luận sai đơn vị hay thổi phồng**.

---

## MỤC LỤC

- [A. Bức tranh tổng quan 60 giây & triết lý thiết kế](#a-bức-tranh-tổng-quan-60-giây--triết-lý-thiết-kế)
- [B. Kiến trúc tổng thể, bản đồ mã nguồn & REST API](#b-kiến-trúc-tổng-thể-bản-đồ-mã-nguồn--rest-api)
- [C. Tầng 0 — Bảo vệ hệ thống, chuẩn hóa ảnh & toàn vẹn mô hình](#c-tầng-0--bảo-vệ-hệ-thống-chuẩn-hóa-ảnh--toàn-vẹn-mô-hình)
- [D. Tầng 1 (~60% trọng tâm) — Dữ liệu, YOLO26s v8 & hậu xử lý hình học](#d-tầng-1-60-trọng-tâm--dữ-liệu-yolo26s-v8--hậu-xử-lý-hình-học)
- [E. Tầng 2 (~40% trọng tâm) — CLIP ViT-B-32, 3 nhánh quyết định & Grid Search](#e-tầng-2-40-trọng-tâm--clip-vit-b-32-3-nhánh-quyết-định--grid-search)
- [F. Tầng 3 & Tầng 4 — Knowledge Base xác định, Groq Chat, RSS & Frontend](#f-tầng-3--tầng-4--knowledge-base-xác-định-groq-chat-rss--frontend)
- [G. Từ điển tra cứu nhanh toàn bộ con số](#g-từ-điển-tra-cứu-nhanh-toàn-bộ-con-số)
- [H. Kịch bản thuyết trình 10 phút & Demo live 5 bước](#h-kịch-bản-thuyết-trình-10-phút--demo-live-5-bước)
- [I. Ngân hàng 20 câu hỏi phản biện khó nhất & cách trả lời ghi điểm](#i-ngân-hàng-20-câu-hỏi-phản-biện-khó-nhất--cách-trả-lời-ghi-điểm)
- [J. Checklist chốt trước giờ bảo vệ](#j-checklist-chốt-trước-giờ-bảo-vệ)

---

## A. Bức tranh tổng quan 60 giây & triết lý thiết kế

### 1. Bài toán thực tế giải quyết
Một mô hình phát hiện vật thể phân loại theo **6 vật liệu thô** (`plastic`, `paper`, `metal`, `glass`, `organic`, `textile`) gặp **3 điểm mù nghiêm trọng** khi dùng ngoài đời:
1. **Cùng vật liệu nhưng khác hoàn toàn luồng xử lý:** Chai nhựa PET (`recyclable`) khác hộp xốp cơm (`residual`); giấy in sạch (`recyclable`) khác khăn giấy bẩn (`residual`).
2. **Vật ngoài phân phối (OOD):** Hộp sữa nhiều lớp, cốc giấy tráng nhựa, pin tiểu, bình xịt áp suất không nằm trong 6 lớp YOLO. Nếu luôn ép về 6 lớp, hệ thống sẽ gán nhầm sang thùng `TÁI CHẾ`.
3. **Giới hạn của ảnh tĩnh 2D & chi phí VLM đám mây:** Không thể nhìn ảnh 2D mà chắc chắn rác sạch hay dính dầu mỡ, pin có phồng không, bình xịt còn áp suất không; còn gọi API VLM đám mây cho mọi lượt quét thì tốn phí, phụ thuộc mạng và lộ ảnh người dùng.

### 2. Giải pháp SOICTERRA trong 1 câu
> **Kiến trúc hai tầng chạy 100% cục bộ trên CPU (`YOLO26s` + `OpenCLIP ViT-B-32`) kết hợp Cơ sở tri thức xác định (KB 201 món):** tách biệt hoàn toàn *AI nhận diện vật thể* khỏi *hệ luật an toàn* quyết định luồng xử lý.

*(Lưu ý: chỉ luồng quét ảnh chạy 100% local CPU; trợ lý chat Groq và bản tin RSS là tiện ích mở rộng tùy chọn có dùng mạng.)*

### 3. Phễu tri thức `6 → 37 (+29) → 201`
| Tầng | Quy mô | Vai trò | Tại sao không gộp hết vào 1 mô hình? |
| :--- | :--- | :--- | :--- |
| **Tầng 1 — YOLO26s** | **6 lớp vật liệu thô** | Định vị khung bao (`bbox_xyxy`) ổn định cho `plastic`, `paper`, `metal`, `glass`, `organic`, `textile` | Ít lớp nên box chắc chắn, không loãng nhãn hay mất cân bằng nặng |
| **Tầng 2 — CLIP zero-shot** | **77 prototypes** = **37** món 6 lớp + **29** món OOD gợi ý + **6** neo chung + **5** neo phi-rác | Khớp tên món cụ thể (37 món); 29 món OOD chỉ dùng cho gợi ý 1 chạm khi rơi vào `UNKNOWN` | Không nhồi 135/201 món còn lại vào CLIP để tránh nhiễu chéo (*prototype interference*) |
| **Tầng 3 — KB xác định** | **201 đồ vật / 16 nhóm / 9 luồng + `unknown`** | Tính toán bước sơ chế, cảnh báo an toàn, tra cứu thủ công, điểm hạ cánh khi AI trả `UNKNOWN` | Đảm bảo không ảo giác (*hallucination*) với rác nguy hại, y tế, sắc nhọn |

### 4. Triết lý 3 nhánh quyết định & tỷ trọng đồ án
- **Nhánh 1 — Đồng thuận (2A):** YOLO và CLIP cùng khớp một món trong lớp YOLO → trả ngay tên món & Quick Action Card.
- **Nhánh 2 — Bất đồng nghi YOLO sai (2B):** Chỉ khi Bước 2A không khớp (rơi vào cổng `UNKNOWN`), hệ thống mới kiểm tra 5 chốt an toàn để tự sửa **nghiêm ngặt trong 6 lớp YOLO (`6cls_only`)**.
- **Nhánh 3 — Không chắc hoặc ngoài 6 lớp (2C):** Trượt bất kỳ chốt nào → trả trạng thái trung tính **`CHƯA XÁC ĐỊNH · CẦN KIỂM TRA`** (`stream_id = "unknown"`, **không mặc định đẩy vào `TÁI CHẾ`**), kèm Top-3 cùng nhóm và gợi ý OOD 1 chạm (`cross_class_hint`).
- **Tỷ trọng trình bày:** **~60% Stage 1 (Dữ liệu + `YOLO26s v8` + hậu xử lý)** / **~40% Stage 2 (`CLIP ViT-B-32` + 3 nhánh + Grid Search + KB)**.

---

## B. Kiến trúc tổng thể, bản đồ mã nguồn & REST API

### 1. Sơ đồ luồng rẽ nhánh hoàn chỉnh

```mermaid
flowchart TD
    A["Ảnh đầu vào (JPEG/PNG/WebP, <= 10 MB, <= 24 MP)"] --> B["Tầng 0: BoundedSemaphore(2), EXIF transpose, kiểm định SHA-256 checkpoint"]
    B --> C["Tầng 1: YOLO26s v8 chạy 1 lượt (imgsz=640, conf=0,15)"]
    C --> D{"Có box Primary (>= 0,35)?"}

    D -- "Không" --> E{"Có box Recovery (0,15..0,35, tối đa 3)?"}
    E -- "Không" --> Z["Báo chưa phát hiện — mời khoanh vùng (>= 16x16 px) hoặc tra cứu KB"]
    E -- "Có" --> F{"CLIP cứu hộ: matched & không override & raw >= 0,28 & raw > nw_max?"}
    F -- "Không" --> Z
    F -- "Có (origin = ai_recovery)" --> G

    D -- "Có" --> G["Hậu xử lý: merge_organic_clusters (DFS) & dedupe khác lớp (IoU >= 0,70 + CLIP arbiter)"]
    G --> H["Tầng 2: CLIP ViT-B-32 Dual-Scale Letterbox (pad 0,06/0,24; trọng số 0,65/0,35) trên 77 prototypes"]
    H --> I["Bước 2A: Hierarchical Stream (softmax tau=65) trong đúng lớp YOLO"]
    I --> J{"top1_raw >= min_raw (0,25; textile=0,24) VÀ top1_raw >= generic_sim?"}

    J -- "Có — ĐỒNG THUẬN" --> K["MATCHED: Giữ nguyên nhãn YOLO, trả tên món cụ thể"]
    J -- "Không — CỔNG UNKNOWN" --> L["Bước 2B: Tìm món mạnh nhất trong 5 lớp YOLO còn lại (6cls_only)"]
    L --> M{"Đủ 5 chốt: raw >= 0,28 & margin >= 0,08 & >= generic & >= nw+0,02 & conf_yolo <= 0,85?"}

    M -- "Có" --> N["OVERRIDE (6cls_only): Tự sửa nhóm, giữ yolo_category_id, kiểm tra chốt kép ở main.py"]
    M -- "Không" --> O["Bước 2C: UNKNOWN trung tính (stream = unknown, không mặc định tái chế)"]
    O --> P{"Quét 66 món ngoài lớp YOLO (gồm 29 OOD): raw >= 0,26 & margin >= 0,08 & >= nw+0,02 & >= generic?"}
    P -- "Có" --> Q["Đính kèm gợi ý 1 chạm cross_class_hint (viền đỏ nếu nguy hại)"]
    P -- "Không" --> R["Chỉ hiện Top-3 cùng nhóm + nút tra cứu / hỏi Trợ lý AI"]

    K --> S["Tầng 3: Deterministic KB (201 món / 16 nhóm / 9 luồng + unknown) -> Quick Action Card"]
    N --> S
    Q --> S
    R --> S
```

### 2. Bản đồ các tệp mã nguồn cốt lõi
| Tệp | Trách nhiệm chính |
| :--- | :--- |
| `backend/admission.py` | `RequestGuards`: `BoundedSemaphore(2)` không chặn + sliding-window rate limiter theo `(scope, client_ip)` (`OrderedDict` tối đa 10.000 khóa) |
| `backend/main.py` | FastAPI điều phối toàn pipeline Stage 0 → 1 → Recovery → Post-process → Stage 2 → KB, chốt kép `YOLO_SIX_CLASSES` và 13 endpoints |
| `backend/services.py` | `load_model_manifest` (SHA-256), `RealYOLODetector`, `predict_with_recovery`, `merge_organic_clusters`, `dedupe_cross_class_overlaps` |
| `backend/clip_classifier.py` | `LocalCLIPRefiner`, cache embedding SHA-256, `pad_to_square`, Dual-Scale Letterbox, Hierarchical Stream, 5 chốt Override, `cross_class_hint` |
| `backend/clip_catalog.json` | 77 prototype tiếng Anh/Việt (`37` món 6 lớp + `29` OOD + `6` generic + `5` non-waste) |
| `backend/recommendations.py` | Fail-fast validator cho KB/catalog v2.1/taxonomy, tìm kiếm không dấu, chuỗi luật xác định `recommend()` |
| `backend/quick_advice.py` | `STREAM_VISUALS` (priority 1–7), `conservative_default_answers()`, `build_quick_card()` (tách `unknown_object` khỏi `coarse_only`) |
| `backend/chat.py` | Adapter Groq LLM (`openai/gpt-oss-20b`), 2 lớp ngắt an toàn khẩn cấp và fallback thuần KB |
| `backend/environment_news.py` | Tổng hợp RSS tiếng Việt qua whitelist 14 báo uy tín, giới hạn 2 MB, cache JSON 24h (tối đa 25 bài) |
| `frontend/src/main.tsx` | State machine trung tâm (`AbortController`, `requestVersion`, `regionRequestVersion`, lịch sử `localStorage` 12 lượt) |
| `frontend/src/components/ScanStudio.tsx` | Upload / kéo thả / `Ctrl+V` / 3 ảnh mẫu / SVG overlay / khoanh vùng quét lại `≥ 16×16` px / dòng truy vết gốc–đích |
| `frontend/src/components/ActionCard.tsx` | Huy hiệu luồng xử lý, thanh truy vết Stage 1 → Stage 2, `quick_chips`, Top-3 cùng nhóm, nút gợi ý 1 chạm OOD (tự ẩn sau khi bấm) |

### 3. Danh mục 13 REST API endpoints
1. `GET /api/v1/health` — trạng thái hệ thống, `model_status`, `stage2_clip_ready`, `stage2_mode`, `stage2_features`
2. `GET /api/v1/ready` — kiểm tra sẵn sàng khi `DETECTOR_MODE=real` (`503` nếu lỗi YOLO)
3. `POST /api/v1/scans` — chạy toàn bộ pipeline Stage 1 + Recovery + Post-process + Stage 2 + Quick Card
4. `POST /api/v1/scans/region` — quét lại vùng khoanh (`≥ 16×16` px), quy đổi tọa độ về ảnh gốc
5. `POST /api/v1/quick-advice` — tính lại `QuickCard` khi bấm `quick_chips` hoặc `cross_class_hint`
6. `GET /api/v1/waste-types` — danh mục vật liệu, taxonomy, FAQ, nguồn tham khảo
7. `GET /api/v1/waste-types/{id}` — chi tiết 1 nhóm vật liệu (`404` nếu thiếu)
8. `GET /api/v1/recommendations/catalog` — tìm kiếm không dấu trên 201 món KB (`limit ≤ 500`)
9. `GET /api/v1/recommendations/objects/{id}` — chi tiết 1 món KB & câu hỏi đi kèm
10. `POST /api/v1/recommendations/evaluate` — đánh giá khuyến nghị chi tiết theo wizard (Pydantic strict)
11. `GET /api/v1/chat/status` — trạng thái cấu hình Groq API và tên model
12. `POST /api/v1/chat` — trợ lý AI bám sát KB kèm ngắt an toàn (`10 req/60s/IP`)
13. `GET /api/v1/news/environment` — bản tin môi trường RSS (cache 24h; refresh `1 req/60s/IP`)

### 4. Thiết kế truy vết trong `DetectionResponse`
Luôn tách rõ nhãn gốc và nhãn sau tinh chỉnh:
- `yolo_category_id`: **luôn giữ nguyên nhóm gốc Stage 1** để truy vết (không bao giờ bị ghi đè).
- `category_id`: nhóm sau khi xét override (`6cls_only`).
- `stage2_override` + `override_note_vi`: đánh dấu rõ ca tự sửa để UI đổi màu cam giải thích cho người dùng.
- `match_status`: `"matched"` / `"unknown_object"` / `"coarse_only"`.
- `cross_class_hint`: object gợi ý 1 chạm ngoài lớp YOLO (kèm `is_hazardous`).
- `quick_card`: thẻ hành động sẵn sàng hiển thị ngay (0 cú bấm).

> **Lưu ý kỹ thuật cần trung thực khi được hỏi:** Hiện tại ở nhánh override trong `main.py`, `class_id` vẫn giữ mã số nguyên của lớp YOLO gốc trong khi `category_id` và `label` đã đổi sang lớp mới (mặc dù `yolo_category_id` vẫn giữ đúng nhóm gốc). Nên nói rõ trường `category_id` là nhãn cuối dùng cho ứng dụng, còn `yolo_category_id` là nhãn gốc truy vết.

---

## C. Tầng 0 — Bảo vệ hệ thống, chuẩn hóa ảnh & toàn vẹn mô hình

| Cơ chế / Con số | Vị trí | Giải thích ngắn gọn |
| :--- | :--- | :--- |
| `JPEG`, `PNG`, `WebP` (`HTTP 415`) | `backend/main.py` | Chặn tệp không phải định dạng ảnh hỗ trợ |
| `≤ 10 MB` (`HTTP 413`) | `backend/main.py` | Chặn upload quá tải bộ nhớ |
| `≤ 24.000.000 px` (24 MP, `HTTP 413`) | `backend/main.py` | Phòng chống *decompression bomb* (tệp nhỏ nhưng giải nén cực lớn) |
| `raw.verify()` + `exif_transpose().convert("RGB")` | `backend/main.py` | Kiểm tra tệp ảnh nguyên vẹn trước khi decode; sửa lỗi ảnh dọc chụp điện thoại bị xoay ngang |
| `BoundedSemaphore(2)` (non-blocking, `HTTP 503`) | `backend/admission.py` | Chỉ cho phép tối đa 2 lượt suy luận CPU cùng lúc; vượt ngưỡng trả `503` kèm `Retry-After: 2` để không treo CPU |
| `10 req/60s/IP` (`/chat`) & `1 req/60s/IP` (`/news?refresh=true`) | `backend/admission.py` | Bảo vệ quota Groq API và tránh spam RSS (`OrderedDict` giới hạn 10.000 khóa chống phình RAM) |
| `SHA-256` manifest (64 ký tự hex) | `backend/services.py` | Đối chiếu hash `best.pt`, `taxonomy_version`, tính liên tục `class_id` từ 0 và khớp `model.names` lúc khởi động |
| Kiểm tra bbox hữu hạn & `conf ∈ [0, 1]` (`HTTP 502`) | `backend/main.py` | Chặn dữ liệu bất thường từ detector lọt ra UI |

*(Lưu ý: `client_key()` lấy trực tiếp `request.client.host`, không tin tưởng `X-Forwarded-For` khi chưa cấu hình trusted proxy.)*

---

## D. Tầng 1 (~60% trọng tâm) — Dữ liệu, YOLO26s v8 & hậu xử lý hình học

### 1. Kiến trúc `YOLO26s` (ĐÃ KIỂM TRA TRỰC TIẾP TRÊN `outputs/best.pt`)
- Quy mô: khoảng **9,47 triệu tham số**, **20,8 GFLOPs** (sau *fuse* ở `imgsz = 640`), kiến trúc một bước *anchor-free*, 3 khối Backbone – Neck (FPN/PAN ở 3 mức `P3/P4/P5`: `80×80`, `40×40`, `20×20`) – Head.
- **ĐIỂM CỰC KỲ QUAN TRỌNG — KHÔNG ĐƯỢC NÓI SAI KHI BẢO VỆ:**
  - Kiểm tra trực tiếp checkpoint `outputs/best.pt`: **`Head: Detect, reg_max: 1, dfl: Identity()`**.
  - **YOLO26 đã LOẠI BỎ Distribution Focal Loss (DFL)** (khác với YOLOv8/v11) và sử dụng **hồi quy khoảng cách L1** (`train/l1_loss`, `val/l1_loss`) kết hợp **IoU loss** (`box`) và **classification loss** (`cls`):
    $$\mathcal{L}_{\text{total}} = \lambda_{\text{box}}\,\mathcal{L}_{\text{box}} + \lambda_{\text{cls}}\,\mathcal{L}_{\text{cls}} + \lambda_{\text{l1}}\,\mathcal{L}_{\text{l1}}$$
  - *Điểm cộng lớn:* nếu hội đồng hỏi *"YOLO26 khác YOLOv8 chỗ nào?"*, bạn trả lời được ngay chi tiết `reg_max = 1`, bỏ DFL để đơn giản hóa head và tối ưu suy luận!

### 2. Bộ dữ liệu `multiclass_final_v8` (18.332 ảnh, 5 nguồn, 6 lớp)
- **Phân bổ split:** **14.818 Train / 1.745 Val / 1.769 Test** (kế thừa từ `v7` 16.855 ảnh; chỉ bổ sung 1.477 ảnh đã rà soát vào `train`, giữ nguyên tuyệt đối `val` và `test` để so sánh công bằng).

| Nguồn dữ liệu | Train | Val | Test | Tổng | Vai trò / Lưu ý |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `roboflow_garbage_v3_v2` | 8.347 | 1.045 | 1.047 | 10.439 | Đa lớp, nền thực tế phong phú |
| `knr_pet7_v2` | 4.080 | 527 | 539 | 5.146 | Chai nhựa, lon, thủy tinh |
| `mrs_trash_textile_only` | 722 | 147 | 159 | 1.028 | **Nguồn duy nhất** cho lớp `textile` |
| `taco_odbl` | 192 | 26 | 24 | 242 | Chỉ giữ ảnh giấy phép ODbL |
| `trash_detection_hf_cc_by_4` | +1.477 | 0 | 0 | 1.477 | Bổ sung riêng cho `v8 train` |
| **Tổng (`multiclass_final_v8`)** | **14.818** | **1.745** | **1.769** | **18.332** | `val`/`test` đóng băng từ `v7` |

- **Hai đặc trưng cấu trúc quyết định toàn bộ thiết kế:**
  1. **`organic` có mật độ box cực cao:** `35.509` boxes / `1.828` ảnh `v7 train` (~**19,4–21,2 boxes/ảnh**, `4.830` boxes trên 228 ảnh `val`!) do rác hữu cơ dạng mảnh vụn chồng chất → lý do trực tiếp phải xây dựng `merge_organic_clusters`.
  2. **`textile` ít và đơn nguồn:** chỉ `827` boxes trong `v7 train` (`160` boxes trên 147 ảnh `val`), lấy từ duy nhất 1 nguồn `mrs_trash_detection_textile_only` → giải thích độ sụt giảm khi chạy ngoài miền.
- **Chốt kiểm toán dữ liệu:** loại bỏ **nguyên ảnh** chứa `cigarette_litter` (không chỉ xóa box, tránh biến tàn thuốc thành nền âm tính sai); kiểm tra giải mã ảnh, tọa độ bbox, giấy phép ODbL cho TACO; đối với bản `v7` đã kiểm toán không trùng lặp/rò rỉ nhóm/gần trùng pHash (cần lưu ý trung thực: *báo cáo audit trong kho hiện có cho `v7`; `v8` thêm 1.477 ảnh vào `train` và giữ nguyên `val`/`test`*).
- **Tập test nội bộ `1.769` ảnh:** ghi rõ trong manifest là **chưa mở đánh giá** (cố ý giữ đóng băng cho bước chốt mô hình cuối).

### 3. Quy trình huấn luyện Kaggle 2×T4 & vì sao loại `YOLO26s v9`
- **Train fresh** từ `yolo26s.pt` (không kế thừa `v7 best.pt`) bằng DDP trên 2 GPU Tesla T4.
- Siêu tham số chính: `ultralytics==8.4.210`, `imgsz=640`, `global batch=16` (8/GPU), `AMP=True`, `workers=2/GPU`, `seed=42`, `deterministic=True`, `patience=15`, `close_mosaic=10`, `time=10h`.
- Ghi nhận **123 epochs**, chọn checkpoint tốt nhất tại **epoch 108** (SHA-256 `606c31c1...`).
- **So sánh `v7` vs `v8` (trên cùng `val` 1.745 ảnh / 8.548 objects):**
  - `v7`: P `83,60%` / R `69,39%` / mAP@0.5 `77,43%` / mAP@0.5:0.95 `59,43%`.
  - `v8` (log ep.108 `results.csv`): P `84,21%` / R `71,18%` / mAP@0.5 `78,63%` / mAP@0.5:0.95 `60,66%`.
  - `v8` (đánh giá độc lập `model.val()`): **P `84,13%` / R `71,41%` / mAP@0.5 `78,47%` / mAP@0.5:0.95 `60,60%`**.
- **Vì sao loại bỏ `YOLO26s v9`?** Fine-tune nối tiếp trên dữ liệu auto-label nhỏ (`vn-trash` + `RealWaste`) gây **quên nghiêm trọng (*catastrophic forgetting*)**: `RealWaste` (15%) nhảy từ `47,81% → 93,73%`, nhưng **`keremberke test` mAP@0.5 sụp `79,23% → 67,36%` (−11,87 pp)**, mAP@0.5:0.95 sụp `−8,47 pp`, Recall sụp `−14,84 pp`, và `textile` trên `alistairking` sụp `31,5% → 3,0%`.

### 4. Kết quả từng lớp của `YOLO26s v8` trên `val` nội bộ (`1.745` ảnh / `8.548` objects)
| Lớp | Ảnh | Objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Nhận xét ngắn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Plastic` | 691 | 1.182 | 91,70% | 77,50% | 87,09% | 68,61% | Cân bằng tốt nhất |
| `Paper` | 320 | 1.014 | 77,07% | 57,00% | 66,51% | 51,15% | Recall thấp hơn do giấy dễ biến dạng |
| `Metal` | 195 | 512 | 79,76% | 80,82% | 83,58% | 62,98% | Ổn định cả trong & ngoài miền |
| `Glass` | 268 | 850 | 87,43% | 58,71% | 67,89% | 52,95% | Chính xác cao, bỏ sót vật trong suốt |
| `Organic` | 228 | 4.830 | 79,55% | 60,79% | 68,63% | **39,02%** | Rất nhiều mảnh nhỏ nên khó khít ở IoU cao |
| `Textile` | 147 | 160 | 89,27% | 93,64% | **97,12%** | **88,87%** | Cao vì đồng nhất 1 nguồn ảnh duy nhất |
| **Tổng (Macro)** | **1.745** | **8.548** | **84,13%** | **71,41%** | **78,47%** | **60,60%** | |

> **Cảnh báo đơn vị (TUYỆT ĐỐI KHÔNG NÓI SAI):** Không lấy `mAP@0.5` theo box (`97,12%`) trừ `Recall` theo ảnh ngoài miền (`42,00%`) rồi kết luận "giảm 55,1 pp" — hai chỉ số này **khác định nghĩa và đơn vị**. Hãy nói: *"trên val nội bộ, textile có mAP@0.5 = 97,12% và Recall theo box = 93,64%; còn khi chạy zero-shot ngoài miền (8.408 ảnh), Recall theo ảnh chỉ đạt 42,00% — cho thấy dấu hiệu domain shift rõ rệt do lớp này chỉ học từ 1 nguồn ảnh."*

### 5. Suy luận 1 lượt, cứu hộ Tier-1 & hậu xử lý hình học
- **Chạy 1 lượt `conf = 0,15` (`predict_with_recovery`):** tiết kiệm gấp đôi thời gian CPU so với chạy 2 lần. Tách thành:
  - `Primary`: `conf ≥ 0,35`.
  - `Recovery`: `0,15 ≤ conf < 0,35` (tối đa **3 box** điểm cao nhất).
  - **Điều kiện cứu hộ (chỉ chạy khi `Primary` rỗng hoàn toàn):** `match_status == "matched"`, `not stage2_override`, `raw_sim ≥ 0,28` và `raw_sim > max_non_waste_similarity`. (Đánh đổi thực tế: cứu rất sạch trên `ak_rw` `14/0/0` và `mostafaabla` `3/1/0`, kém hơn trên nền bê tông nhiễu `RealWaste` `16 đúng / 17 sai / 5 OOD lọt qua` → UI luôn đính kèm cảnh báo kiểm tra lại).
- **Gom cụm hữu cơ (`merge_organic_clusters`):** duyệt DFS gộp 2 khung `organic` (`origin == "ai"`) khi:
  $$\mathrm{IoU}(a, b) \ge 0,15 \;\;\lor\;\; \text{khoảng cách}(a, b) \le 0,18 \cdot \max(w_a, h_a, w_b, h_b)$$
  5 lớp vật liệu cứng giữ tách biệt.
- **Ablation trước/sau gom cụm (`kaggle_bbox384`, 125 ảnh, 205 GT boxes gồm 63 organic, `conf = 0,35`, `IoU ≥ 0,50`):**

| Chế độ (`conf = 0,35`) | Khớp | Dư (`extra`) | Bỏ sót | Precision | Recall | Hữu cơ (khớp / dư / sót) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Trước gom (`raw`)** | 167 | 239 | 38 | 41,13% | 81,46% | 50 / **194** / 13 |
| **Sau gom (`merge_organic_clusters`)** | 142 | 49 | 63 | **74,35%** | 69,27% | 25 / **4** / 38 |

  - **Cách giải thích cực chắc khi hội đồng hỏi:** *Trước gom, 231/280 box dư ở `conf=0,25` (và 194/239 ở `conf=0,35`) nằm ở `organic`, trong đó 97,8% có tâm nằm gọn bên trong GT hữu cơ — đó là lỗi phân mảnh mảnh vụn. Gom cụm cắt **97,9% box dư hữu cơ** (`194 → 4`), tăng Precision tổng **+33,22 pp**. Recall giảm khi chấm 1-đối-1 theo từng box riêng lẻ là hệ quả tất yếu khi nhiều GT nhỏ được gom thành 1 khung đống rác — đây là đánh đổi chủ đích hướng về UX *"1 thẻ cho 1 đống rác"* thay vì 50 thẻ chồng lên nhau.*
- **Phân xử chồng lấn khác lớp (`dedupe_cross_class_overlaps`):** hai box khác lớp chồng khít `IoU ≥ 0,70` (vd. ly nhựa bị đoán cả `glass` lẫn `plastic`) → gọi CLIP `arbitrate_classes` trên khung hợp nhất để giữ đúng 1 lớp.
- **Lưu ý trung thực trên `kaggle_bbox384` (5 lớp, không có GT `textile`):** `v8` có `mAP50 = 81,81%`, `mAP50–95 = 56,15%` (nhỉnh thấp hơn nhẹ so với `v7` `83,87% / 57,21%` trên mẫu nhỏ 125 ảnh này, nên không nói `v8` thắng `v7` trên mọi tập).

### 6. Phân tích 3 cụm lỗi của riêng `YOLO26s v8` trên 8.408 ảnh ngoài miền
| Lớp GT | N | Detect% | Recall | Precision | F1 | Lỗi nổi bật (cầu nối sang Stage 2 CLIP) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `plastic` | 1.945 | 94,70% | 54,96% | 74,76% | 63,35% | Nhầm sang `paper` (355), `metal` (173), `glass` (129); trên `ak_rw` Recall chỉ 38,55% |
| `paper` | 1.814 | 95,59% | **88,15%** | 70,97% | 78,63% | Tốt nhất về Recall |
| `metal` | 949 | 97,15% | 85,77% | 68,87% | 76,40% | Ổn định |
| `glass` | 1.450 | 97,03% | 82,62% | **81,44%** | **82,03%** | F1 cao nhất; yếu trên `RealWaste` (34,00%) |
| `organic` | 1.200 | 64,08% | 39,33% | 81,24% | 53,00% | **431 ảnh `MISS`** (tập trung ở nền bê tông `RealWaste`, Recall 0,40%) |
| `textile` | 1.050 | 84,76% | 42,00% | 68,16% | 51,97% | Nhầm sang `paper` (135), `plastic` (88), `glass` (86), `MISS` (160) — do 1 nguồn train |

---

## E. Tầng 2 (~40% trọng tâm) — CLIP ViT-B-32, 3 nhánh quyết định & Grid Search

### 1. Mã hóa ảnh & nguyên mẫu văn bản
- **Backbone:** `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`), chạy zero-shot trên CPU, cache ma trận văn bản $T \in \mathbb{R}^{77 \times D}$ theo mã băm SHA-256 trên đĩa (`outputs/.clip_text_cache_*.pt`).
- **77 prototypes trong `clip_catalog.json`:** `37` món tự động (6 lớp YOLO: `plastic` 9, `paper` 8, `organic` 7, `metal` 5, `textile` 5, `glass` 3) + `29` món OOD gợi ý + `6` neo chung (`_generic_*`) + `5` neo phi-rác (`_non_waste_*`).
- **Prompt ensemble:** mẫu `"a photo of {text}"`, chuẩn hóa $L_2$ từng prompt rồi lấy trung bình chuẩn hóa.
- **Dual-Scale Letterbox (`pad_to_square`):** đệm vuông bằng trung vị RGB viền ngoài để không làm méo chai cao/mảnh; cắt **2 tỷ lệ** (`pad = 0,06` chặt & `0,24` rộng lấy bối cảnh), gom toàn bộ $2N$ ảnh vào 1 batch forward pass rồi trộn:
  $$\hat{\mathbf{f}}_i = \text{norm}\!\left(0,65\,\hat{\mathbf{v}}_{i,\text{tight}} + 0,35\,\hat{\mathbf{v}}_{i,\text{ctx}}\right), \qquad s_m = \hat{\mathbf{f}}_i^\top \hat{\mathbf{t}}_m$$

### 2. Chi tiết 3 nhánh logic quyết định
1. **Bước 2A — Support-Only + Hierarchical Stream (`τ = 65`):**
   - Softmax với nhiệt độ `τ = 65` **chỉ trong tập món thuộc lớp YOLO** (vì cosine của `ViT-B-32` nằm hẹp trong `[0,15; 0,35]`, cần nhân `65` để kéo dãn xác suất).
   - **Hierarchical Stream:** cộng dồn xác suất theo `stream_id` trước khi chọn món đứng đầu (tránh lỗi 5 món tái chế "chia phiếu" thua 1 món `residual` như `tissue`).
   - Chốt **`matched`** (đóng cổng `UNKNOWN`, không override) khi: `top1_raw ≥ min_raw` (**`0,25`**; riêng **`textile = 0,24`**) **VÀ** `top1_raw ≥ generic_sim`.
2. **Bước 2B — Unknown-Gated Cross-Class Override (`6cls_only`):**
   - Chỉ kích hoạt khi Bước 2A trượt (rơi vào cổng `UNKNOWN`). Tìm món mạnh nhất thuộc **5 lớp YOLO còn lại** (tuyệt đối loại trừ 29 món OOD).
   - Chỉ tự sửa nhóm khi **vượt đủ 5 chốt an toàn:**
     1. $s_{k^*} \ge \mathbf{0,28}$ (độ giống tuyệt đối lớp đích mạnh)
     2. $s_{k^*} - s_{\text{in,max}} \ge \mathbf{0,08}$ (áp đảo rõ lớp YOLO — bỏ chốt này `U` nhảy từ `1 → 32`!)
     3. $s_{k^*} \ge s_{\text{generic}}(c(k^*))$ (thắng neo chung của chính lớp đích)
     4. $s_{k^*} \ge s_{\text{nw,max}} + \mathbf{0,02}$ (thắng rõ neo nền/bàn tay/khuôn mặt)
     5. $\text{conf}_{\text{yolo}} \le \mathbf{0,85}$ (không đè ca YOLO quá tự tin — giữ `OOD Block` cao hơn `+4,63%`)
   - **Chốt kép ở `backend/main.py`:** xác minh lại `category_id ∈ YOLO_SIX_CLASSES`; mọi yêu cầu override sang OOD đều bị chặn cứng về `unknown_object`.
3. **Bước 2C — Fallback `UNKNOWN` trung tính & gợi ý OOD 1 chạm (`cross_class_hint`):**
   - Trượt bất kỳ chốt nào → trả `match_status = "unknown_object"`, `stream_id = "unknown"` (**`CHƯA XÁC ĐỊNH · CẦN KIỂM TRA`**, màu `#64748b`, priority `4`).
   - Quét toàn bộ 66 món KB ngoài lớp YOLO (gồm cả 29 OOD); phát gợi ý 1 chạm khi: $s_{h^*} \ge \mathbf{0,26}$, $s_{h^*} \ge \max(s_{j^*}, s_{\text{in,max}}) + \mathbf{0,08}$, $s_{h^*} \ge s_{\text{nw,max}} + \mathbf{0,02}$ và $s_{h^*} \ge s_{\text{generic}}(c(h^*))$.

### 3. Grid Search `dev` (50%) & lý do chọn Phương án 1
- Chạy vector hóa trên nửa **`dev` (50%)**: **1.380 tổ hợp hợp lệ** cho Stage 2A/2B (`202 điểm biên Pareto`, 1,85s) + **28 tổ hợp** cho Stage 2C.
- **Kết quả chính:**
  - Bộ 5 ngưỡng Stage 2A/2B hiện hành (`0,25 / tx=0,24 / T=0,28 / M=0,08 / Y=0,85`) nằm đúng "điểm khuỷu tay" Pareto (`textile=0,24` giảm `In-UNK` −0,90 pp miễn phí; từ `Y=0,90 → 0,95` có "vách đá OOD" làm `OOD Block` tụt `85,19% → 81,98%`).
  - Hiệu chỉnh **Stage 2C từ `0,29/0,04 → 0,26/0,08`** (đồng bộ biên `0,08` với Stage 2B) cải thiện 2 chiều trên `held_out`: **`1-Tap Hint Recall` tăng `22,99% → 32,54%` (+9,55 pp)**, đồng thời **`False Hazard Hint` giảm `1,32% → 0,87%` (−34%)** mà không làm đổi bất kỳ chỉ số nào của Stage 2A/2B.

---

## F. Tầng 3 & Tầng 4 — Knowledge Base xác định, Groq Chat, RSS & Frontend

### 1. Cơ sở tri thức xác định (201 món / 16 nhóm / 9 luồng + `unknown`)
- Kiểm định chéo fail-fast lúc khởi động giữa `recommendation_kb.json`, `response_catalog_v21.json` (`schema_version == "2.1"`) và `taxonomy.json`.
- **Nguyên tắc vàng:** *tách biệt quyết định và diễn đạt*. Hệ luật xác định `recommend()` quyết định luồng theo thứ tự: `default_stream` → `REUSE_ELIGIBLE` → `contamination` → rủi ro đặc thù (`battery_state`, `hot`, `pressure`, `bulb_type`, `chemical_state`, `coating`, `sharp`) → khóa an toàn cố định (`hazardous`, `medical`, `sharps`).
- **Mặc định thận trọng (`conservative_default_answers()`):** bình xịt giả định **còn áp suất**, tàn thuốc giả định **chưa nguội**, pin/bóng đèn/thủy tinh mặc định **`unknown`** → hiển thị Quick Action Card ngay (0 cú bấm) mà không giả định an toàn bừa từ ảnh 2D.
- **Tách riêng `unknown_object` và `coarse_only`:** AI từ chối → `stream_id = "unknown"` (màu xám trung tính, priority `4`, không mặc định tái chế); người dùng chủ động chọn nhóm thủ công → `coarse_only` (áp dụng `CATEGORY_DEFAULT_STREAM`).
- **Thứ tự ưu tiên hiển thị (`priority 1 → 7`):** `hazardous/medical` (1) → `sharps` (2) → `ewaste` (3) → `special_collection/unknown` (4) → `organic` (5) → `recyclable/reuse` (6) → `residual` (7).

### 2. Trợ lý AI bám sát KB, bản tin RSS & Frontend
- **Groq Chat (`backend/chat.py`):** model `openai/gpt-oss-20b`, `temperature=0,25`, `max_tokens=500`, ngân sách prompt `3.500` ký tự, lịch sử tối đa `8` lượt. Có **2 lớp ngắt an toàn** trả thẳng từ KB trước khi gọi LLM: (i) `safety_override == True`, (ii) từ khóa khẩn cấp (*pin phồng, bốc khói, kim tiêm, hóa chất, đang cháy*). Thiếu `GROQ_API_KEY` → chạy thuần KB.
- **Bản tin RSS (`backend/environment_news.py`):** whitelist 14 báo uy tín, giới hạn `2 MB`, cache JSON `24h`, tối đa `25` bài.
- **Frontend React/TypeScript/Vite:** `AbortController` + `requestVersion` chống *race condition*, hỗ trợ dán `Ctrl+V`, khoanh vùng `≥ 16×16` px, hiển thị truy vết rõ `YOLO gợi ý: X (X) → CLIP tự sửa sang: Y (Y)` ở [ScanStudio.tsx](../frontend/src/components/ScanStudio.tsx), tự ẩn thanh `cross_class_hint` sau khi bấm chọn ở [ActionCard.tsx](../frontend/src/components/ActionCard.tsx).

---

## G. Từ điển tra cứu nhanh toàn bộ con số

### 1. Bảng ngưỡng cấu hình (Tăng/giảm thì chuyện gì xảy ra?)
| Tham số | Giá trị | Tăng lên thì... | Giảm xuống thì... |
| :--- | :---: | :--- | :--- |
| `STATIC_CONFIDENCE` | `0,35` | Ít box dư hơn nhưng bỏ sót nhiều hơn | Bắt nhiều vật hơn nhưng rác hữu cơ phân mảnh nặng |
| `RECOVERY_CONFIDENCE` | `0,15` (max=3) | Hẹp dải cứu hộ, bớt cứu nhầm | Dễ kéo nhiễu nền vào (nhất là `RealWaste`) |
| `CATEGORY_MIN_RAW` | `0,25` (`tx=0,24`) | Chặn OOD mạnh hơn nhưng tăng `In-UNK` | Phủ rác thường cao hơn nhưng lọt OOD nhiều hơn |
| `OVERRIDE_MIN_RAW` ($T$) | `0,28` | Sửa cực chắc nhưng ít ca được sửa | Sửa nhiều hơn nhưng tăng `Hurt` và `w2w` |
| `OVERRIDE_MARGIN` ($M$) | `0,08` | Cắt `Hurt` về 0 (`M=0,10`→`0`), giảm sửa đúng | Sửa liều hơn (`M=0,00`→`Hurt=32`!) |
| `OVERRIDE_NW_MARGIN` | `+0,02` | Chặt hơn với nền/bàn tay/mặt | Dễ đè vào ảnh không phải rác |
| `OVERRIDE_MAX_YOLO_CONF` ($Y$) | `0,85` | Sửa thêm nhiều ca (`Y=1,0`→`+137`), giảm `OOD Block` (`−4,63%`) | Cực bảo thủ, ít sửa hơn, `OOD Block` tăng nhẹ |
| `CROSS_HINT_MIN_RAW` | `0,26` | Giảm báo nhầm nhưng mất nhiều gợi ý OOD | Tăng Hint Recall nhưng kích hoạt gợi ý nhiều hơn |
| `CROSS_HINT_MARGIN` | `0,08` | Gợi ý chắc chắn hơn, giảm `False Hazard Hint` | Gợi ý nhiều hơn nhưng dễ báo nguy hại giả |

### 2. Bảng số liệu thực nghiệm "chuẩn bảo vệ" (có đầy đủ mẫu số!)
| Chỉ số | Giá trị chuẩn | Mẫu số / Ghi chú quan trọng |
| :--- | :---: | :--- |
| `YOLO26s v8` val nội bộ (`model.val()`) | **78,47% mAP@0.5 / 60,60% mAP@0.5:0.95** | `1.745` ảnh / `8.548` objects (log ep.108: `78,63% / 60,66%`) |
| `merge_organic_clusters` (125 ảnh, `conf=0,35`) | P: `41,13% → 74,35%`, R: `81,46% → 69,27%` | Hữu cơ `extra`: `194 → 4` (−97,9%) |
| 6-Class Acc (4 nguồn ngoài tập train) | Macro: **`67,31% → 70,73%`** / Micro: **`66,52% → 70,24%`** | `5.593 → 5.906 / 8.408` ảnh (cộng ròng +313) |
| Phân rã 8.408 ảnh In-Domain (Prod, trước Recovery) | `844` MISS + `3.007` UNK + `4.557` matched | `4.201/4.557` matched đúng lớp (**92,19%**) |
| Độ phủ thực tế (Matched Coverage) | **`60,25%`** (phát hiện) / **`54,20%`** (toàn bộ ảnh) | `4.557/7.564` và `4.557/8.408` |
| Vừa khớp món vừa đúng lớp (toàn bộ ảnh) | **`49,96%`** | `4.201/8.408` |
| Override trong miền (Prod vs `held_out`) | **`314 : 1` (`13 w2w`)** / `held_out`: **`144 : 0` (`6 w2w`)** | `314/328 = 95,73%` (tách riêng `29` override trên OOD) |
| Sensitivity loại 59 mẫu trùng `dev` khỏi `held_out` | Acc `69,92% → 69,67%`, OOD Blk `85,53% → 85,46%` | `143 : 0` (kết luận không hề bị sụp!) |
| `OOD Block` / `Safe-OOD` (từ chối hoặc đúng luồng) | **`85,86%`** / **`87,36%`** | `686/799` và `(686+12)/799` (`55/799` rơi về `recyclable`) |
| `aerosol_cans` (100 ảnh bình xịt) | `7` MISS / `60` UNK / `4` special / **`29` recyclable** | `19/29` ca recyclable có `aerosol_can` đứng #1 toàn catalog |
| `1-Tap Hint Recall` (OOD có nhãn món) | **`32,74%`** (phát hiện) / **`31,30%`** (cả MISS) | `221/675` và `221/706` (`battery 18,15%`, `ak_rw 36,56%`, `vn 50,76%`) |
| **Tỷ lệ kích hoạt gợi ý trong miền** *(không gọi False Hint!)* | **`5,80%`** | `439/7.564`: `74` đúng mã món, `43` sai, `322` thiếu nhãn món |
| `False Hazard Hint` (trong miền) | **`0,91%`** | `69/7.564` gợi ý gắn cờ nguy hại nhầm |
| Đối chứng `Soft-Prior` cùng mức OOD ~85% (`held_out`) | Prod: Cov `59,35%`, `0` sửa hỏng / SP: Cov `49,22%`, `52` sửa hỏng | SP có đúng lớp khi matched cao hơn 2 pp (`93,30%` vs `91,29%`) |
| Độ trễ CPU local (1 ảnh, `device=cpu`) | Từng tầng: `~465 ms` / API thật 125 ảnh: **med `483,53 ms`, P95 `746,33 ms`** | Stage 1 `215,20 ms`, Stage 2 `250,28 ms` (1 crop) |
| Kiểm thử tự động lõi | **`372/372 PASS`** | `346 pytest` + `26 vitest` + `tsc -b && vite build` |

---

## H. Kịch bản thuyết trình 10 phút & Demo live 5 bước

### 1. Phân bổ 10 phút thuyết trình
- **Phút 0–1 (Vấn đề & mục tiêu):** Nêu 3 điểm mù của phân loại 6 lớp thô → giới thiệu phễu `6 → 37 (+29) → 201` chạy 100% cục bộ CPU.
- **Phút 1–2 (Kiến trúc tổng thể):** Chiếu sơ đồ 4 tầng (Tầng 0 → YOLO → CLIP 3 nhánh → Deterministic KB).
- **Phút 2–5 (~60% trọng tâm — Stage 1 YOLO26s):** Dữ liệu `multiclass_final_v8` (18.332 ảnh, 2 đặc điểm `organic` dày & `textile` đơn nguồn) → YOLO26s bỏ DFL dùng hồi quy L1 → kết quả `val` nội bộ (`78,47% / 60,60%`) → lý do loại `v9` → hậu xử lý `merge_organic_clusters` (cắt 97,9% box dư) → ma trận nhầm lẫn `6×7` trên 8.408 ảnh.
- **Phút 5–8 (~40% trọng tâm — Stage 2 CLIP & Thực nghiệm):** Dual-Scale + Hierarchical Stream (`τ=65`) → 3 nhánh (`MATCHED` / 5 chốt `6cls_only` / `UNKNOWN` trung tính + gợi ý 1 chạm) → `314:1` (`144:0 held_out`), `85,86% OOD Block`, đối chứng `Soft-Prior` công bằng → Grid Search `dev` (50%) tối ưu Stage 2C.
- **Phút 8–9,5 (Demo live):** Chạy 5 bước dưới đây.
- **Phút 9,5–10 (Hạn chế trung thực & hướng phát triển):** Tự nêu trước 2 hạn chế lớn (domain shift `textile`/`organic`, chưa có hazard veto nhánh `matched` với bình xịt) + kế hoạch `MobileCLIP-S2` & mở test nội bộ 1.769 ảnh.

### 2. Kịch bản Demo live 5 bước
1. **Ảnh nhiều vật thể (`mixed`):** Cho thấy YOLO khoanh box + CLIP tách rõ từng món + Action Card đổi luồng tương ứng.
2. **Bấm `quick_chips`:** Chọn *"Dính dầu mỡ"* trên hộp/giấy → chứng minh luật xác định KB đổi luồng tức thì mà không gọi LLM.
3. **Ca `UNKNOWN` / OOD (hộp sữa hoặc pin):** Chỉ ra huy hiệu xám **`CHƯA XÁC ĐỊNH · CẦN KIỂM TRA`** (không mặc định `TÁI CHẾ`) + bấm nút gợi ý 1 chạm → thẻ cập nhật đúng luồng và thanh gợi ý tự ẩn.
4. **Tính năng `Khoanh vật thể bị bỏ sót` / `Ctrl+V`:** Kéo 1 khung `≥ 16×16` px hoặc dán ảnh từ clipboard để chứng minh luồng tương tác thực tế.
5. **Trợ lý AI bám sát KB (nhập *"pin phồng"*):** Chứng minh lớp ngắt khẩn cấp trả thẳng hướng dẫn an toàn cố định từ KB.

*Kế hoạch B dự phòng:* Luôn quay sẵn 1 video ngắn 90 giây chạy trọn 5 bước trên `http://localhost:5176` và mở sẵn các tab ảnh kết quả phòng trường hợp mạng yếu hoặc máy chiếu lag.

---

## I. Ngân hàng 20 câu hỏi phản biện khó nhất & cách trả lời ghi điểm

### Nhóm 1 — Dữ liệu & Stage 1 `YOLO26s`
1. **YOLO26s khác YOLOv8/v11 điểm gì ở hàm loss và kiến trúc head?**
   - *Trả lời:* Trên chính checkpoint `outputs/best.pt`, `reg_max = 1` và `dfl = Identity()` — YOLO26 đã loại bỏ Distribution Focal Loss (DFL) và chuyển sang hồi quy khoảng cách **L1** kết hợp IoU loss và classification loss, giúp head nhẹ hơn (9,47M tham số, 20,8 GFLOPs sau fuse) và tối ưu suy luận.
2. **Tại sao không huấn luyện YOLO thẳng lên 201 lớp?**
   - *Trả lời:* Chi phí gán nhãn bbox 201 lớp cực lớn, mất cân bằng dữ liệu nặng (nhiều món chỉ vài ảnh) và làm loãng xác suất. Phễu `6 → 37 (+29) → 201` giúp YOLO định vị ổn định, CLIP thêm/bớt món bằng JSON zero-shot không cần train lại, còn KB giữ trọn tri thức 201 món.
3. **Tại sao `textile` trên `val` nội bộ mAP@0.5 tới 97,12% mà ngoài miền Recall theo ảnh chỉ 42%?**
   - *Trả lời:* Vì `textile` trong dataset chỉ lấy từ **1 nguồn duy nhất** (`mrs_trash_detection_textile_only`, 722 ảnh train) nên gặp *domain shift* mạnh khi ra ảnh khác góc/nền. (Lưu ý không lấy 97,12% − 42% vì khác đơn vị box-level AP50 vs image-level Recall; Recall theo box trên `val` là 93,64%).
4. **Sao `organic` mAP@0.5 là 68,63% mà mAP@0.5:0.95 rơi xuống 39,02%?**
   - *Trả lời:* Vì rác hữu cơ là mảnh vụn xếp chồng (`4.830` objects trên chỉ `228` ảnh `val`, trung bình ~21 box/ảnh), biên không sắc nét nên dễ khớp ở `IoU=0,50` nhưng khó giữ khít ở `IoU ≥ 0,75`.
5. **Gom cụm `merge_organic_clusters` làm tụt Recall 81,46% → 69,27%, vậy có đang làm mất rác không?**
   - *Trả lời:* Không. Khi chấm 1-đối-1 theo từng mảnh nhỏ (`IoU ≥ 0,50`), gộp 5 mảnh sát nhau thành 1 đống khiến 4 mảnh kia bị tính là sót dù vẫn nằm trong khung. Đổi lại, box dư hữu cơ giảm từ **`194 → 4` (−97,9%)** và Precision tổng tăng **`41,13% → 74,35%`**.
6. **Tại sao loại `YOLO26s v9` khi điểm trên `RealWaste` lên tới 93,73%?**
   - *Trả lời:* Vì hiện tượng quên nghiêm trọng (*catastrophic forgetting*): fine-tune trên dữ liệu nhỏ làm `keremberke test` (đa vật thể gốc) sụp `−11,87 pp` mAP@0.5 và `textile` trên `alistairking` sụp `31,5% → 3,0%`. Đồ án ưu tiên tổng quát hóa đa vật thể nên giữ `v8`.
7. **Tại sao chưa mở tập test nội bộ `1.769` ảnh?**
   - *Trả lời:* Để giữ nguyên tắc kỷ luật thí nghiệm: chưa mở khi vẫn đang tinh chỉnh hệ thống/báo cáo; chỉ mở một lần duy nhất sau khi khóa cứng toàn bộ mô hình và siêu tham số.

### Nhóm 2 — Stage 2 `CLIP ViT-B-32` & 3 nhánh
8. **Tại sao chạy `CLIP ViT-B-32` thay vì fine-tune CNN hay gọi VLM đám mây?**
   - *Trả lời:* `CLIP` chạy 100% cục bộ trên CPU (~250 ms/crop), miễn phí, bảo vệ riêng tư ảnh, và linh hoạt cập nhật catalog 77 món qua JSON mà không phải thu thập ảnh train lại.
9. **Tại sao lại có con số `τ = 65` trong softmax?**
   - *Trả lời:* Đặc trưng cosine của `ViT-B-32` trên ảnh rác chụm trong dải hẹp `[0,15; 0,35]`; nếu không nhân nhiệt độ `τ = 65`, phân phối softmax sẽ gần như phẳng và *Hierarchical Stream* không phân biệt nổi luồng trội.
10. **Cổng `UNKNOWN` trong Stage 2B có làm yếu hệ thống không khi P7 (bỏ cổng) sửa thêm 23 ca?**
    - *Trả lời:* 23 ca trên 8.408 ảnh chỉ là **0,27%**, không làm đổi `OOD Block` (85,86%). Nhóm chủ động giữ cổng `UNKNOWN` theo triết lý 2 pha đơn giản (*đồng thuận trước — bất đồng mới kiểm chứng*), không để CLIP zero-shot đè kết quả khi hai tầng đã đồng thuận.
11. **Tại sao không cho phép CLIP tự động sửa sang luôn 29 lớp OOD (`6cls_plus_ood`)?**
    - *Trả lời:* Thực nghiệm Bảng 4.10 chứng minh `6cls_plus_ood` làm phát sinh **2,21% báo động OOD giả trên rác thường**, `Hurt` vọt từ `1 → 54`, `w2w` từ `13 → 145`, và `OOD Block` tụt xuống `54,07%`. Thiết kế `6cls_only` an toàn hơn hẳn.
12. **Lỗ hổng lớn nhất hiện tại của nhánh `matched` là gì? (Câu hỏi bình xịt!)**
    - *Trả lời:* Trên `100` ảnh bình xịt (`aerosol_cans`), hệ thống chặn `60` vào `UNKNOWN`, `7` MISS, `4` vào `special_collection`, nhưng vẫn lọt **`29` ca vào `recyclable`** (trong đó `19` ca CLIP thực ra đã xếp `aerosol_can` cao nhất catalog, nhưng Bước 2A đã chốt sớm trong lớp YOLO). Đây là hạn chế đã ghi rõ ở Chương 5, hướng xử lý là bổ sung *hazard veto* có kiểm tra trade-off với `aluminum_can`.

### Nhóm 3 — Công bằng Eval, Grid Search & Thống kê
13. **Con số `314 : 1` (95,73%) có đang "tô hồng" độ chính xác toàn hệ thống không?**
    - *Trả lời:* `95,73%` là **độ chính xác riêng của 328 lần tự đổi lớp trong miền** (tách riêng 29 ca đổi lớp trên OOD). Trên toàn bộ 8.408 ảnh: độ phủ là **`54,20%`**, đúng lớp khi đã khớp là **`92,19%`** (`4.201/4.557`), vừa khớp vừa đúng lớp trên toàn ảnh là **`49,96%`**, và accuracy 6 lớp trung bình 4 nguồn là **`70,73%`**.
14. **Sao `In-Domain Unknown` tới 39,75% (trên ảnh phát hiện)?**
    - *Trả lời:* Đây là đánh đổi có kiểm soát theo nguyên tắc *Precision-First*: nếu hạ `min_raw` từ `0,25 → 0,22` để kéo `In-UNK` xuống `28%`, `OOD Block` sẽ tụt từ `86% → 76%`. Trên UI, `UNKNOWN` không phải "chết", mà mở ngay Top-3 + gợi ý 1 chạm + tra cứu 201 món.
15. **Nếu so công bằng với `Soft-Prior` ở cùng mức chặn OOD ~85% thì Production có thắng không?**
    - *Trả lời:* Có, ở 2 tiêu chí trọng yếu nhất: trên `held_out`, khi hiệu chỉnh `Soft-Prior` lên ngưỡng `0,284` (`tx=0,274`) cho cùng mức chặn OOD (~85%), **Production có độ phủ cao hơn +10,13 pp** (`59,35%` vs `49,22%`, tức trả lời thêm 384 ảnh) và **`0` ca sửa hỏng** so với **`52`** ca sửa hỏng của `Soft-Prior`. (Thừa nhận thẳng `Soft-Prior` có đúng lớp khi matched cao hơn 2 pp: `93,30%` vs `91,29%` và ít đưa bình xịt vào tái chế hơn: `6/45` vs `14/45`).
16. **Nghe nói `held_out` chưa hoàn toàn độc lập vì có 58 nhóm ảnh trùng điểm và `vn_test` từng chỉnh catalog?**
    - *Trả lời:* Đúng, do 2 bộ Kaggle công khai (`mostafaabla` và `vn-trash`) bị chồng ảnh nhau, và `vn_test` từng dùng khi thiết kế catalog trước v2. Tuy nhiên kiểm tra độ nhạy bằng cách loại sạch 59 mẫu trùng khỏi `held_out` cho thấy kết quả gần như không đổi: Accuracy **`69,92% → 69,67%`**, OOD Block **`85,53% → 85,46%`**, sửa **`143 : 0`**. Nhóm gọi trung thực là *"4 nguồn ngoài tập train YOLO dùng để phát triển và kiểm chứng phân tầng"* chứ không tuyên bố là tập test mù tuyệt đối.
17. **Chỉ số `5,80%` trên ảnh trong miền có phải là báo sai gợi ý hết 439 ca không?**
    - *Trả lời:* Không — đó là **tỷ lệ kích hoạt gợi ý** (`439/7.564`). Trong 439 ca có **`74` gợi ý ĐÚNG mã món**, `43` sai, và `322` ảnh thiếu nhãn món để đối chiếu. Con số đo báo động nguy hại giả thực sự cần theo dõi là **`False Hazard Hint = 0,91%` (`69/7.564`)**.

### Nhóm 4 — Kỹ thuật phần mềm & An toàn
18. **Tại sao phải dùng KB xác định thay vì để thẳng LLM trả lời cách bỏ rác?**
    - *Trả lời:* Với pin phồng, kim tiêm, hóa chất, bình xịt, chỉ 1 câu ảo giác của LLM cũng có thể gây nguy hiểm. KB xác định đảm bảo kết quả nhất quán, kiểm thử tự động được (372/372 PASS), và LLM chỉ làm nhiệm vụ diễn đạt lại kèm 2 lớp ngắt khẩn cấp.
19. **Nếu 10 người dùng upload ảnh cùng lúc trên laptop CPU thì sao?**
    - *Trả lời:* `BoundedSemaphore(2)` chỉ cho tối đa 2 ảnh vào luồng suy luận; 8 request còn lại nhận ngay `HTTP 503` kèm `Retry-After: 2` thay vì tranh chấp RAM/CPU làm treo máy.
20. **Kiến trúc hiện tại còn điểm tích hợp nhỏ nào nhóm sẽ hoàn thiện ngay sau đồ án?**
    - *Trả lời:* (i) Đồng bộ trạng thái `UNKNOWN` sang `summary`/`advice` ở backend và `active`/lịch sử ở frontend (tránh trường hợp 2 nhựa + 1 UNKNOWN nghi nhựa vẫn đếm thành 3 nhựa); (ii) bổ sung `open-clip-torch` vào `requirements-production.txt` và kiểm tra CLIP ở `/api/v1/ready` khi đóng gói Docker; (iii) thống nhất `class_id` với `category_id` khi override; và (iv) dọn 1 test contract cũ của `/health` trong `tests/test_multiclass_architecture.py`.

---

## J. Checklist chốt trước giờ bảo vệ

### Phần HỆ THỐNG & DEMO — Đã sẵn sàng
- [x] Pipeline lõi `YOLO26s v8` + `CLIP ViT-B-32` + `KB 201 món` hoạt động trơn tru trên CPU local (`~484 ms` median API thật).
- [x] UI [ScanStudio.tsx](../frontend/src/components/ScanStudio.tsx) và [ActionCard.tsx](../frontend/src/components/ActionCard.tsx) đã đồng bộ copy `Unknown-Gated`, hiển thị đúng nhãn gốc/đích khi override, tự ẩn thanh `cross_class_hint` sau khi bấm chọn.
- [x] Kiểm thử tự động lõi: **`346/346 pytest` + `26/26 vitest` = `372/372 PASS`**, `tsc -b && vite build` sạch lỗi.
- [x] Checkpoint `best.pt` khớp SHA-256 `model_manifest.json`.
- [ ] Trước giờ G: chuẩn bị sẵn 3 ảnh demo chắc ăn (1 ảnh đa vật thể, 1 ảnh pin/hộp sữa OOD, 1 ảnh khó để test `UNKNOWN`/khoanh vùng) + video quay dự phòng 90s.

### Phần BÁO CÁO PDF — Các mục BẮT BUỘC sửa lên bản `v7` trước khi in nộp
- [ ] **Sửa bìa & trình bày PDF:** kéo ngày tháng về gọn trang 1, thêm logo HUST + MSSV + GVHD + mã học phần/lớp, ảnh chụp giao diện thật.
- [ ] **Sửa tràn bảng & header:** sửa tràn Bảng 4.5 / 4.12 / 4.13, tách Bảng 4.10 (16 cột → 2 bảng), rút gọn header Chương 4, cho ngắt dòng URL Phụ lục B, đặt `\caption`/`\label` đúng chuẩn `longtable`.
- [ ] **Sửa lỗi học thuật:** sửa công thức `YOLO26s` (**bỏ DFL → hồi quy L1 + IoU + cls**), bỏ phép trừ sai đơn vị `97,12% - 42,00%`, đổi tên `False Hint` → `In-Domain Hint Trigger Rate`, bổ sung mẫu số `54,20% / 92,19% / 49,96%`, thêm bảng đối chứng `Soft-Prior` hiệu chỉnh cùng mức OOD và bảng trước/sau gom cụm `organic` (125 ảnh), hạ giọng tuyên bố `held_out` kèm kiểm tra độ nhạy loại 59 mẫu trùng, cập nhật số test `371 → 372`.
- [ ] *(Khuyến nghị nếu còn 15 phút):* đồng bộ `UNKNOWN` trong `summary`/`advice`/`history` và thêm `open-clip-torch` vào `requirements-production.txt`.
