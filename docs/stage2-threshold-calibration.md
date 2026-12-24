# Giải thích & Hiệu chỉnh Các Ngưỡng Quyết Định Stage 2 CLIP ("Các Núm Vặn")

> **Cấu hình Production chốt (Phương án 1):** `CLIP ViT-B-32 (laion2b_s34b_b79k)` · Stage 2A `min_raw = 0.25` (`textile = 0.24`) · Stage 2B `T = 0.28`, `M = 0.08`, `NW = +0.02`, `Y_cap = 0.85`, chốt neo `_generic_*` · **Stage 2C (cập nhật qua Grid Search trên `dev` 50%):** `CROSS_HINT_MIN_RAW = 0.26`, `CROSS_HINT_MARGIN = 0.08`, `CROSS_HINT_NW_MARGIN = 0.02`.

Tài liệu này giải thích vai trò, cơ chế đánh đổi, kết quả Grid Search chống rò rỉ dữ liệu (`dev` 50% → khóa tham số → kiểm chứng độc lập trên `held_out` 50%) và lý do chọn từng ngưỡng quyết định trong [backend/clip_classifier.py](../backend/clip_classifier.py).

---

## 1. Phân biệt "Ngưỡng quyết định cần hiệu chỉnh" vs "Hằng số kỹ thuật cố định"

### Luồng quyết định 3 nhánh (`Stage 2A → 2B → 2C`)

```text
Vật thể từ Stage 1 (YOLO26s v8: yolo_cls, yolo_conf)
  │
  ▼ Stage 2A — Kiểm chứng cùng lớp (Support-Only + Hierarchical Stream, τ = 65)
  │  Đạt: top1_raw ≥ min_raw(yolo_cls) VÀ ≥ generic_sim(yolo_cls)
  │   ├─ CÓ    → MATCHED (giữ nguyên lớp YOLO, không override)
  │   └─ KHÔNG → mở cổng UNKNOWN → chuyển sang Stage 2B
  │
  ▼ Stage 2B — Cổng sửa nhãn chéo 6 lớp (6cls_only, 5 chốt an toàn)
  │  Đạt đồng thời: other_raw ≥ T (0.28), (other_raw − best_in_cat) ≥ M (0.08),
  │                 other_raw ≥ generic_sim(new_cat), other_raw ≥ max_nw + 0.02,
  │                 yolo_conf ≤ Y_cap (0.85)
  │   ├─ CÓ    → OVERRIDE (tự sửa sang lớp đích trong 6 lớp YOLO)
  │   └─ KHÔNG → giữ trạng thái trung tính UNKNOWN (stream_id = "unknown") → Stage 2C
  │
  ▼ Stage 2C — Gợi ý OOD 1 chạm (cross_class_hint, không tự đổi nhãn)
     Đạt: oo_raw ≥ T_hint (0.26), oo_raw ≥ max(top1_raw, best_in_cat) + M_hint (0.08),
          oo_raw ≥ max_nw + 0.02, oo_raw ≥ generic_sim(oo_cat)
      ├─ CÓ    → Hiện nút gợi ý 1 chạm (nền đỏ nếu hazardous)
      └─ KHÔNG → Chỉ hiển thị thẻ CHƯA XÁC ĐỊNH + top-3 cùng nhóm
```

### Nhóm hằng số nào ĐƯỢC đưa vào Grid Search, nhóm nào KHÔNG?

| Nhóm | Hằng số | Đưa vào Grid Search? | Lý do |
|---|---|---|---|
| **Ngưỡng quyết định Stage 2A** | `CATEGORY_MIN_RAW = 0.25`, ngoại lệ `textile = 0.24` (`tx-0.01`) | **CÓ** | Quyết định trực tiếp tỷ lệ `In-Domain Unknown` và `OOD Block`. |
| **Ngưỡng quyết định Stage 2B** | `OVERRIDE_MIN_RAW = 0.28`, `OVERRIDE_MARGIN = 0.08`, `OVERRIDE_MAX_YOLO_CONF = 0.85` | **CÓ** | Quyết định trực tiếp `Helped : Hurt`, `w2w` và lượng ảnh OOD có thể vượt cửa 2. |
| **Ngưỡng quyết định Stage 2C** | `CROSS_HINT_MIN_RAW = 0.26`, `CROSS_HINT_MARGIN = 0.08` | **CÓ (lưới phụ riêng)** | Độc lập với 2A/2B (chỉ chạy trên ca giữ `UNKNOWN`); quyết định `OOD Hint Recall` vs `False Hazard Hint`. |
| **Chốt phòng vệ ảnh phi-rác** | `_generic_*`, `OVERRIDE_NW_MARGIN = +0.02`, `CROSS_HINT_NW_MARGIN = +0.02` | **Không** | Bảo vệ ảnh thực địa có bàn tay, khuôn mặt, nền phòng — trên 4 bộ ảnh rác chuẩn không tạo khác biệt (`P5/P6`). |
| **Hằng số kỹ thuật / hình học** | `imgsz=640`, `STATIC_CONF=0.35`, `RECOVERY_CONF=0.15`, Dual-Scale `0.06/0.24` & `0.65/0.35`, `τ=65.0`, `IoU=0.15/0.70` | **Không** | *Design priors* cố định theo kiến trúc; quét chung làm loãng không gian tìm kiếm và dễ *overfit*. |

---

## 2. Giao thức Grid Search chống rò rỉ dữ liệu (`dev` 50% → `held_out` 50%)

Thực hiện qua [eval_v2_clean.ipynb](../ml/notebooks/eval_v2_clean.ipynb) trên `8.408` ảnh In-Domain (`mostafaabla` 3.000, `vn_test` 608, `ak_rw` 2.800, `RealWaste` 2.000) và `799` ảnh OOD phát hiện (`battery` 292, `vn_test` 197, `ak_rw` 186, `RealWaste` 124), chia phân tầng 50/50 theo `(dataset, folder)`:

1. **Quét lưới thô, bước đều (`0.01`, `0.02`, `0.05`) chỉ trên tập `dev` (50%):**
   - **Stage 2A/2B (`1.380` tổ hợp hợp lệ, ràng buộc tự nhiên `T ≥ min_raw`):**
     - `min_raw ∈ {0.22, 0.23, 0.24, 0.25, 0.26, 0.27}`
     - `textile_offset ∈ {False, True}` (`-0.01` riêng cho `textile`)
     - `T_other ∈ {0.26, 0.28, 0.30, 0.32}`
     - `M_margin ∈ {0.04, 0.06, 0.08, 0.10, 0.12}`
     - `Y_cap ∈ {0.75, 0.80, 0.85, 0.90, 0.95, 1.00}`
   - **Stage 2C (`28` tổ hợp):** `T_hint ∈ {0.26..0.32}` (bước `0.01`) × `M_hint ∈ {0.02, 0.04, 0.06, 0.08}`.
   - Engine vector hóa `float64` được kiểm tra đối khớp **100% bit-for-bit** với hàm `_run_spec` và **200/200 mẫu** đối đầu trực tiếp với `LocalCLIPRefiner.score_similarities()`. Thời gian quét trên `dev`: **`1.85s`**, tìm được **`202` điểm Pareto**.
2. **Khóa cứng cấu hình** chọn trên `dev` và **chấm đúng 1 lần trên `held_out` (50%)** kèm kiểm định McNemar bắt cặp.

---

## 3. Giải thích chi tiết từng "núm vặn" (Độ nhạy 1 chiều trên `dev` 50%)

Tất cả các dòng dưới đây được cắt từ đúng tâm Production `(0.25, tx=True, T=0.28, M=0.08, Y=0.85)` — chỉ xoay đúng **1 nút**, giữ nguyên 4 nút còn lại:

### 3.1. `CATEGORY_MIN_RAW = 0.25` (Cửa 1 — Ngưỡng chốt `MATCHED`)
- **Hạ thấp (`0.22–0.24`):** ít rác thường bị báo `UNKNOWN` hơn, nhưng vật ngoài hệ thống dễ lọt ngay ở cửa 1 (`OOD Block` tụt xuống `76–83%`) và độ chính xác gọi tên món (`AK Prec`) giảm xuống dưới `80%`.
- **Nâng cao (`0.26–0.27`):** `OOD Block` lên `88–89%` nhưng đẩy **`43.0–48.5%` rác thường** vào `UNKNOWN` (cứ chụp 2 món rác thường thì gần 1 món bị báo chưa xác định).

| `min_raw` | TB 4 | `H:U (w2w)` | Ovr Prec | In-UNK | OOD Blk | Safe-OOD | Sep (`OOD − UNK`) | AK Prec |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.22 | 71.21% | 156:1 (6) | 95.71% | 28.37% | 76.05% | 78.02% | 47.68 pp | 77.99% |
| 0.23 | 71.39% | 162:1 (6) | 95.86% | 31.40% | 78.77% | 80.99% | 47.37 pp | 78.70% |
| 0.24 | 71.47% | 166:1 (7) | 95.40% | 34.63% | 82.96% | 85.19% | 48.33 pp | 79.51% |
| **0.25** | **71.54%** | **170:1 (7)** | **95.51%** | **38.85%** | **86.17%** | **87.90%** | **47.32 pp** | **81.33%** |
| 0.26 | 71.70% | 175:1 (7) | 95.63% | 42.99% | 88.15% | 89.38% | 45.16 pp | 82.46% |
| 0.27 | 71.72% | 176:1 (7) | 95.65% | 48.48% | 89.38% | 90.37% | 40.90 pp | 84.42% |

### 3.2. `textile = 0.24` (`tx-0.01` — Ngoại lệ cho nhóm vải/quần áo)
Quần áo, giày dép có điểm cosine thô trung bình hơi thấp hơn nhựa/kim loại. So sánh trực tiếp trên `dev`:

| `textile_offset` | Ngưỡng `textile` | TB 4 | `H:U (w2w)` | In-UNK | OOD Blk | Safe-OOD | Sep | AK Prec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `False` | 0.25 | 71.54% | 170:1 (7) | 39.75% | 86.17% | 87.90% | 46.42 pp | 81.54% |
| **`True`** | **0.24** | **71.54%** | **170:1 (7)** | **38.85%** | **86.17%** | **87.90%** | **47.32 pp** | **81.33%** |

→ **Lợi hoàn toàn miễn phí:** giảm **`−0.90 pp`** rác thường bị rơi vào `UNKNOWN` mà không mất `0.01% OOD Block` và không phát sinh thêm `Hurt`.

### 3.3. `OVERRIDE_MIN_RAW = 0.28` (Chốt 1 — Sàn độ giống tuyệt đối của lớp đích)
- **Hạ xuống `0.26`:** `Hurt` tăng **gấp 4 lần (`1 → 4`)**, `Ovr Prec` tụt xuống `93.39%` (`< 95%`), `OOD Block` tụt xuống `83.95%`.
- **Nâng lên `0.30 / 0.32`:** `Hurt = 0` nhưng **mất 59–100 ca sửa đúng** (`170 → 111 / 70`).

| `T_other` | TB 4 | `H:U (w2w)` | Ovr Prec | In-UNK | OOD Blk | Safe-OOD | Sep |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.26 | 72.38% | 212:4 (11) | 93.39% | 37.55% | 83.95% | 85.68% | 46.40 pp |
| **0.28** | **71.54%** | **170:1 (7)** | **95.51%** | **38.85%** | **86.17%** | **87.90%** | **47.32 pp** |
| 0.30 | 70.35% | 111:0 (4) | 96.52% | 40.52% | 87.90% | 89.63% | 47.38 pp |
| 0.32 | 69.53% | 70:0 (2) | 97.22% | 41.66% | 88.15% | 89.88% | 46.49 pp |

### 3.4. `OVERRIDE_MARGIN = 0.08` (Chốt 2 — Biên áp đảo so với lớp YOLO cũ)
Chốt quan trọng nhất để giữ tỷ lệ sửa nhầm cực thấp:
- **Hạ xuống `0.06 / 0.04`:** `Ovr Prec` tụt xuống `92.61% / 90.09%` và số ca sửa sai-sang-sai (`w2w`) tăng mạnh (`7 → 13 / 18`).
- **Nâng lên `0.10 / 0.12`:** mất `26–65` ca sửa đúng (`170 → 144 / 105`).

| `M_margin` | TB 4 | `H:U (w2w)` | Ovr Prec | In-UNK | OOD Blk | Safe-OOD | Sep |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.04 | 71.92% | 191:3 (18) | 90.09% | 37.95% | 84.44% | 86.42% | 46.49 pp |
| 0.06 | 71.87% | 188:2 (13) | 92.61% | 38.19% | 85.68% | 87.41% | 47.49 pp |
| **0.08** | **71.54%** | **170:1 (7)** | **95.51%** | **38.85%** | **86.17%** | **87.90%** | **47.32 pp** |
| 0.10 | 71.00% | 144:0 (6) | 96.00% | 39.59% | 87.16% | 88.89% | 47.57 pp |
| 0.12 | 70.23% | 105:0 (3) | 97.22% | 40.71% | 88.40% | 89.88% | 47.69 pp |

### 3.5. `OVERRIDE_MAX_YOLO_CONF = 0.85` (Chốt 5 — Trần độ tin cậy YOLO)
Bảng độ nhạy lộ ra **"vách đá OOD" rõ rệt giữa `0.90` và `0.95`**:
- Từ `0.75 → 0.85 → 0.90`: số ca sửa đúng tăng đều (`114 → 170 → 196`), `Hurt` giữ ở `0–1`, `OOD Block` chỉ giảm nhẹ.
- Vừa bước sang **`0.95` / `1.00`**: **`OOD Block` rơi thẳng `85.19% → 81.98%` (`−3.21 pp`)** và `Hurt` tăng gấp đôi (do YOLO thường chấm `conf > 0.90` trên hộp sữa/ly giấy trông na ná rác thường).
- So sánh trực tiếp **`Y = 0.85` vs `Y = 0.90`**:
  - `Y = 0.85` giữ **`OOD Block > 85.5%`** ổn định trên cả `dev` (`86.17%`), `held_out` (`85.53%`) và toàn tập (`85.86%`).
  - `Y = 0.90` cứu thêm `+57` ca toàn tập (`371:1`, `TB 4 = 71.36%`) nhưng kéo `OOD Block` xuống nhẹ dưới mốc 85% (`84.86%` toàn tập, `84.52%` `held_out`). Nhóm chọn **`0.85`** để giữ chặt mục tiêu phòng thủ OOD (`≥ 85%`).

| `Y_cap` | TB 4 | `H:U (w2w)` | Ovr Prec | In-UNK | OOD Blk | Safe-OOD | Sep |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.75 | 70.41% | 114:0 (6) | 95.00% | 40.39% | 87.16% | 88.40% | 46.77 pp |
| 0.80 | 70.98% | 142:0 (7) | 95.30% | 39.62% | 86.91% | 88.15% | 47.29 pp |
| **0.85** | **71.54%** | **170:1 (7)** | **95.51%** | **38.85%** | **86.17%** | **87.90%** | **47.32 pp** |
| 0.90 | 72.09% | 196:1 (7) | 96.08% | 38.16% | 85.19% | 87.16% | 47.03 pp |
| 0.95 | 72.69% | 231:2 (7) | 96.25% | 37.20% | **81.98%** | 86.67% | 44.78 pp |
| 1.00 | 72.71% | 232:2 (7) | 96.27% | 37.18% | **81.98%** | 86.67% | 44.80 pp |

### 3.6. `_generic_*` & `OVERRIDE_NW_MARGIN = +0.02` (Chốt 3 & 4)
Giữ cố định làm lớp phòng vệ dự phòng cho ảnh thực địa ngoài đời chứa bàn tay, khuôn mặt, quần áo đang mặc hoặc nền phòng.

### 3.7. Stage 2C — **`CROSS_HINT_MIN_RAW = 0.26`, `CROSS_HINT_MARGIN = 0.08`** *(Cập nhật từ `0.29 / 0.04`)*
Đây là phát hiện **lãi ròng cả 2 chiều** của đợt Grid Search:
- Cấu hình chọn tay cũ (`0.29 / 0.04`) đặt sàn quá cao nên bỏ lọt nhiều vật OOD nằm ở vùng cosine `0.26–0.28`, đồng thời đặt biên quá hẹp nên dễ phát cảnh báo nguy hại nhầm (`False Hazard Hint = 1.35%`).
- Cấu hình hiệu chỉnh (`0.26 / 0.08` — đồng bộ cùng biên `0.08` với Stage 2B) **hạ sàn nhưng siết biên gấp đôi**, đạt cải thiện đồng loạt trên **cả `dev` lẫn `held_out` độc lập** mà **không ảnh hưởng bất kỳ chỉ số nào của Stage 2A/2B**:
  - `OOD Hint Recall`: `22.99% → 32.54%` trên `held_out` (**`+9.55 pp`**); toàn tập `23.56% → 32.74%`.
  - `False Hazard Hint`: `1.32% → 0.87%` trên `held_out` (**giảm 34%**, xuống dưới `1%`); toàn tập `1.35% → 0.91%`.
  - `False Hint` (chung): gần như giữ nguyên (`5.62% → 5.80%` toàn tập; `5.83% → 6.04%` `held_out`).

---

## 4. So sánh các điểm Pareto từ Grid Search (`dev` 50% vs `held_out` 50%)

| Cấu hình (`min_raw / tx / T / M / Y \| T_h / M_h`) | Split | TB 4 | `H:U (w2w)` | Ovr Prec | In-UNK | OOD Blk | Safe-OOD | Sep | Hint Rec | F-Hint (Haz) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cũ (`0.25 / Yes / 0.28 / 0.08 / 0.85 \| 0.29/0.04`) | `dev` | 71.54% | 170:1 (7) | 95.51% | 38.85% | 86.17% | 87.90% | 47.32 pp | 24.12% | 5.41% (1.38%) |
| Cũ (`0.25 / Yes / 0.28 / 0.08 / 0.85 \| 0.29/0.04`) | `held_out` | 69.92% | 144:0 (6) | 96.00% | 40.65% | 85.53% | 86.80% | 44.88 pp | 22.99% | 5.83% (1.32%) |
| **Chốt PA1 (`0.25 / Yes / 0.28 / 0.08 / 0.85 \| 0.26/0.08`)** | **`dev`** | **71.54%** | **170:1 (7)** | **95.51%** | **38.85%** | **86.17%** | **87.90%** | **47.32 pp** | **32.94%** | **5.57% (0.95%)** |
| **Chốt PA1 (`0.25 / Yes / 0.28 / 0.08 / 0.85 \| 0.26/0.08`)** | **`held_out`** | **69.92%** | **144:0 (6)** | **96.00%** | **40.65%** | **85.53%** | **86.80%** | **44.88 pp** | **32.54%** | **6.04% (0.87%)** |
| `Grid-A` (`0.27 / No / 0.28 / 0.08 / 0.90 \| 0.29/0.04`) | `held_out` | 70.97% | 188:0 (6) | 96.91% | **48.88%** | 88.07% | 89.34% | 39.19 pp | 24.78% | 6.35% (1.48%) |
| `Grid-B` (`0.25 / Yes / 0.26 / 0.12 / 0.85 \| 0.29/0.04`) | `held_out` | 68.89% | 109:0 (3) | 97.32% | 41.66% | 87.06% | 88.07% | 45.40 pp | 24.18% | 6.99% (1.37%) |
| `Grid-C` (`0.27 / No / 0.28 / 0.06 / 1.00 \| 0.29/0.04`) | `held_out` | 72.34% | **266:9** (11) | 93.01% | 46.45% | 83.50% | 87.56% | 37.05 pp | 22.39% | 4.43% (1.40%) |

**Lý do chọn Phương án 1:**
- Trong **1.380 tổ hợp** trên `dev`, chỉ có đúng 1 điểm lấn át nổi `Current Prod` là `(0.25, tx=True, T=0.26, M=0.10, Y=0.85)` — hơn đúng **+0.02%** (`171:1` vs `170:1`) nhưng lại tăng `w2w` (`7 → 10`) và giảm nhẹ `AK Prec`.
- `Grid-A` bị loại vì đẩy **`48.88%`** rác thường vào `UNKNOWN` (tụt độ tách biệt xuống `39.19 pp` và giảm luồng E2E).
- `Grid-B` bị loại vì quá bảo thủ (`TB 4` giảm còn `68.89%`, thua `Current Prod` `53 vs 18`, `p = 3.9e-5`).
- `Grid-C` bị loại vì phá sai `9` ca đúng trên `held_out` và `OOD Block` tụt xuống `83.50%`.

---

## 5. Bộ 4 câu hỏi nhanh cho buổi bảo vệ

1. **"Các ngưỡng `0.25 / 0.24 / 0.28 / 0.08 / 0.85` lấy từ đâu, có phải chọn tay tùy tiện không?"**
   - Được kiểm chứng bằng Grid Search **1.380 tổ hợp** trên tập `dev` (50%) và khóa tham số kiểm chứng trên `held_out` (50%). Độ nhạy 1 chiều xác nhận cả 5 nút đều nằm đúng điểm khuỷu tay; chỉ 1/1.380 điểm nhỉnh hơn đúng 1 ảnh (`+0.02%`) nhưng tăng `w2w`.
2. **"Tại sao không chọn `Grid-A` khi `TB 4` cao hơn (`70.97%` vs `69.92%`)?"**
   - Vì `Grid-A` đẩy `min_raw` lên kịch trần `0.27`, khiến gần nửa số ảnh rác thường (`48.88%`) bị báo `CHƯA XÁC ĐỊNH`, làm độ tách biệt `OOD − UNK` tụt mạnh từ `44.88 pp` xuống `39.19 pp` và giảm hiệu năng luồng E2E.
3. **"Có bị data leakage (chọn ngưỡng trên tập test) không?"**
   - Không. Toàn bộ tìm kiếm chỉ chạy trên nửa `dev` (50%); cặp ngưỡng mới Stage 2C (`0.26 / 0.08`) sau khi khóa trên `dev` cho kết quả trên `held_out` (50%) gần như trùng khớp (`OOD Hint Recall`: `32.94% → 32.54%`, `False Hazard Hint`: `0.95% → 0.87%`).
4. **"Vì sao `CROSS_HINT` đổi từ `0.29/0.04` sang `0.26/0.08` lại tốt hơn trên cả hai chiều?"**
   - Hạ sàn xuống `0.26` vớt được nhóm ảnh OOD có độ tương đồng trung bình (`0.26–0.28`), còn tăng biên chênh gấp đôi lên `0.08` loại bỏ các ca rác thường suýt soát với nhãn nguy hại (`battery`, `aerosol`) — tăng recall `+9.55 pp` và giảm cảnh báo nguy hại nhầm `−34%`.
