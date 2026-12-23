# Báo cáo Kiến trúc & Đánh giá Stage 2 CLIP (`Unknown-Gated Cross-Class Override`)

> **Trạng thái cấu hình Production chốt:** `CLIP ViT-B-32 (laion2b_s34b_b79k)` · `Unknown-Gated Cross-Class Override (6cls_only)` · `T_other = 0.28` · `M_margin = 0.08` · `NW_margin = 0.02` · `OVERRIDE_MAX_YOLO_CONF = 0.85` · `textile = 0.24` (5 lớp còn lại `0.25`).

---

## 1. Bối cảnh & Lý do chốt kiến trúc

Hệ thống **SOICTERRA / WasteWise VN** chạy cục bộ trên CPU (không phụ thuộc VLM cloud trả phí thường trực), nhận diện rác thải từ ảnh tĩnh và đưa ra hướng dẫn phân loại/sơ chế theo bối cảnh Việt Nam.

### Vì sao giữ `YOLO26s v8` và không triển khai `YOLO26s v9` fine-tune?
Nhóm đã thử nghiệm fine-tune `YOLO26s v9` trên GPU T4 (trộn dữ liệu auto-label `vn-trash-classification` + `RealWaste`). Kết quả:
- Tăng trên dữ liệu domain mới (`RealWaste 15%`: `47.81% → 93.73%`; `VN Test/`: `81.41% → 87.99%`).
- **Tuy nhiên bị catastrophic forgetting nghiêm trọng** trên tập gốc nhiều vật thể: `keremberke test` tụt `mAP50` từ **`79.23% → 67.36%`** (`mAP50-95`: `59.40% → 50.93%`, Recall: `72.93% → 58.09%`), còn trên `alistairking real_world` zero-shot giảm `56.68% → 52.00%` (Detect Rate `94.18% → 75.14%`, `textile` `31.5% → 3.0%`).

Vì vậy, nhóm quyết định **đóng băng `YOLO26s v8`** để bảo toàn khả năng định vị tổng quát và giải quyết bài toán sửa lỗi lớp thô bằng cơ chế **Unknown-Gated Cross-Class Override (`6cls_only`)** ngay ở Stage 2 CLIP.

---

## 2. Kiến trúc End-to-End 4 tầng & Bảng tham số Production

```text
Ảnh đầu vào (JPEG/PNG/WebP, ≤10MB, ≤24MP)
  │
  ▼ Tầng 0: Admission Control & Chuẩn hóa (backend/main.py)
  │  • EXIF transpose → RGB, MAX_CONCURRENT_INFERENCES = 2, manifest SHA-256
  │
  ▼ Tầng 1: Stage 1 — YOLO26s (backend/services.py)
  │  • 1 lượt suy luận ở conf = 0.15 (imgsz = 640, 6 lớp vật liệu)
  │  • Tách Primary (≥0.35) vs Recovery (0.15–0.35, tối đa 3 box)
  │  • Tier-1 Recovery: chỉ nhận box yếu khi YOLO & CLIP đồng thuận
  │  • Hậu xử lý: merge_organic_clusters + dedupe_cross_class_overlaps (CLIP arbiter)
  │
  ▼ Tầng 2: Stage 2 — CLIP ViT-B-32 (backend/clip_classifier.py)
  │  • Dual-Scale Letterbox (pad 0.06 / 0.24, trọng số 0.65 / 0.35) + Batched encoding
  │  • Bước 2A: Support-Only + Hierarchical Stream (τ = 65.0) trong lớp YOLO
  │      ├─ Đạt top1_raw ≥ min_raw(cat) VÀ ≥ generic_sim(cat) → MATCHED
  │      └─ Không đạt (cổng UNKNOWN) → Bước 2B: Unknown-Gated Override (6cls_only)
  │           ├─ yolo_conf ≤ 0.85 VÀ đủ 4 chốt trong 5 lớp YOLO còn lại → TỰ SỬA NHÓM
  │           └─ Trượt bất kỳ chốt nào → GIỮ UNKNOWN + top-3 cùng nhóm
  │                                      + Bước 2C: gợi ý 1 chạm OOD (cross_class_hint)
  │
  ▼ Tầng 3: Knowledge Base xác định (backend/quick_advice.py, recommendation_kb.json)
     • 201 món / 16 nhóm / 9 luồng xử lý, sắp xếp theo ưu tiên an toàn (1 → 7)
     • Quick Action Card 0 cú bấm + quick_chips hỏi tình trạng (sạch/dính dầu/vỡ)
```

### Bảng toàn bộ tham số Production hiện hành

| Nhóm | Tham số | Giá trị | Vai trò |
|---|---|---:|---|
| **Stage 1 YOLO** | `IMGSZ` | `640` | Kích thước ảnh suy luận YOLO26s |
| | `STATIC_CONFIDENCE` | `0.35` | Ngưỡng tin cậy chính cho ảnh tĩnh |
| | `RECOVERY_CONFIDENCE` | `0.15` (`max=3`) | Ngưỡng cứu hộ khi `primary` rỗng |
| | Recovery CLIP gate | `matched`, `not override`, `raw ≥ 0.28`, `raw > nw` | Chỉ nhận box yếu khi YOLO & CLIP đồng thuận |
| **Hậu xử lý** | `merge_organic_clusters` | `IoU ≥ 0.15` hoặc `dist ≤ 0.18 × max_side` | Gom mảnh rác hữu cơ rời rạc (`merged_count`) |
| | `dedupe_cross_class_overlaps` | `IoU ≥ 0.70` (+ CLIP arbiter) | Phân xử box khác lớp chồng lên cùng vật thể |
| **Stage 2 CLIP** | Backbone | `ViT-B-32` (`laion2b_s34b_b79k`) | Mã hóa zero-shot chạy local CPU |
| | Catalog (`clip_catalog.json`) | `77` mục | `37` món 6 lớp + `29` OOD + `6` `_generic_*` + `5` `_non_waste_*` |
| | Dual-Scale Letterbox | `pad = 0.06 / 0.24`, weight `0.65 / 0.35` | Giữ tỷ lệ vật thể + kết hợp chi tiết/bối cảnh |
| | Softmax temperature `τ` | `65.0` | Xác suất Hierarchical Stream trong lớp YOLO |
| | `CATEGORY_MIN_RAW` | `0.25` (`textile = 0.24`) | Ngưỡng Precision-First để chốt `matched` |
| **Override `6cls_only`** | `OVERRIDE_MIN_RAW` | `0.28` | Chốt 1: độ giống tuyệt đối lớp đích |
| | `OVERRIDE_MARGIN` | `0.08` | Chốt 2: áp đảo so với `best_in_cat_raw` |
| | Generic anchor guard | `other_raw ≥ generic_sim(new_cat)` | Chốt 3: đặc trưng hơn nhãn chung lớp mới |
| | `OVERRIDE_NW_MARGIN` | `+0.02` (`≥ max_non_waste + 0.02`) | Chốt 4: vượt rõ neo phi-rác |
| | `OVERRIDE_MAX_YOLO_CONF` | **`0.85`** | Chốt 5 (Ultra-Safe): không đụng ca YOLO > 85% |
| **OOD Hint** | `CROSS_HINT_MIN_RAW` / `MARGIN` / `NW` | `0.29` / `0.04` / `0.02` | Hiện gợi ý 1 chạm (không tự đổi nhãn) |
| **Vận hành API** | `MAX_UPLOAD_MB` / `MAX_MP` / `MAX_CONCURRENT` | `10 MB` / `24 MP` / `2` | Giới hạn an toàn tài nguyên local CPU |

---

## 3. Bảng 1 — So sánh đối chứng 6 phương án trên 4 bộ dữ liệu

Thực nghiệm chạy trên cùng `CLIP ViT-B-32/laion2b_s34b_b79k` và đúng tham số production (`textile=0.24`, `T_other=0.28`, `M_margin=0.08`, `NW_margin=0.02`, Dual-Scale Letterbox `0.06/0.24`, Hierarchical Stream). Tổng **`8,408` ảnh In-Domain** (`mostafaabla`: `3,000`, `vn_test`: `608`, `ak_rw`: `2,800`, `realwaste`: `2,000`) và **`799` ảnh OOD phát hiện** (`battery`: `292`, `vn_test`: `197`, `ak_rw`: `186`, `realwaste`: `124`).

| Phương án | `mostafaabla` | `vn_test` | `ak_rw` | `RealWaste` | TB 4 tập | `H : U` | McNemar `p` | False OOD | OOD Block | OOD Hint | VN Prec | VN Stream | `ak_rw` Prec | `ak_rw` Macro Stream |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. YOLO26s v8 Only (Baseline) | 88.63% | 81.41% | 56.68% | 42.35% | 67.27% | 0:0 | 1.000000 | 0.00% | 0.0% | 0.0% | — | 80.59% | — | 32.58% |
| 2. YOLO + CLIP Support-Only | 88.63% | 81.41% | 56.68% | 42.35% | 67.27% | 0:0 | 1.000000 | 0.00% | 89.36% | 25.33% | 66.67% | 75.16% | 79.73% | 46.46% |
| 3. YOLO + CLIP Soft-Prior (a=0.025) | 94.53% | 91.12% | 82.25% | 50.10% | 79.50% | 1404:297 | 0.000000 | 0.00% | 0.0% | 0.0% | 64.7% | 73.68% | 78.67% | 75.38% |
| 4. Unknown-Gated (6cls_plus_ood, Y=1.0) | 90.03% | 83.39% | 67.00% | 44.15% | 71.14% | 433:54 | 0.000000 | 2.16% | 54.07% | 1.93% | 64.96% | 74.51% | 80.36% | 62.21% |
| 5. Unknown-Gated (6cls_only — Prod, Y=1.0) | 90.63% | 84.21% | 67.50% | 46.05% | 72.10% | 459:5 | 0.000000 | 0.00% | 81.1% | 21.19% | 66.44% | 75.82% | 81.0% | 62.64% |
| **6. Unknown-Gated (6cls_only — Safe, Y=0.85)** | **90.40%** | **83.55%** | **63.39%** | **45.65%** | **70.75%** | **321:1** | **0.000000** | **0.00%** | **85.73%** | **23.41%** | **67.05%** | **75.66%** | **81.02%** | **59.2%** |

*Ghi chú riêng cho dòng 5 & 6:* `override_cnt` / `override_6cls_prec_pct` lần lượt là `477 / 96.23%` (`Y=1.0`) và `335 / 95.82%` (`Y=0.85`).

---

## 4. Bảng 2 — Ablation độ nhạy các chốt & neo (`ViT-B-32`, `6cls_only`, `T=0.28`)

| Cấu hình | Δ `mostafaabla` | Δ `vn_test` | Δ `ak_rw` | Δ `RealWaste` | `H : U` | Ratio | McNemar `p` | OOD Block | VN Stream | `ak_rw` Macro Stream |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Production (4 Guards, M=0.08, Y=1.0) | +2.00% | +2.80% | +10.82% | +3.70% | 459:5 | 91.8 | 0.000000 | 81.1% | 75.82% | 62.64% |
| **B. Ultra-Safe (M=0.08, Y=0.85)** | **+1.77%** | **+2.14%** | **+6.71%** | **+3.30%** | **321:1** | **321.0** | **0.000000** | **85.73%** | **75.66%** | **59.2%** |
| C. Zero-Hurt (M=0.10, Y=0.85) | +1.67% | +1.97% | +5.75% | +2.25% | 268:0 | ∞ | 0.000000 | 87.11% | 75.66% | 58.03% |
| D. Looser Margin (M=0.04, Y=1.0) | +1.77% | +2.47% | +11.89% | +4.60% | 521:28 | 18.61 | 0.000000 | 79.72% | 75.33% | 63.48% |
| E. No Margin Guard (M=0.00, Y=1.0) | +1.27% | +2.47% | +11.89% | +3.35% | 527:74 | 7.12 | 0.000000 | 79.35% | 75.0% | 63.47% |
| F. No Generic Anchor (Gen=OFF, Y=1.0) | +2.00% | +2.80% | +10.86% | +3.70% | 460:5 | 92.0 | 0.000000 | 81.1% | 75.82% | 62.7% |
| G. No Non-Waste Guard (NW=OFF, Y=1.0) | +2.00% | +2.80% | +10.82% | +3.70% | 459:5 | 91.8 | 0.000000 | 81.1% | 75.82% | 62.64% |
| H. No Unknown Gate (Always-On, M=0.08) | +2.03% | +3.62% | +11.39% | +4.20% | 491:5 | 98.2 | 0.000000 | 81.1% | 76.64% | 63.49% |

---

## 5. Phụ lục — Chi tiết `OOD Block Rate` và `1-Tap Hint Recall` theo từng tập dữ liệu

| Phương án | Tập dữ liệu OOD | Phát hiện | Chặn `UNKNOWN` | `OOD Block Rate` | `1-Tap Hint Recall` |
|---|---|---:|---:|---:|---:|
| 1. YOLO26s v8 Only (Baseline) | `ak_rw` | 186 | 0 | 0.00% | 0.0% |
| 1. YOLO26s v8 Only (Baseline) | `mostafaabla` | 292 | 0 | 0.00% | 0.0% |
| 1. YOLO26s v8 Only (Baseline) | `realwaste` | 124 | 0 | 0.00% | — |
| 1. YOLO26s v8 Only (Baseline) | `vn_test` | 197 | 0 | 0.00% | 0.0% |
| 2. YOLO + CLIP Support-Only | `ak_rw` | 186 | 153 | 82.26% | 31.72% |
| 2. YOLO + CLIP Support-Only | `mostafaabla` | 292 | 290 | 99.32% | 11.3% |
| 2. YOLO + CLIP Support-Only | `realwaste` | 124 | 90 | 72.58% | — |
| 2. YOLO + CLIP Support-Only | `vn_test` | 197 | 181 | 91.88% | 40.1% |
| 3. YOLO + CLIP Soft-Prior (a=0.025) | `ak_rw` | 186 | 0 | 0.00% | 0.0% |
| 3. YOLO + CLIP Soft-Prior (a=0.025) | `mostafaabla` | 292 | 0 | 0.00% | 0.0% |
| 3. YOLO + CLIP Soft-Prior (a=0.025) | `realwaste` | 124 | 0 | 0.00% | — |
| 3. YOLO + CLIP Soft-Prior (a=0.025) | `vn_test` | 197 | 0 | 0.00% | 0.0% |
| 4. Unknown-Gated (6cls_plus_ood, Y=1.0) | `ak_rw` | 186 | 78 | 41.94% | 3.76% |
| 4. Unknown-Gated (6cls_plus_ood, Y=1.0) | `mostafaabla` | 292 | 207 | 70.89% | 0.34% |
| 4. Unknown-Gated (6cls_plus_ood, Y=1.0) | `realwaste` | 124 | 73 | 58.87% | — |
| 4. Unknown-Gated (6cls_plus_ood, Y=1.0) | `vn_test` | 197 | 74 | 37.56% | 2.54% |
| 5. Unknown-Gated (6cls_only — Prod, Y=1.0) | `ak_rw` | 186 | 131 | 70.43% | 25.27% |
| 5. Unknown-Gated (6cls_only — Prod, Y=1.0) | `mostafaabla` | 292 | 290 | 99.32% | 11.3% |
| 5. Unknown-Gated (6cls_only — Prod, Y=1.0) | `realwaste` | 124 | 80 | 64.52% | — |
| 5. Unknown-Gated (6cls_only — Prod, Y=1.0) | `vn_test` | 197 | 147 | 74.62% | 31.98% |
| **6. Unknown-Gated (6cls_only — Safe, Y=0.85)** | `ak_rw` | 186 | 145 | **77.96%** | **29.03%** |
| **6. Unknown-Gated (6cls_only — Safe, Y=0.85)** | `mostafaabla` | 292 | 290 | **99.32%** | **11.3%** |
| **6. Unknown-Gated (6cls_only — Safe, Y=0.85)** | `realwaste` | 124 | 80 | **64.52%** | — |
| **6. Unknown-Gated (6cls_only — Safe, Y=0.85)** | `vn_test` | 197 | 170 | **86.29%** | **36.04%** |

---

## 6. Phân tích quyết định chọn cấu hình Production: `6cls_only` + `Y = 0.85`

Nhóm **chốt cấu hình `Unknown-Gated (6cls_only, T=0.28, M=0.08, NW+0.02, Y=0.85)`** vì đạt sự cân bằng tốt nhất giữa độ chính xác, độ tin cậy khi sửa lỗi và phòng thủ OOD:

1. **So với `Y = 1.0` (`459 : 5`):**
   - `Y = 0.85` nâng tỷ lệ **`Helped : Hurt` từ `91.8 : 1` lên `321 : 1`**, đạt **`0` ca sửa sai trên 3/4 tập dữ liệu** (`mostafaabla`: `53:0`, `vn_test`: `13:0`, `ak_rw`: `188:0`, chỉ `1` ca trên `RealWaste`).
   - Giữ **`OOD Block Rate` tổng ở `85.73%`** (riêng `vn_test` `Milk_box`/`Paper_cup` tăng mạnh từ `74.62% → 86.29%`, `ak_rw` từ `70.43% → 77.96%`, và `mostafaabla` `battery` giữ vững **`99.32%`**).
   - Đạt **`VN Precision` (`67.05%`) và `ak_rw Precision` (`81.02%`) cao nhất toàn bảng**, đồng thời giữ `OOD 1-Tap Hint Recall` trên `vn_test` ở **`36.04%`** (so với `31.98%` ở `Y=1.0`).
   - Tăng `ak_rw` 4-Stream Macro Recall từ **`32.58%` (YOLO Only) → `46.46%` (Support-Only) → `59.20%`**, trong khi `Y=1.0` chỉ nhỉnh hơn `+3.44%` (`62.64%`) nhưng phải đánh đổi `-11.67%` `OOD Block` trên `vn_test`.
2. **So với `6cls_plus_ood`:**
   - Tự động override sang OOD gây **`2.16%` False OOD** (riêng `RealWaste` lên tới **`5.45%`**), làm `OOD Block Rate` tụt xuống **`54.07%`** và tỷ lệ `Helped:Hurt` giảm còn `8.02 : 1` (`433:54`). Giữ `6cls_only` + nút gợi ý 1 chạm đảm bảo **`0.00%` False OOD**.
3. **So với `Soft-Prior (a=0.025)`:**
   - Dù 6-Class Acc bề mặt cao hơn (`79.50%`), `Soft-Prior` phá hỏng **`297` ca YOLO đang đoán đúng** (`Ratio = 4.73:1`), làm **`OOD Block Rate = 0.00%`** (100% pin, hộp sữa, cốc giấy bị ép vào 6 lớp thường), và kéo **`VN Stream Acc` xuống thấp nhất bảng (`73.68%`)**. Điều này khẳng định không thể tối ưu closed-set accuracy bằng cách hy sinh an toàn OOD.
4. **Vai trò của các chốt trong Bảng 2:**
   - `Margin = 0.08` là chốt quyết định: bỏ `Margin` (`M=0.00`) khiến `Hurt` tăng vọt từ `5 → 74` (`Ratio 7.12:1`), nới xuống `M=0.04` khiến `Hurt` tăng lên `28` (`Ratio 18.61:1`).
   - Hai neo `_generic_*` và `_non_waste_* + 0.02` không làm mất điểm trên ảnh đã crop sạch (`459:5` vs `460:5`), đồng thời đóng vai trò van bảo hiểm bắt buộc cho ảnh người dùng chụp ngoài thực tế có bàn tay, khuôn mặt hoặc nền phòng.

---

## 7. Hạn chế hiện tại & Hướng phát triển

1. **Domain gap ở Stage 1 YOLO:** các vật thể trong suốt (`Plastic_cup → glass`), chai nhựa nhãn màu sặc sỡ và ảnh rác hữu cơ đơn lẻ trên nền trơn vẫn có thể bị YOLO đoán nhầm hoặc bỏ sót (cứu hộ một phần nhờ Tier-1 Recovery).
2. **OOD chưa có lớp detector riêng:** hộp sữa, ly giấy, pin và rác điện tử hiện được xử lý an toàn qua chặn `UNKNOWN` + gợi ý 1 chạm `cross_class_hint` (chưa nhận diện trực tiếp ở Stage 1).
3. **Hướng nâng cấp Stage 2 trong tương lai (`MobileCLIP-S2`):** thử nghiệm riêng trên cùng 4 tập cho thấy `MobileCLIP-S2 (datacompdr)` nâng `VN Precision` lên **`88.68%`** và `OOD Block` trên `vn_test` lên **`95.94%`**, đồng thời trong bài kiểm tra `Unknown-Gated Override` (`6cls_only`, `T=0.28, M=0.08, Y=0.85`) đạt **`280 : 0`** (`0` ca sửa sai trên `8,408` ảnh). Nếu dự án chuyển sang phiên bản kế tiếp (sau báo cáo hiện tại), nâng cấp backbone Stage 2 lên `MobileCLIP-S2` là phương án có ROI cao nhất.
