# Báo cáo Kiến trúc & Đánh giá Stage 2 CLIP (`Unknown-Gated Cross-Class Override`)

> **Trạng thái cấu hình Production chốt (Phương án 1):** `CLIP ViT-B-32 (laion2b_s34b_b79k)` · `Unknown-Gated Cross-Class Override (6cls_only)` · `T_other = 0.28` · `M_margin = 0.08` · `NW_margin = 0.02` · `OVERRIDE_MAX_YOLO_CONF = 0.85` · `textile = 0.24` (5 lớp còn lại `0.25`) · **Stage 2C OOD Hint (hiệu chỉnh qua Grid Search trên `dev` 50%):** `T_hint = 0.26`, `M_hint = 0.08`, `NW_hint = 0.02`. Xem giải thích chi tiết từng ngưỡng tại [stage2-threshold-calibration.md](stage2-threshold-calibration.md).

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
| **OOD Hint** | `CROSS_HINT_MIN_RAW` / `MARGIN` / `NW` | `0.26` / `0.08` / `0.02` | Hiện gợi ý 1 chạm (không tự đổi nhãn; chốt qua Grid Search `dev` 50%) |
| **Vận hành API** | `MAX_UPLOAD_MB` / `MAX_MP` / `MAX_CONCURRENT` | `10 MB` / `24 MP` / `2` | Giới hạn an toàn tài nguyên local CPU |

---

## 3. Bảng 1 — So sánh đối chứng 7 phương án (Bản đánh giá sạch v2)

Thực nghiệm chạy qua `ml/notebooks/eval_v2_clean.ipynb` trên cùng `CLIP ViT-B-32/laion2b_s34b_b79k` và đúng tham số production (`textile=0.24`, `T_other=0.28`, `M_margin=0.08`, `NW_margin=0.02`, `Y=0.85`, Dual-Scale Letterbox `0.06/0.24`, Hierarchical Stream, `merge_organic_clusters` trên `Primary`, và **`UNKNOWN_STREAM = "unknown"`** trung tính). Tổng **`8,408` ảnh In-Domain** (`mostafaabla`: `3,000`, `vn_test`: `608`, `ak_rw`: `2,800`, `realwaste`: `2,000`) và **`799` ảnh OOD phát hiện** (`battery`: `292`, `vn_test`: `197`, `ak_rw`: `186`, `realwaste`: `124`).

| Phương án | `mostafaabla` | `vn_test` | `ak_rw` | `RealWaste` | TB 4 | `H:U (w2w)` | `p` | F-OOD | In-UNK | Cov | F-Hint (Haz) | OOD Blk | Safe-OOD | Hint | VN Prec | VN Str(M/E2E) | AK Prec | AK M-Str(M/E2E) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. YOLO26s v8 Only | 88.67% | 81.41% | 56.82% | 42.35% | 67.31% | 0:0 (0) | — | 0.00% | 0.00% | 100.00% | 0.00% (0.00%) | 0.00% | 0.00% | 0.00% | — | — / 80.59% | — | — / 33.91% |
| 2. Support-Only | 88.67% | 81.41% | 56.82% | 42.35% | 67.31% | 0:0 (0) | — | 0.00% | 44.09% | 55.91% | 10.14% (1.00%) | 89.49% | 90.36% | 34.81% | 66.67% | 74.29% / 51.32% | 80.07% | 80.68% / 34.58% |
| 3. Soft-Prior (No Reject) | 94.57% | 91.12% | 81.93% | 50.10% | 79.43% | 1396:302 (198) | <1e-4 | 0.00% | 0.00% | 100.00% | 0.00% (0.00%) | 0.00% | 13.02% | 0.00% | 64.70% | 75.68% / 73.68% | 78.53% | 73.29% / 68.30% |
| 4. Soft-Prior + Gate (Fair) | 94.57% | 91.12% | 81.93% | 50.10% | 79.43% | 1396:302 (198) | <1e-4 | 0.00% | 30.26% | 69.74% | 0.63% (0.20%) | 69.09% | 77.72% | 15.11% | 70.35% | 79.44% / 60.36% | 83.74% | 79.24% / 51.00% |
| 5. `6cls_plus_ood` (Y=1.0) | 90.07% | 83.39% | 66.75% | 44.15% | 71.09% | 422:54 (145) | <1e-4 | 2.21% | 35.88% | 64.12% | 1.93% (0.11%) | 54.07% | 86.86% | 6.52% | 64.96% | 72.99% / 53.78% | 80.55% | 79.21% / 45.32% |
| 6. `6cls_only` — Base (Y=1.0) | 90.77% | 84.21% | 67.25% | 46.05% | 72.07% | 451:5 (13) | <1e-4 | 0.00% | 37.89% | 62.11% | 3.94% (0.90%) | 81.23% | 85.73% | 30.52% | 66.44% | 74.66% / 53.78% | 81.20% | 79.97% / 45.22% |
| **7. `6cls_only` — Production (Y=0.85)** | **90.57%** | **83.55%** | **63.14%** | **45.65%** | **70.73%** | **314:1 (13)** | **<1e-4** | **0.00%** | **39.75%** | **60.25%** | **5.80% (0.91%)** | **85.86%** | **87.36%** | **32.74%** | **67.05%** | **74.88% / 53.45%** | **81.22%** | **83.75% / 42.67%** |

*Ghi chú override:* `override_cnt` / `override_6cls_prec_pct` là `469 / 96.16%` (`Y=1.0`), `328 / 95.73%` (`Y=0.85`), `621 / 67.95%` (`6cls_plus_ood`), và `1896 / 73.63%` (`Soft-Prior + Gate`).

---

## 4. Bảng 2 — Ablation 8 cấu hình đặt đúng tâm Production (`ViT-B-32`, `6cls_only`, `T=0.28`, `Y=0.85`)

| Cấu hình | Δ `mostafaabla` | Δ `vn_test` | Δ `ak_rw` | Δ `RealWaste` | `H:U (w2w)` | Ratio | `p` | In-UNK | OOD Blk | Safe-OOD | AK M-Str(E2E) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P0. Production (5 Guards, M=0.08, Y=0.85)** | **+1.90%** | **+2.14%** | **+6.32%** | **+3.30%** | **314:1 (13)** | **314.0** | **<1e-4** | **39.75%** | **85.86%** | **87.36%** | **42.67%** |
| P1. No Conf Cap (M=0.08, Y=1.0) | +2.10% | +2.80% | +10.43% | +3.70% | 451:5 (13) | 90.2 | <1e-4 | 37.89% | 81.23% | 85.73% | 45.22% |
| P2. Stricter Margin (M=0.10, Y=0.85) | +1.80% | +1.97% | +5.43% | +2.25% | 263:0 (9) | ∞ | <1e-4 | 40.49% | 87.23% | 88.61% | 41.81% |
| P3. Looser Margin (M=0.04, Y=0.85) | +1.97% | +2.14% | +7.00% | +4.15% | 360:9 (36) | 40.0 | <1e-4 | 38.74% | 84.73% | 86.36% | 43.00% |
| P4. No Margin Guard (M=0.00, Y=0.85) | +1.90% | +2.47% | +7.00% | +3.20% | 364:32 (39) | 11.38 | <1e-4 | 38.34% | 84.36% | 85.98% | 43.03% |
| P5. No Generic Anchor (Gen=OFF, Y=0.85) | +1.90% | +2.14% | +6.36% | +3.30% | 315:1 (13) | 315.0 | <1e-4 | 39.74% | 85.86% | 87.36% | 42.73% |
| P6. No Non-Waste Guard (NW=OFF, Y=0.85) | +1.90% | +2.14% | +6.32% | +3.30% | 314:1 (13) | 314.0 | <1e-4 | 39.75% | 85.86% | 87.36% | 42.67% |
| P7. No Unknown Gate (Always-On, Y=0.85) | +1.93% | +2.80% | +6.64% | +3.75% | 337:1 (13) | 337.0 | <1e-4 | 39.75% | 85.86% | 87.36% | 42.88% |

**Kiểm định McNemar bắt cặp:**
- **P0 (`Y=0.85`) vs P1 (`Y=1.0`):** `4` vs `137`, `p < 1e-4`.
- **P0 (`Y=0.85`) vs P7 (`No Unknown Gate, Y=0.85`):** `0` vs `23`, `p < 1e-4` (giữ cổng `UNKNOWN` theo nguyên tắc *Đồng thuận trước — Bất đồng mới kiểm chứng*, đánh đổi `23/8408 ≈ 0.27%`).

---

## 5. Bảng 3 (`Tier-1 Recovery`), Bảng 4 (`held_out` 50%) & Chi tiết OOD

### Bảng 3 — Tier-1 Recovery (`conf 0.15–0.35`, khi Primary `MISS`)

| Tập dữ liệu | Primary MISS | Có ứng viên | In-Domain cứu | Cứu ĐÚNG | Cứu SAI | OOD lọt sai |
|---|---:|---:|---:|---:|---:|---:|
| `ak_rw` | 177 | 119 | 14 | **14** | 0 | 0 |
| `mostafaabla` | 41 | 38 | 4 | **3** | 1 | 0 |
| `realwaste` | 758 | 265 | 33 | 16 | 17 | 5 |
| `vn_test` | 25 | 18 | 4 | 2 | 2 | 1 |

### Bảng 4 — Ổn định trên `held_out` 50%

| Phương án | MB | VN | AK | RW | TB 4 | `H:U (w2w)` | In-UNK | OOD Blk | Safe-OOD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. YOLO26s v8 Only | 88.93% | 81.64% | 55.07% | 41.10% | 66.69% | 0:0 (0) | 0.00% | 0.00% | 0.00% |
| 2. Support-Only | 88.93% | 81.64% | 55.07% | 41.10% | 66.69% | 0:0 (0) | 44.61% | 89.85% | 90.36% |
| 3. Soft-Prior (No Reject) | 94.60% | 92.79% | 81.64% | 50.40% | 79.86% | 729:145 (100) | 0.00% | 0.00% | 13.45% |
| 4. Soft-Prior + Gate (Fair) | 94.60% | 92.79% | 81.64% | 50.40% | 79.86% | 729:145 (100) | 30.45% | 67.77% | 76.65% |
| 5. `6cls_plus_ood` (Y=1.0) | 90.20% | 84.26% | 64.50% | 42.70% | 70.41% | 206:31 (64) | 36.67% | 52.03% | 86.04% |
| 6. `6cls_only` — Base (Y=1.0) | 90.80% | 84.92% | 65.00% | 45.00% | 71.43% | 219:3 (6) | 38.60% | 80.46% | 84.77% |
| **7. `6cls_only` — Production (Y=0.85)** | **90.73%** | **83.93%** | **60.50%** | **44.50%** | **69.92%** | **144:0 (6)** | **40.65%** | **85.53%** | **86.80%** |

### Chi tiết OOD — Cấu hình Production (`7. 6cls_only, Y=0.85`)

| Tập dữ liệu OOD | Phát hiện | Chặn `UNKNOWN` | `OOD Block` | `Safe OOD Stream` | `1-Tap Hint Recall` |
|---|---:|---:|---:|---:|---:|
| `ak_rw` (`paper_cups`/`aerosol`) | 186 | 145 | **77.96%** | **79.03%** | **36.56%** |
| `mostafaabla` (`battery`) | 292 | 291 | **99.66%** | **99.66%** | **18.15%** |
| `realwaste` (`misc_trash`) | 124 | 80 | **64.52%** | **64.52%** | — |
| `vn_test` (`milk_box`/`paper_cup`) | 197 | 170 | **86.29%** | **91.37%** | **50.76%** |

### 5.5. Kiểm chứng ngưỡng bằng Grid Search trên `dev` (50%) & `held_out` (50%)

Quét **1.380 tổ hợp Stage 2A/2B** (`202` điểm Pareto, `1.85s`) và **28 tổ hợp Stage 2C** chỉ trên `dev` (50%), sau đó khóa tham số và xác nhận độc lập trên `held_out` (50%):
- **Stage 2A/2B (`0.25 / tx=0.24 / T=0.28 / M=0.08 / Y=0.85`):** giữ nguyên — chỉ `1/1.380` điểm lấn át trên `dev` (`+0.02%`, nhưng tăng `w2w` `7 → 10`); `Grid-A` đẩy `In-UNK` lên `48.88%`; `Grid-C` gây `9` ca `Hurt` trên `held_out`.
- **Stage 2C (`0.29/0.04 → 0.26/0.08`):** cải thiện cả 2 chiều trên **`held_out` (50%)** — `OOD Hint Recall` `22.99% → 32.54%` (`+9.55 pp`), `False Hazard Hint` `1.32% → 0.87%` (`−34%`), không tác động đến 2A/2B.

Chi tiết độ nhạy 1 chiều và bộ câu hỏi bảo vệ xem tại [stage2-threshold-calibration.md](stage2-threshold-calibration.md).

---

## 6. Lý do chốt `6cls_only` + `Y = 0.85` & Hạn chế

1. **So với `4. Soft-Prior + Gate (Fair)`:** dù `Soft-Prior` có 6-class Acc cao hơn (79.43%), nó phá hỏng **302 ca YOLO đúng** (`4.62:1`, `198 w2w`), kéo `OOD Block` còn **69.09%** và `Safe-OOD` còn **77.72%**. `Production (Y=0.85)` đạt **`314:1`** (`144:0` trên `held_out` 50%), **`85.86% OOD Block`** / **`87.36% Safe OOD Stream`**, và **`83.75% ak_rw 4-Stream Macro Recall (Matched)`**.
2. **So với `P1 (Y=1.0)`:** chấp nhận ít hơn 137 ca `Helped` (`4` vs `137`, `p < 1e-4`) để cắt `Hurt` từ `5 → 1`, tăng `OOD Block` `+4.63%` (`vn_test` `+11.67%`).
3. **Hạn chế trung thực:** `In-Domain Unknown = 39.75%`, `False Hazard Hint = 0.91%`, `Tier-1 Recovery` yếu trên nền nhiễu `RealWaste` (`16:17`, `5` OOD lọt sai), chưa có lớp detector OOD riêng và tập test nội bộ `1,769` ảnh của `multiclass_final_v8` chưa mở.
4. **Hướng nâng cấp tương lai:** `MobileCLIP-S2 (datacompdr)` (thử nghiệm riêng đạt `88.68%` VN Precision, `95.94%` OOD Block VN, `280:0`) và OOD/hazard veto ở nhánh `matched`.
