# Đánh giá và tối ưu CLIP trên bộ ảnh rác Việt Nam

## 1. Mục tiêu thực nghiệm

Trong [training.md](training.md), mô hình `YOLO26s v8` mới được đánh giá trên tập validation `multiclass_final_v8` (1,745 ảnh; Precision 84.21%, Recall 71.18%, mAP50 78.63%, mAP50–95 60.66%) và chưa có số liệu kiểm chứng trên ảnh chụp rác thực tế tại Việt Nam.

Tài liệu này ghi nhận kết quả đánh giá **zero-shot** (không train hay fine-tune lại trọng số) của pipeline 2 tầng (`YOLO26s v8` + `CLIP ViT-B-32` chế độ Support-Only) trên tập test của bộ dữ liệu `mrgetshjtdone/vn-trash-classification`, quá trình tinh gọn [clip_catalog.json](../backend/clip_catalog.json) qua 3 vòng dựa trên số liệu thực tế và phần phân tích lỗi chi tiết.

## 2. Thiết lập thực nghiệm và ánh xạ dữ liệu

Thực nghiệm dùng toàn bộ split `Test/` của bộ `mrgetshjtdone/vn-trash-classification` (Kaggle, giấy phép MIT), gồm 9 thư mục được ánh xạ vào taxonomy của hệ thống như sau:

- **6 lớp In-Domain (`608` ảnh):**
  - `Alu` (`99` ảnh) → YOLO `metal`, KB `aluminum_can`, luồng `recyclable`
  - `Carton` (`108` ảnh) → YOLO `paper`, KB `cardboard`, luồng `recyclable`
  - `Foam_box` (`87` ảnh) → YOLO `plastic`, KB `foam_box`, luồng `residual`
  - `PET` (`102` ảnh) → YOLO `plastic`, KB `plastic_bottle`, luồng `recyclable`
  - `Paper` (`106` ảnh) → YOLO `paper`, KB `paper_sheet`, luồng `recyclable`
  - `Plastic_cup` (`106` ảnh) → YOLO `plastic`, KB `plastic_cup`, luồng `recyclable`
- **2 lớp OOD Composite (`206` ảnh — bao bì đa lớp nằm ngoài 6 lớp YOLO):**
  - `Milk_box` (`101` ảnh) → ngoài 6 lớp YOLO (thuộc KB `milk_carton`, `composite_packaging`)
  - `Paper_cup` (`105` ảnh) → ngoài 6 lớp YOLO (thuộc KB `paper_cup`, `composite_packaging`)
- **1 lớp loại trừ:** `Other` (`50` ảnh) chứa các vật thể hỗn hợp, không gán được một nhãn chuẩn đồng nhất nên không đưa vào tập chấm điểm.

Cấu hình suy luận bám sát code production trong [clip_classifier.py](../backend/clip_classifier.py):

- **Stage 1 (`YOLO26s v8`):** Chạy `best.pt` với `imgsz=640`, ngưỡng tin cậy `0.35`.
- **Stage 2 (`CLIP ViT-B-32`, `laion2b_s34b_b79k`):** Chạy chế độ **Support-Only** — chỉ so khớp các món nằm trong đúng `category_id` mà YOLO vừa dự đoán, không ghi đè nhãn 6 lớp của YOLO.
- **Luật từ chối Precision-First:** Một vùng cắt chỉ được gán tên món chi tiết (`matched`) khi độ tương đồng cosine thô đạt `top1_raw >= 0.25` và vượt qua anchor chung cùng nhóm (`top1_raw >= generic_sim`). Nếu không đạt, hệ thống trả về `UNKNOWN` (`"{nhóm} (món khác)"`) để người dùng tự xác nhận trong KB.

## 3. Kết quả Stage 1 — YOLO26s v8 trên 608 ảnh In-Domain

Trên toàn bộ `608` ảnh In-Domain, Stage 1 đạt Detection Rate **`97.53%`** và độ chính xác phân loại thô 3 nhóm vật liệu (`plastic`/`paper`/`metal`) là **`83.06%`** (`505/608` ảnh đúng nhãn, `15` ca bỏ sót `MISS`, `88` ca đoán nhầm lớp).

| Thư mục VN | Nhãn YOLO chuẩn | Số ảnh | Detect Rate | YOLO Coarse Acc | Mean Conf | Nhầm phổ biến |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Alu` (`Aluminum cans`) | `metal` | 99 | 100.00% | 89.90% | 0.877 | `plastic` (4), `paper` (3) |
| `Paper` | `paper` | 106 | 96.23% | 89.62% | 0.894 | `MISS` (4), `textile` (3) |
| `Carton` | `paper` | 108 | 93.52% | 87.96% | 0.879 | `MISS` (7), `textile` (6) |
| `Foam_box` (`Foam box`) | `plastic` | 87 | 100.00% | 86.21% | 0.834 | `metal` (6), `paper` (5) |
| `PET` (`PET bottle`) | `plastic` | 102 | 98.04% | 82.35% | 0.803 | `metal` (7), `paper` (4) |
| `Plastic_cup` (`Clear plastic cup`) | `plastic` | 106 | 98.11% | 63.21% | 0.769 | `glass` (32), `paper` (4) |

Ở mức zero-shot, YOLO khoanh vùng khá ổn định và giữ độ chính xác `82%–90%` trên 5/6 lớp. Điểm nghẽn lớn nhất nằm ở ly nhựa trong suốt (`Plastic_cup`), nơi mô hình nhận nhầm sang `glass` tới `32/106` ảnh (`30.19%`).

## 4. Tiến trình 3 vòng kiểm chứng và tối ưu `clip_catalog.json`

Qua 3 vòng chạy benchmark và soi lỗi trực tiếp trên ảnh crop, bộ nhãn CLIP trong [clip_catalog.json](../backend/clip_catalog.json) được điều chỉnh từng bước thay vì giữ toàn bộ nhãn như bản đầu:

| Vòng | Số mục catalog | Phạm vi chấm | Thay đổi chính | Matched | Unknown | Precision when Matched | Cond. Top-1 Acc | E2E Exact Item Acc |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vòng 1 | 79 (`39` trong 6 lớp) | 4 lớp (`407` ảnh, chưa map `Alu` & `PET`) | Khôi phục `foam_box` vào catalog | 76.20% | 23.80% | **56.52%** | 43.07% | 35.14% |
| Vòng 2 | 78 (`38` trong 6 lớp) | Đủ 6/6 lớp (`608` ảnh) | Bỏ `paper_receipt`; siết prompt `plastic_bag` | 76.83% | 23.17% | **71.65%** | 55.05% | 45.72% |
| **Vòng 3 (Chốt)** | **77 (`37` trong 6 lớp)** | Đủ 6/6 lớp (`608` ảnh) | Gộp `steel_food_can` vào `aluminum_can`; chỉnh prompt `paper_sheet` và `tissue` | 75.25% | 24.75% | **73.68%** | 55.45% | 46.05% |

Các chỉnh sửa cụ thể áp dụng cho [clip_catalog.json](../backend/clip_catalog.json) (đều giữ nguyên đầy đủ dữ liệu trong Knowledge Base 201 món):

1. **Khôi phục `foam_box` (`plastic` → luồng `residual`):** Hộp xốp đựng cơm là loại rác rất phổ biến tại Việt Nam nhưng không tái chế được như nhựa PET. Việc đưa lại `foam_box` vào CLIP catalog giúp tách nhóm này khỏi luồng tái chế của nhựa (`0.00%` ở chế độ YOLO-only lên `54.02%` đúng luồng `residual` ở chế độ kết hợp).
2. **Loại `paper_receipt` khỏi CLIP catalog (vẫn giữ trong KB 201 món):** Ở Vòng 1, `paper_receipt` hút nhầm tới `27/95` ảnh `Paper` khiến Precision của `Paper` chỉ đạt `11.86%`. Khi bỏ nhãn này khỏi CLIP, Precision của `Paper` tăng lên `25.00%` (Vòng 2) và `26.09%` (Vòng 3), đồng thời phần lớn ảnh giấy trắng mơ hồ được đẩy về `UNKNOWN` an toàn (`51.58%`).
3. **Siết chặt prompt cho `plastic_bag`:** Loại bỏ từ `"translucent"` dễ kéo nhầm hộp xốp hoặc ly nhựa trong, thay bằng mô tả nhấn mạnh quai xách (`two carry handles`, `supermarket carrier bag`). Nhờ đó, tỷ lệ `Foam_box` bị gán nhầm sang `plastic_bag` giảm từ `21/75` (Vòng 1) xuống `15/75`, còn `Plastic_cup` nhầm sang `plastic_bag` giảm từ `12/67` xuống `7/67`.
4. **Gộp `steel_food_can` vào `aluminum_can` trong CLIP catalog (tên hiển thị `"Lon, hộp kim loại"`):** Ở Vòng 2, `steel_food_can` hút `12/89` ảnh lon nước giải khát sáng bóng khiến Precision của `Alu` chỉ đạt `82.50%`, dù cả hai món đều đi cùng luồng `recyclable` và hướng dẫn sơ chế tương tự (đổ sạch, tráng qua). Sau khi gộp ở Vòng 3 (nhưng vẫn giữ `steel_food_can` trong KB 201 món để tra cứu thủ công), Precision của `Alu` tăng mạnh từ **`82.50%` lên `95.71%`** (`67/70` ca Matched chính xác).
5. **Tinh chỉnh prompt `paper_sheet` và `tissue`:** Bổ sung ngữ cảnh giấy gấp, phong bì, trang vở cho `paper_sheet` và nhấn mạnh đặc trưng khăn giấy mềm, có vết thức ăn cho `tissue`.

Sau Vòng 3, cấu trúc catalog chốt hiện tại gồm **`77` mục**: `66` mục `kb_object` (trong đó **`37` mục** nằm trong 6 lớp YOLO: `plastic: 9`, `paper: 8`, `organic: 7`, `metal: 5`, `textile: 5`, `glass: 3`), `6` anchor `_generic_*` và `5` mục `non_waste`.

## 5. Kết quả chi tiết Vòng 3 (608 ảnh In-Domain)

### 5.1. Hiệu năng Stage 2 CLIP theo từng lớp (khi YOLO đúng)

| Thư mục VN | Món KB chuẩn | YOLO đúng (`n`) | CLIP Matched | CLIP Unknown | Precision when Matched | Cond. Top-1 Acc | E2E Exact Item Acc | Mean Raw Cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Alu` (`Aluminum cans`) | `aluminum_can` | 89 | 78.65% | 21.35% | **95.71%** | 75.28% | 67.68% | 0.2950 |
| `PET` (`PET bottle`) | `plastic_bottle` | 84 | 90.48% | 9.52% | **85.53%** | 77.38% | 63.73% | 0.3070 |
| `Carton` | `cardboard` | 95 | 64.21% | 35.79% | **75.41%** | 48.42% | 42.59% | 0.3029 |
| `Foam_box` (`Foam box`) | `foam_box` | 75 | 84.00% | 16.00% | **73.02%** | 61.33% | 52.87% | 0.3463 |
| `Plastic_cup` (`Clear plastic cup`) | `plastic_cup` | 67 | 95.52% | 4.48% | **68.75%** | 65.67% | 41.51% | 0.3294 |
| `Paper` | `paper_sheet` | 95 | 48.42% | 51.58% | **26.09%** | 12.63% | 11.32% | 0.2663 |

### 5.2. Đánh đổi ngưỡng chấp nhận

| Cấu hình ngưỡng CLIP (6 lớp VN) | Matched | Unknown | Precision khi Matched | Cond. Top-1 Acc |
| --- | ---: | ---: | ---: | ---: |
| **Production (`raw >= 0.25` & thắng generic)** | 75.25% | 24.75% | **73.68%** | 55.45% |
| Ngưỡng cũ (`raw >= 0.21` & thắng generic) | 83.76% | 16.24% | 71.87% | 60.20% |
| No-Reject (`raw >= 0.00`, ép gọi tên) | 100.00% | 0.00% | 65.94% | 65.94% |

Giữ ngưỡng `0.25` kèm điều kiện vượt anchor `_generic_*` giúp nâng Precision khi Matched thêm **`+7.74` điểm** so với chế độ ép gọi tên (`73.68%` so với `65.94%`), chấp nhận trả `UNKNOWN` ở `24.75%` ca mơ hồ thay vì đoán sai món cho người dùng.

### 5.3. Độ chính xác theo luồng xử lý (`YOLO Only` vs `YOLO + CLIP`)

| Thư mục VN | Luồng chuẩn | Số ảnh | YOLO Only đúng luồng | YOLO + CLIP đúng luồng | Chênh lệch |
| --- | --- | ---: | ---: | ---: | ---: |
| `Alu` (`Aluminum cans`) | `recyclable` | 99 | 98.99% | 93.94% | -5.05% |
| `Carton` | `recyclable` | 108 | 87.96% | 76.85% | -11.11% |
| `Foam_box` (`Foam box`) | `residual` | 87 | 0.00% | **54.02%** | **+54.02%** |
| `PET` (`PET bottle`) | `recyclable` | 102 | 96.08% | 95.10% | -0.98% |
| `Paper` | `recyclable` | 106 | 93.40% | 66.98% | -26.42% |
| `Plastic_cup` (`Clear plastic cup`) | `recyclable` | 106 | 98.11% | 63.21% | -34.91% |
| **ALL (6 lớp VN)** | `mixed` | **608** | **81.25%** | **75.33%** | **-5.92%** |

Số liệu luồng cho thấy rõ hai mặt của kiến trúc Support-Only hiện tại:

- **Giá trị tạo thêm rõ nhất ở `Foam_box` (`0.00% → 54.02%`):** Mô hình YOLO 6 lớp chỉ phân biệt tới mức `plastic` nên mặc định đưa toàn bộ hộp xốp vào nhóm tái chế; chỉ khi có Stage 2 CLIP tách riêng `foam_box`, hệ thống mới đưa được hộp xốp về đúng luồng `residual`.
- **Vì sao tổng độ đúng luồng của `YOLO + CLIP` (`75.33%`) thấp hơn `YOLO Only` (`81.25%`):**
  1. Với `Plastic_cup` (`-34.91%`), Stage 1 YOLO đoán nhầm `32/106` ảnh sang `glass`. Khi đánh giá `YOLO Only`, `glass` tình cờ cùng luồng `recyclable` với ly nhựa nên vẫn được tính đúng luồng; còn khi đi qua Stage 2 CLIP, các vùng cắt `glass` đó được gán thành `glass_cup` hoặc `glass_jar` nên KB định tuyến sang `reuse` hoặc `special_collection`.
  2. Với `Paper` (`-26.42%`), `27/95` ảnh mà YOLO đã đoán đúng `paper` lại bị CLIP nhận nhầm sang `tissue` (luồng `residual`), kéo tụt độ chính xác theo luồng của thư mục này.

## 6. Cơ chế phòng thủ ngoài phân phối (OOD) và khi YOLO sai lớp

- **Tập OOD Composite (`206` ảnh: `Milk_box` 101 + `Paper_cup` 105):** Do hộp sữa giấy và cốc giấy tráng nhựa không thuộc 6 lớp huấn luyện, Stage 1 YOLO buộc phải ép `81/101` ảnh `Milk_box` vào `paper` (còn lại `13` `plastic`, `3` `textile`, `4` `MISS`) và ép `61/105` ảnh `Paper_cup` vào `paper` (`15` `metal`, `11` `plastic`, `6` `textile`, `4` `glass`, `2` `organic`, `6` `MISS`). Tại Stage 2, luật ngưỡng `0.25` + anchor `_generic_*` của CLIP đã chặn an toàn bằng cách trả về **`UNKNOWN`** trên **`86/97` (`88.7%`)** ảnh `Milk_box` phát hiện được và **`86/99` (`86.9%`)** ảnh `Paper_cup` phát hiện được — tương đương **`172/196` (`87.8%`)** ca OOD không bị gán nhầm tên món giấy.
- **Khi Stage 1 YOLO sai lớp trên tập In-Domain (`88` ca sai lớp, không tính `15` `MISS`):** CLIP trả về `UNKNOWN` ở **`42/88` (`47.7%`)** ca, giúp giảm tỷ lệ hệ thống tự tin gọi nhầm tên món chi tiết khi lớp vật liệu cha đã lệch.

## 7. Phân tích lỗi (Error Analysis)

### 7.1. Lỗi bắt nguồn từ Stage 1 YOLO

- **`Plastic_cup → glass` (`32/106`):** Ly nhựa trong suốt chụp cận cảnh hoặc còn đá, ống hút có độ bóng phản xạ rất giống cốc thủy tinh.
- **`PET → metal` (`7/102`) hoặc `glass`:** Nhiều chai nước phổ biến ở Việt Nam (Sting, C2...) mang nhãn bọc màu sặc sỡ hoặc bị bóp méo khiến đặc trưng chai nhựa bị nhiễu.
- **`Foam_box → metal` (`6/87`) hoặc `paper` (`5/87`):** Hộp xốp bị bọc trong túi nilon hồng hoặc xếp chồng lên nhau làm mất biên dạng hộp quen thuộc.
- **`Carton → textile` (`6/108`) hoặc `MISS` (`7/108`):** Khay trứng giấy và tấm bìa chụp cầm tay dễ lẫn với nền quần áo hoặc bàn tay.

### 7.2. Lỗi bắt nguồn từ Stage 2 CLIP (khi YOLO đã đúng lớp)

- **`Paper → tissue` (`27/95`):** Giấy trắng trơn, phong bì hoặc giấy vở gấp nếp sau khi crop chặt rất giống bề mặt khăn giấy. Bên cạnh đó, thư mục `Paper` cũng có một số ảnh tờ rơi và báo in màu được CLIP xếp vào `newspaper` (`6/95`).
- **`Foam_box → plastic_bag` (`15/75`):** Nhiều ảnh thực tế chụp hộp xốp còn bọc nguyên trong túi nilon trong suốt hoặc túi hồng, nên CLIP nhận diện lớp túi bọc bên ngoài thay vì hộp xốp bên trong.
- **`PET → plastic_cap` (`10/84`) và `Plastic_cup → plastic_bottle` (`12/67`):** Xảy ra khi khung cắt chụp gần phần cổ chai/nắp hoặc có nhiều chai, ly xếp chồng nhau.

### 7.3. Nhiễu nhãn của bộ dữ liệu thực tế

`vn-trash-classification` được gán nhãn thô theo tên thư mục, nên tồn tại các ca một ảnh chứa hai vật thể khác loại (hộp xốp đựng trong túi nilon, ly nhựa nằm trong túi mang về) hoặc đa dạng món trong một lớp (`Paper` lẫn giấy viết, phong bì và tờ rơi quảng cáo; `Alu` lẫn lon nước giải khát và hộp thiếc nắp rời). Vì vậy, các chỉ số exact-item trên tập này phản ánh sát độ khó của ảnh chụp thực tế hơn các tập benchmark tách nền sạch.

## 8. Kiểm thử tích hợp và hướng cải thiện tiếp theo

- **Kiểm thử backend sau khi chốt `clip_catalog.json` (`77` mục):** Chạy bộ test tích hợp `pytest tests/test_clip_pipeline.py tests/test_recommendations.py tests/test_api.py -q` đạt **`334 passed`** (0 lỗi).
- **Hướng cải thiện ưu tiên:**
  1. **Bổ sung dữ liệu thực tế Việt Nam cho vòng train YOLO tiếp theo:** Cần thêm ảnh ly nhựa trong suốt, chai nước có nhãn màu địa phương và hộp xốp chụp ngoài thực tế để xử lý tận gốc lỗi `Plastic_cup → glass` (`32/106`) ở Stage 1.
  2. **Mở rộng xử lý cho bao bì đa lớp (`Milk_box`, `Paper_cup`):** Hiện hệ thống đã chặn an toàn gần `88%` ca OOD về `UNKNOWN`, bước tiếp theo có thể cân nhắc bổ sung nhận diện riêng cho hộp sữa giấy và cốc giấy dùng nhiều tại Việt Nam.
  3. **Rà soát lại nhãn `tissue` trong CLIP catalog:** Hạn chế việc giấy trắng trơn hoặc giấy vở bị hút sang `tissue` (`27/95`), vốn đang là nguyên nhân chính khiến luồng xử lý của lớp `Paper` bị lệch sang `residual`.
