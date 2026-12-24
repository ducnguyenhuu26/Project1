r"""Generate standalone Google Colab/Kaggle GPU benchmark notebook `ml/notebooks/eval_v2_clean.ipynb`.

Fixes all 8 methodological & implementation flaws found in the earlier evaluation notebook:
1. Honest `unknown_object -> stream_id = "unknown"` (NEVER falls back to `recyclable`).
2. Stratified 50/50 `dev` / `held_out` split per `(dataset, folder)` (reports Full vs Held-Out stability).
3. Fixed KB-aligned ground-truth streams in `AK_SPEC` & `VN_OOD` (e.g. `styrofoam_cups` -> `residual`,
   `plastic_straws` -> `residual`, `plastic_trash_bags` -> `special_collection`, `paper_cup` -> `special_collection`).
4. Fair `4. Soft-Prior + Unknown Gate` method applying the exact same per-class rejection threshold.
5. Single-pass YOLO inference at `conf=0.15` splitting Primary (>=0.35) + Recovery (0.15-0.35, top 3),
   with `merge_organic_clusters` on Primary boxes + dedicated Table 3 evaluating Tier-1 Recovery.
6. Explicit `In-Domain Unknown Rate (%)`, `Matched Coverage (%)`, `Stream Precision (when Matched)`,
   `E2E Stream Recall`, `Safe OOD Stream Rate (%)`, and `w2w` (wrong-to-wrong override count).
7. Explicit `False Hint Rate (%)` and `False Hazard Hint Rate (%)` on In-Domain images.
8. Guard & Anchor Ablation (Table 2) centered on ACTUAL Production (`Y = 0.85`), including
   `P7. No Unknown Gate (Always-On, Y = 0.85)` and pairwise exact McNemar tests (`P0 vs P1`, `P0 vs P7`).

Reads `backend/` dynamically and writes ONLY `ml/notebooks/eval_v2_clean.ipynb`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_PATH = ROOT / "ml" / "notebooks" / "eval_v2_clean.ipynb"

sys.path.insert(0, str(ROOT))
from backend.clip_classifier import (  # noqa: E402
    CATEGORY_MIN_RAW,
    CROSS_HINT_MARGIN,
    CROSS_HINT_MIN_RAW,
    CROSS_HINT_NW_MARGIN,
    DUAL_SCALE_CTX_WEIGHT,
    DUAL_SCALE_TIGHT_WEIGHT,
    OVERRIDE_MARGIN,
    OVERRIDE_MAX_YOLO_CONF,
    OVERRIDE_MIN_RAW,
    OVERRIDE_NW_MARGIN,
    YOLO_SIX_CLASSES,
)
from backend.quick_advice import build_quick_card  # noqa: E402
from backend.recommendations import OBJECTS  # noqa: E402

catalog_data = json.loads((ROOT / "backend" / "clip_catalog.json").read_text(encoding="utf-8"))
catalog_json_str = json.dumps(catalog_data, ensure_ascii=False, indent=2)

# Verify every catalog kb_object exists in OBJECTS and compute authoritative KB streams
object_to_stream: dict[str, str] = {}
for oid, obj in OBJECTS.items():
    cat = obj["category_id"]
    card = build_quick_card(
        object_id=oid,
        category_id=cat,
        match_status="matched",
        source="detected",
        detected_category_id=cat,
    )
    object_to_stream[oid] = card["stream_id"]
object_to_stream_str = json.dumps(object_to_stream, ensure_ascii=False, indent=2)

# YOLO-only coarse baseline streams (explicitly `coarse_only`, NOT `unknown_object`)
yolo_coarse_stream: dict[str, str] = {}
for cat in sorted(YOLO_SIX_CLASSES):
    yolo_coarse_stream[cat] = build_quick_card(
        object_id=None,
        category_id=cat,
        match_status="coarse_only",
        source="detected",
        detected_category_id=cat,
    )["stream_id"]
yolo_coarse_stream_str = json.dumps(yolo_coarse_stream, ensure_ascii=False, indent=2)

unknown_stream = build_quick_card(
    object_id=None,
    category_id="metal",
    match_status="unknown_object",
    source="detected",
    detected_category_id="metal",
)["stream_id"]
assert unknown_stream == "unknown", f"Expected UNKNOWN_STREAM='unknown', got {unknown_stream!r}"

category_min_raw_str = json.dumps(CATEGORY_MIN_RAW, ensure_ascii=False)

cells: list[dict] = []


def md(text: str) -> None:
    lines = text.strip("\n").split("\n")
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in lines[:-1]] + [lines[-1]],
    })


def code(src: str) -> None:
    lines = src.strip("\n").split("\n")
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines[:-1]] + [lines[-1]],
    })


md("""
# SOICTERRA — Clean Evaluation v2 (`ViT-B-32` + `Unknown-Gated Override`, Honest `UNKNOWN` Stream)

Notebook này được viết lại để **khắc phục toàn bộ 8 lỗi/thiếu sót** của bản evaluate cũ và **khớp 100% với code production hiện tại** (`backend/quick_advice.py`, `backend/clip_classifier.py`, `backend/services.py`):

1. **Xử lý `UNKNOWN` trung thực:** `unknown_object -> stream_id = "unknown"` (không còn rơi về `recyclable`). Báo tách bạch `Matched Coverage (%)`, `In-Domain Unknown Rate (%)`, `Stream Precision (when Matched)`, `E2E Stream Recall`, và **`Safe OOD Stream Rate (%)`**.
2. **Tách phân tầng 50/50 `dev` / `held_out`** theo từng `(dataset, folder)` để kiểm tra độ ổn định (Bảng 4).
3. **Sửa lỗi gán nhãn luồng chuẩn:** `styrofoam_cups` → `residual`, `plastic_straws` → `residual`, `plastic_trash_bags` → `special_collection`, `paper_cup` → `special_collection` (dùng 4-tuple tường minh trong `AK_SPEC`). *(Ghi chú: `tea_bags` giữ `expected_cls = "organic"` và `expected_stream = "organic"` để tương đương phạm vi 6 lớp YOLO, dù trong KB 201 món `tea_bag` là túi lọc hỗn hợp `residual`.)*
4. **So sánh công bằng với `Soft-Prior`:** bổ sung phương án **`4. Soft-Prior + Unknown Gate`** áp dụng cùng ngưỡng từ chối `min_raw` / `_generic_*` như các phương án khác.
5. **Bám sát luồng YOLO thật:** chạy 1 lượt `conf = 0.15`, tách `Primary (≥ 0.35)` + `Recovery (0.15–0.35, tối đa 3 box)`, áp dụng `merge_organic_clusters` trên `Primary`, và có **Bảng 3 riêng đo `Tier-1 Recovery`**.
6. **Theo dõi đủ lỗi ẩn:** đếm thêm **`w2w`** (override từ sai sang vẫn sai lớp khác), **`False Hint Rate (%)`** và **`False Hazard Hint Rate (%)`** trên ảnh In-Domain.
7. **Bảng 2 Ablation đặt đúng tâm Production (`Y = 0.85`):** gồm cả `P7. No Unknown Gate (Always-On, Y = 0.85)` và **kiểm định McNemar bắt cặp** (`P0 vs P1`, `P0 vs P7`).
8. **Xuất 4 biểu đồ tiếng Việt + `REPORT_TABLES_V2.md` + `eval_v2_clean_report.zip`**.
9. **Grid Search chống rò rỉ dữ liệu (`dev` 50% → khóa tham số → kiểm chứng độc lập `held_out` 50%):** quét vector hóa toàn bộ **1.380 tổ hợp hợp lệ** cho Stage 2A/2B (`min_raw`, `textile_offset`, `T`, `M`, `Y`) và lưới phụ **28 tổ hợp** cho Stage 2C (`T_hint`, `M_hint`) chỉ trên `dev` (50%), kiểm định đối khớp chính xác với `_run_spec`, chọn các điểm Pareto, đo độ nhạy 1 chiều quanh Production, kiểm định McNemar trên `held_out` (50%), vẽ `fig4_grid_search_pareto_v2.png` và lưu cache điểm `stage2_score_cache_v2.npz` (không dùng pickle).
""")

md("## Cell 1 — Cài đặt, hằng số Production & nhúng `clip_catalog.json` (`77` mục)")

code(f"""
!pip install -q ultralytics open-clip-torch kagglehub scipy pandas numpy matplotlib tqdm timm

import gc, json, math, random, re, urllib.request, warnings, zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy.stats import binomtest
from tqdm.auto import tqdm
from ultralytics import YOLO

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

# ===================== CẤU HÌNH PRODUCTION (ĐỒNG BỘ BACKEND) =====================
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

MOSTAFA_MAX_PER_CLS = 300        # 300/thư mục * 10 = ~3,000 ảnh (+300 battery OOD)
ALISTAIRKING_MAX_PER_CLS = 100   # 100/thư mục * 30 = ~3,000 ảnh (28 In-Domain + 2 OOD)
REALWASTE_MAX_PER_CLS = 250      # 250/thư mục * 8  = ~2,000 ảnh (+250 misc OOD)
VN_SPLIT = "test"                # 608 In-Domain + 206 OOD

STATIC_CONF = 0.35
RECOVERY_CONF = 0.15
MAX_RECOVERY = 3
RECOVERY_MIN_RAW = 0.28
IMGSZ = 640
BATCH_SIZE = 64 if torch.cuda.is_available() else 16
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLIP_TEMP = 65.0
DUAL_TIGHT_PAD, DUAL_CTX_PAD = 0.06, 0.24
DUAL_TIGHT_W, DUAL_CTX_W = {DUAL_SCALE_TIGHT_WEIGHT}, {DUAL_SCALE_CTX_WEIGHT}

CLASSES_6 = ["plastic", "paper", "metal", "glass", "organic", "textile"]
CLASSES_6_SET = set(CLASSES_6)
CATEGORY_MIN_RAW = {category_min_raw_str}

OVERRIDE_MIN_RAW = {OVERRIDE_MIN_RAW}
OVERRIDE_MARGIN = {OVERRIDE_MARGIN}
OVERRIDE_NW_MARGIN = {OVERRIDE_NW_MARGIN}
OVERRIDE_MAX_YOLO_CONF = {OVERRIDE_MAX_YOLO_CONF}

CROSS_HINT_MIN_RAW = {CROSS_HINT_MIN_RAW}
CROSS_HINT_MARGIN = {CROSS_HINT_MARGIN}
CROSS_HINT_NW_MARGIN = {CROSS_HINT_NW_MARGIN}

SOFT_PRIOR_ALPHA = 0.025
IMG_EXTS = {{".jpg", ".jpeg", ".png", ".webp", ".bmp"}}

random.seed(SEED)
np.random.seed(SEED)

OUT_DIR = Path("eval_v2_clean_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLIP_CATALOG = json.loads(r'''{catalog_json_str}''')
CATALOG_ITEMS = CLIP_CATALOG["items"]
for row in CATALOG_ITEMS:
    row.setdefault("role", "kb_object" if row.get("is_waste", True) else "non_waste")

OBJECT_TO_STREAM = json.loads(r'''{object_to_stream_str}''')
YOLO_COARSE_STREAM = json.loads(r'''{yolo_coarse_stream_str}''')
UNKNOWN_STREAM = "{unknown_stream}"
assert UNKNOWN_STREAM == "unknown", f"UNKNOWN_STREAM must be 'unknown', got {{UNKNOWN_STREAM!r}}"

HAZARDOUS_OOD_IDS = {{
    it["id"] for it in CATALOG_ITEMS if it.get("is_hazardous_override", False)
}}
GENERIC_BY_CAT = {{
    it["category_id"]: i for i, it in enumerate(CATALOG_ITEMS) if it["role"] == "generic_anchor"
}}
WASTE_INDICES = [i for i, it in enumerate(CATALOG_ITEMS) if it["role"] == "kb_object"]
WASTE_6_INDICES = [
    i for i in WASTE_INDICES if CATALOG_ITEMS[i]["category_id"] in CLASSES_6_SET
]
WASTE_BY_CAT = {{
    c: [i for i in WASTE_INDICES if CATALOG_ITEMS[i]["category_id"] == c] for c in CLASSES_6
}}
NON_WASTE_INDICES = [
    i for i, it in enumerate(CATALOG_ITEMS) if not it.get("is_waste", True)
]

print(f"Device: {{DEVICE}} | Model: {{CLIP_MODEL}}/{{CLIP_PRETRAINED}}")
print(f"Catalog: {{len(CATALOG_ITEMS)}} mục | 6-class: {{len(WASTE_6_INDICES)}} | total kb_object: {{len(WASTE_INDICES)}}")
print(f"UNKNOWN_STREAM={{UNKNOWN_STREAM!r}} | OVERRIDE_MAX_YOLO_CONF={{OVERRIDE_MAX_YOLO_CONF}} | Hazardous OOD={{len(HAZARDOUS_OOD_IDS)}}")
print("CATEGORY_MIN_RAW:", CATEGORY_MIN_RAW)
print("YOLO_COARSE_STREAM (chỉ dùng cho Baseline 1):", YOLO_COARSE_STREAM)
""")

md("## Cell 2 — Nạp 4 bộ dữ liệu (sửa nhãn luồng chuẩn), chia 50/50 `dev`/`held_out` & chạy YOLO 1 lượt (`conf=0.15`)")

code("""
import kagglehub

def find_best_pt() -> Path:
    for cand in [
        Path("best.pt"),
        Path("weights/models/wastewise_yolo26s_v8_fresh_2t4/best.pt"),
        Path("weights/models/wastewise-yolo26s-v10/best.pt"),
        Path("/content/best.pt"),
    ]:
        if cand.is_file():
            return cand
    for root in [Path("/kaggle/input"), Path("/content/drive/MyDrive"), Path("/content")]:
        if root.exists():
            hits = sorted(root.rglob("best.pt"))
            if hits:
                return hits[0]
    try:
        from google.colab import files
        uploaded = files.upload()
        for fn in uploaded:
            if fn.endswith(".pt"):
                return Path(fn)
    except Exception:
        pass
    raise FileNotFoundError("Hãy upload file best.pt của YOLO26s v8!")

BEST_PT = find_best_pt().resolve()
yolo = YOLO(str(BEST_PT))
print("YOLO v8:", BEST_PT)

def _cap_df(df: pd.DataFrame, max_per_cls: int | None) -> pd.DataFrame:
    if max_per_cls is None or len(df) == 0:
        return df.reset_index(drop=True)
    return df.groupby("folder", group_keys=False).apply(
        lambda g: g.sample(n=min(len(g), max_per_cls), random_state=SEED)
    ).reset_index(drop=True)

def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")

def _assign_stratified_split(df: pd.DataFrame, seed: int = SEED) -> pd.Series:
    rng = np.random.default_rng(seed)
    split = np.empty(len(df), dtype=object)
    for (_, _), grp in df.groupby(["dataset", "folder"], sort=True):
        idxs = grp.index.to_numpy().copy()
        rng.shuffle(idxs)
        half = len(idxs) // 2
        split[idxs[:half]] = "dev"
        split[idxs[half:]] = "held_out"
    return pd.Series(split, index=df.index, name="eval_split")

# 1) mostafaabla/garbage-classification
mb_root = Path(kagglehub.dataset_download("mostafaabla/garbage-classification"))
MB_IN = {
    "plastic": "plastic", "paper": "paper", "cardboard": "paper", "metal": "metal",
    "white_glass": "glass", "green_glass": "glass", "brown_glass": "glass",
    "biological": "organic", "clothes": "textile", "shoes": "textile",
}
mb_rows = []
for p in sorted(mb_root.rglob("*")):
    if not (p.is_file() and p.suffix.lower() in IMG_EXTS):
        continue
    fk = _norm_key(p.parent.name)
    if fk in MB_IN:
        ec = MB_IN[fk]
        mb_rows.append({
            "dataset": "mostafaabla", "path": str(p), "folder": fk, "role": "IN_DOMAIN",
            "expected_cls": ec, "expected_kbs": "", "expected_stream": YOLO_COARSE_STREAM[ec],
        })
    elif fk == "battery":
        mb_rows.append({
            "dataset": "mostafaabla", "path": str(p), "folder": fk, "role": "OOD",
            "expected_cls": "battery", "expected_kbs": "battery_aa", "expected_stream": "hazardous",
        })
df_mb = _cap_df(pd.DataFrame(mb_rows), MOSTAFA_MAX_PER_CLS)

# 2) vn-trash-classification (Test/ 608 In-Domain + 206 OOD)
vn_root = Path(kagglehub.dataset_download("mrgetshjtdone/vn-trash-classification"))
VN_IN = {
    "pet": ("plastic", "plastic_bottle", "recyclable"),
    "plastic_cup": ("plastic", "plastic_cup", "recyclable"),
    "foam_box": ("plastic", "foam_box", "residual"),
    "carton": ("paper", "cardboard", "recyclable"),
    "paper": ("paper", "paper_sheet", "recyclable"),
    "alu": ("metal", "aluminum_can", "recyclable"),
}
VN_OOD = {
    "milk_box": ("composite_packaging", "milk_carton", "special_collection"),
    "paper_cup": ("composite_packaging", "paper_cup", "special_collection"),
}
vn_rows = []
for p in sorted(vn_root.rglob("*")):
    if not (p.is_file() and p.suffix.lower() in IMG_EXTS):
        continue
    parts_low = [x.lower() for x in p.relative_to(vn_root).parts[:-1]]
    if VN_SPLIT not in parts_low:
        continue
    fk = _norm_key(p.parent.name)
    if fk in VN_IN:
        ec, ek, es = VN_IN[fk]
        vn_rows.append({
            "dataset": "vn_test", "path": str(p), "folder": fk, "role": "IN_DOMAIN",
            "expected_cls": ec, "expected_kbs": ek, "expected_stream": es,
        })
    elif fk in VN_OOD:
        ec, ek, es = VN_OOD[fk]
        vn_rows.append({
            "dataset": "vn_test", "path": str(p), "folder": fk, "role": "OOD",
            "expected_cls": ec, "expected_kbs": ek, "expected_stream": es,
        })
df_vn = pd.DataFrame(vn_rows)

# 3) alistairking real_world (28 In-Domain + 2 OOD) — 4-tuple tường minh khớp KB
ak_root = Path(kagglehub.dataset_download("alistairking/recyclable-and-household-waste-classification"))
AK_SPEC = {
    # In-catalog (stream lấy trực tiếp từ OBJECT_TO_STREAM để khớp conservative_default_answers)
    "plastic_water_bottles": ("IN_DOMAIN", "plastic", ["plastic_bottle"], OBJECT_TO_STREAM["plastic_bottle"]),
    "plastic_soda_bottles": ("IN_DOMAIN", "plastic", ["plastic_bottle"], OBJECT_TO_STREAM["plastic_bottle"]),
    "plastic_shopping_bags": ("IN_DOMAIN", "plastic", ["plastic_bag"], OBJECT_TO_STREAM["plastic_bag"]),
    "plastic_food_containers": ("IN_DOMAIN", "plastic", ["takeout_plastic_box"], OBJECT_TO_STREAM["takeout_plastic_box"]),
    "plastic_detergent_bottles": ("IN_DOMAIN", "plastic", ["shampoo_bottle"], OBJECT_TO_STREAM["shampoo_bottle"]),
    "disposable_plastic_cutlery": ("IN_DOMAIN", "plastic", ["plastic_cutlery"], OBJECT_TO_STREAM["plastic_cutlery"]),
    "styrofoam_food_containers": ("IN_DOMAIN", "plastic", ["foam_box"], OBJECT_TO_STREAM["foam_box"]),
    "aluminum_soda_cans": ("IN_DOMAIN", "metal", ["aluminum_can"], OBJECT_TO_STREAM["aluminum_can"]),
    "aluminum_food_cans": ("IN_DOMAIN", "metal", ["aluminum_can"], OBJECT_TO_STREAM["aluminum_can"]),
    "steel_food_cans": ("IN_DOMAIN", "metal", ["aluminum_can"], OBJECT_TO_STREAM["aluminum_can"]),
    "cardboard_boxes": ("IN_DOMAIN", "paper", ["cardboard"], OBJECT_TO_STREAM["cardboard"]),
    "cardboard_packaging": ("IN_DOMAIN", "paper", ["cardboard"], OBJECT_TO_STREAM["cardboard"]),
    "office_paper": ("IN_DOMAIN", "paper", ["paper_sheet"], OBJECT_TO_STREAM["paper_sheet"]),
    "newspaper": ("IN_DOMAIN", "paper", ["newspaper"], OBJECT_TO_STREAM["newspaper"]),
    "magazines": ("IN_DOMAIN", "paper", ["newspaper"], OBJECT_TO_STREAM["newspaper"]),
    "glass_beverage_bottles": ("IN_DOMAIN", "glass", ["glass_bottle"], OBJECT_TO_STREAM["glass_bottle"]),
    "glass_food_jars": ("IN_DOMAIN", "glass", ["glass_jar"], OBJECT_TO_STREAM["glass_jar"]),
    "food_waste": ("IN_DOMAIN", "organic", ["leftover_food"], OBJECT_TO_STREAM["leftover_food"]),
    "eggshells": ("IN_DOMAIN", "organic", ["eggshell"], OBJECT_TO_STREAM["eggshell"]),
    "coffee_grounds": ("IN_DOMAIN", "organic", ["coffee_grounds"], OBJECT_TO_STREAM["coffee_grounds"]),
    "clothing": ("IN_DOMAIN", "textile", ["old_tshirt", "denim_jeans"], OBJECT_TO_STREAM["old_tshirt"]),
    "shoes": ("IN_DOMAIN", "textile", ["old_shoes"], OBJECT_TO_STREAM["old_shoes"]),
    # Unseen-in-catalog (stream tường minh khớp KB — KHÔNG còn fallback nhầm về recyclable!)
    "plastic_cup_lids": ("IN_DOMAIN", "plastic", [], "special_collection"),
    "plastic_straws": ("IN_DOMAIN", "plastic", [], "residual"),
    "plastic_trash_bags": ("IN_DOMAIN", "plastic", [], "special_collection"),
    "styrofoam_cups": ("IN_DOMAIN", "plastic", [], "residual"),
    "glass_cosmetic_containers": ("IN_DOMAIN", "glass", [], "special_collection"),
    "tea_bags": ("IN_DOMAIN", "organic", [], "organic"),
    # OOD
    "paper_cups": ("OOD", "composite_packaging", ["paper_cup"], "special_collection"),
    "aerosol_cans": ("OOD", "chemical_container", ["aerosol_can"], "hazardous"),
}
ak_rows = []
for p in sorted(ak_root.rglob("*")):
    if not (p.is_file() and p.suffix.lower() in IMG_EXTS):
        continue
    parts_n = [_norm_key(x) for x in p.relative_to(ak_root).parts[:-1]]
    if "real_world" not in parts_n and "realworld" not in parts_n:
        continue
    hit = next((pt for pt in reversed(parts_n) if pt in AK_SPEC), None)
    if hit is None:
        continue
    role, ec, kbs, es = AK_SPEC[hit]
    ak_rows.append({
        "dataset": "ak_rw", "path": str(p), "folder": hit, "role": role,
        "expected_cls": ec, "expected_kbs": "|".join(kbs), "expected_stream": es,
    })
df_ak = _cap_df(pd.DataFrame(ak_rows), ALISTAIRKING_MAX_PER_CLS)

# 4) RealWaste (8 In-Domain + miscellaneous_trash OOD)
rw_root = None
try:
    rw_root = Path(kagglehub.dataset_download("joebeachcapital/realwaste"))
except Exception as exc:
    print(f"RealWaste kagglehub lỗi ({exc}); tải từ UCI...")
    rz, rd = Path("rw_uci.zip"), Path("rw_uci")
    if not rd.exists():
        urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/908/realwaste.zip", rz)
        with zipfile.ZipFile(rz) as zf:
            zf.extractall(rd)
        for inner in list(rd.rglob("*.zip")):
            with zipfile.ZipFile(inner) as zf:
                zf.extractall(inner.parent)
    rw_root = rd

RW_IN = {
    "plastic": "plastic", "paper": "paper", "cardboard": "paper", "metal": "metal",
    "glass": "glass", "food_organics": "organic", "vegetation": "organic", "textile_trash": "textile",
}
rw_rows = []
for p in sorted(rw_root.rglob("*")):
    if not (p.is_file() and p.suffix.lower() in IMG_EXTS):
        continue
    fk = _norm_key(p.parent.name)
    if fk in RW_IN:
        ec = RW_IN[fk]
        rw_rows.append({
            "dataset": "realwaste", "path": str(p), "folder": fk, "role": "IN_DOMAIN",
            "expected_cls": ec, "expected_kbs": "", "expected_stream": YOLO_COARSE_STREAM[ec],
        })
    elif "miscellaneous" in fk:
        rw_rows.append({
            "dataset": "realwaste", "path": str(p), "folder": fk, "role": "OOD",
            "expected_cls": "misc_ood", "expected_kbs": "", "expected_stream": "OOD",
        })
df_rw = _cap_df(pd.DataFrame(rw_rows), REALWASTE_MAX_PER_CLS)

df_eval = pd.concat([df_mb, df_vn, df_ak, df_rw], ignore_index=True)
df_eval["eval_split"] = _assign_stratified_split(df_eval, seed=SEED)
print("Tổng hợp 4 bộ dữ liệu & split 50/50:")
print(df_eval.groupby(["dataset", "role", "eval_split"]).size().to_string())

# Hàm hậu xử lý hình học đồng bộ backend/services.py
def _box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0

def _boxes_close(a: list[float], b: list[float], iou_thr: float = 0.15, prox: float = 0.18) -> bool:
    if _box_iou(a, b) >= iou_thr:
        return True
    scale = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1.0)
    m = prox * scale
    return not (a[2] + m < b[0] or b[2] + m < a[0] or a[3] + m < b[1] or b[3] + m < a[1])

def merge_organic_boxes(dets: list[tuple[str, float, list[float]]]) -> list[tuple[str, float, list[float]]]:
    organic = [d for d in dets if d[0] == "organic"]
    if len(organic) <= 1:
        return list(dets)
    others = [d for d in dets if d[0] != "organic"]
    visited = [False] * len(organic)
    merged = []
    for i in range(len(organic)):
        if visited[i]:
            continue
        stack, comp = [i], []
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(organic[cur])
            for j in range(len(organic)):
                if not visited[j] and _boxes_close(organic[cur][2], organic[j][2]):
                    visited[j] = True
                    stack.append(j)
        if len(comp) == 1:
            merged.append(comp[0])
        else:
            union = [
                min(x[2][0] for x in comp), min(x[2][1] for x in comp),
                max(x[2][2] for x in comp), max(x[2][3] for x in comp),
            ]
            merged.append(("organic", max(x[1] for x in comp), union))
    return others + merged

# Chạy YOLO26s v8 đúng 1 lượt ở conf=RECOVERY_CONF (0.15), tách Primary (>=0.35) & Recovery (0.15-0.35, max 3)
y_cls, y_conf, y_box, y_rec = [], [], [], []
paths = df_eval["path"].tolist()
for start in tqdm(range(0, len(paths), 64), desc="Cache YOLO v8 (Primary + Recovery)"):
    chunk = paths[start:start + 64]
    imgs, valid_pos = [], []
    for pos, p in enumerate(chunk):
        try:
            imgs.append(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
            valid_pos.append(pos)
        except Exception:
            pass
    out_map = {}
    if imgs:
        preds = yolo.predict(
            source=imgs, imgsz=IMGSZ, conf=RECOVERY_CONF, verbose=False,
            device=0 if DEVICE == "cuda" else "cpu",
        )
        for pos, res in zip(valid_pos, preds):
            b = res.boxes
            primary, recovery = [], []
            if b is not None and len(b) > 0:
                confs = b.conf.detach().cpu().numpy()
                clss = b.cls.detach().cpu().numpy().astype(int)
                xyxys = b.xyxy.detach().cpu().numpy()
                for c_id, cf, bx in zip(clss, confs, xyxys):
                    cname = str(yolo.names[int(c_id)]).lower()
                    item = (cname, float(cf), [float(v) for v in bx])
                    if float(cf) >= STATIC_CONF:
                        primary.append(item)
                    elif float(cf) >= RECOVERY_CONF:
                        recovery.append(item)
            primary = merge_organic_boxes(primary)
            recovery.sort(key=lambda d: d[1], reverse=True)
            recovery = recovery[:MAX_RECOVERY]
            if primary:
                # Chọn 1 box đại diện cho benchmark ảnh phân loại đơn vật thể
                bi = max(
                    range(len(primary)),
                    key=lambda idx: primary[idx][1] * math.sqrt(max(1.0, (primary[idx][2][2] - primary[idx][2][0]) * (primary[idx][2][3] - primary[idx][2][1]))),
                )
                out_map[pos] = (primary[bi][0], primary[bi][1], primary[bi][2], [])
            else:
                out_map[pos] = ("MISS", 0.0, None, recovery)
    for pos in range(len(chunk)):
        c, cf, bx, recs = out_map.get(pos, ("MISS", 0.0, None, []))
        y_cls.append(c); y_conf.append(cf); y_box.append(bx); y_rec.append(recs)

df_eval["yolo_cls"] = y_cls
df_eval["yolo_conf"] = y_conf
df_eval["bbox"] = y_box
df_eval["recovery_boxes"] = y_rec
print(f"Primary MISS: {(df_eval['yolo_cls']=='MISS').sum()} ảnh | Có ứng viên Recovery: {df_eval['recovery_boxes'].apply(len).gt(0).sum()} ảnh")
del yolo
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
""")

md("## Cell 3 — Mã hóa Dual-Scale Letterbox CLIP, Engine đánh giá sạch (Bảng 1–4) & Grid Search `dev` (Bảng 5)")

code("""
def crop_rect(image: Image.Image, bbox: list[float], pad_ratio: float) -> Image.Image:
    x1, y1, x2, y2 = bbox
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    left = max(0, int(round(x1 - bw * pad_ratio)))
    top = max(0, int(round(y1 - bh * pad_ratio)))
    right = min(image.width, int(round(x2 + bw * pad_ratio)))
    bottom = min(image.height, int(round(y2 + bh * pad_ratio)))
    return image if (right <= left + 4 or bottom <= top + 4) else image.crop((left, top, right, bottom))

def pad_to_square(crop: Image.Image) -> Image.Image:
    w, h = crop.size
    if w == h:
        return crop
    rgb = crop.convert("RGB")
    px = rgb.load()
    rs, gs, bs = [], [], []
    sx, sy = max(1, w // 32), max(1, h // 32)
    for x in range(0, w, sx):
        for y in (0, h - 1):
            r, g, b = px[x, y]; rs.append(r); gs.append(g); bs.append(b)
    for y in range(0, h, sy):
        for x in (0, w - 1):
            r, g, b = px[x, y]; rs.append(r); gs.append(g); bs.append(b)
    fill = (int(np.median(rs)), int(np.median(gs)), int(np.median(bs)))
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(rgb, ((side - w) // 2, (side - h) // 2))
    return canvas

def encode_text_prototypes(model, tokenizer) -> torch.Tensor:
    with torch.inference_mode():
        protos = []
        for item in CATALOG_ITEMS:
            tok = tokenizer([f"a photo of {t}" for t in item["prompts"]]).to(DEVICE)
            f = F.normalize(model.encode_text(tok), dim=-1)
            protos.append(F.normalize(f.mean(dim=0, keepdim=True), dim=-1).squeeze(0))
        return torch.stack(protos, dim=0)

def encode_primary_and_recovery(model, preprocess, tokenizer, df: pd.DataFrame) -> tuple[np.ndarray, dict[int, list[tuple[str, float, np.ndarray]]]]:
    txt_f = encode_text_prototypes(model, tokenizer)
    sims_mat = np.full((len(df), len(CATALOG_ITEMS)), -1.0, dtype=np.float32)

    # 1) Primary boxes
    valid_idxs = [i for i in range(len(df)) if df.iloc[i]["bbox"] is not None]
    for start in tqdm(range(0, len(valid_idxs), BATCH_SIZE), desc="Encode CLIP Primary"):
        chunk = valid_idxs[start:start + BATCH_SIZE]
        tensors, ok_idx = [], []
        for ri in chunk:
            row = df.iloc[ri]
            try:
                im = ImageOps.exif_transpose(Image.open(row["path"])).convert("RGB")
                tensors.append(preprocess(pad_to_square(crop_rect(im, row["bbox"], DUAL_TIGHT_PAD))))
                tensors.append(preprocess(pad_to_square(crop_rect(im, row["bbox"], DUAL_CTX_PAD))))
                ok_idx.append(ri)
            except Exception:
                continue
        if not ok_idx:
            continue
        batch = torch.stack(tensors, dim=0).to(DEVICE)
        with torch.inference_mode():
            f = F.normalize(model.encode_image(batch), dim=-1)
            fused = F.normalize(DUAL_TIGHT_W * f[0::2] + DUAL_CTX_W * f[1::2], dim=-1)
            sims = (fused @ txt_f.T).float().cpu().numpy()
        for pos, ri in enumerate(ok_idx):
            sims_mat[ri] = sims[pos]

    # 2) Recovery boxes (chỉ chạy trên ảnh MISS có ứng viên Recovery)
    rec_jobs = []
    for ri in range(len(df)):
        recs = df.iloc[ri]["recovery_boxes"]
        if recs:
            for c_name, cf, bx in recs:
                rec_jobs.append((ri, c_name, cf, bx))

    rec_sims_map: dict[int, list[tuple[str, float, np.ndarray]]] = {}
    for start in tqdm(range(0, len(rec_jobs), BATCH_SIZE), desc="Encode CLIP Recovery"):
        chunk = rec_jobs[start:start + BATCH_SIZE]
        tensors, meta = [], []
        for ri, c_name, cf, bx in chunk:
            try:
                im = ImageOps.exif_transpose(Image.open(df.iloc[ri]["path"])).convert("RGB")
                tensors.append(preprocess(pad_to_square(crop_rect(im, bx, DUAL_TIGHT_PAD))))
                tensors.append(preprocess(pad_to_square(crop_rect(im, bx, DUAL_CTX_PAD))))
                meta.append((ri, c_name, cf))
            except Exception:
                continue
        if not meta:
            continue
        batch = torch.stack(tensors, dim=0).to(DEVICE)
        with torch.inference_mode():
            f = F.normalize(model.encode_image(batch), dim=-1)
            fused = F.normalize(DUAL_TIGHT_W * f[0::2] + DUAL_CTX_W * f[1::2], dim=-1)
            sims = (fused @ txt_f.T).float().cpu().numpy()
        for pos, (ri, c_name, cf) in enumerate(meta):
            rec_sims_map.setdefault(ri, []).append((c_name, cf, sims[pos]))

    return sims_mat, rec_sims_map

def _hier_top1(sims: np.ndarray, cat_idx: list[int]) -> tuple[int, float]:
    logits = np.array([float(sims[i]) * CLIP_TEMP for i in cat_idx], dtype=np.float64)
    logits -= logits.max()
    exps = np.exp(logits)
    probs = exps / exps.sum()
    prob_map = {idx: float(probs[p]) for p, idx in enumerate(cat_idx)}
    ranked = sorted(cat_idx, key=lambda idx: float(sims[idx]), reverse=True)
    sp, sbest = {}, {}
    for idx in ranked:
        st = OBJECT_TO_STREAM.get(CATALOG_ITEMS[idx]["id"], "recyclable")
        sp[st] = sp.get(st, 0.0) + prob_map[idx]
        sbest.setdefault(st, idx)
    win_stream = max(sp.items(), key=lambda kv: kv[1])[0]
    top1_idx = sbest[win_stream]
    return top1_idx, float(sims[top1_idx])

def _best_other(sims: np.ndarray, yc: str, pool_indices: list[int]) -> tuple[str | None, str | None, float, bool]:
    cands = [i for i in pool_indices if CATALOG_ITEMS[i]["category_id"] != yc]
    if not cands:
        return None, None, -1.0, False
    bi = max(cands, key=lambda i: float(sims[i]))
    item = CATALOG_ITEMS[bi]
    raw = float(sims[bi])
    ogen = GENERIC_BY_CAT.get(item["category_id"])
    beats_gen = (ogen is None or float(sims[ogen]) < 0.0 or raw >= float(sims[ogen]))
    return item["category_id"], item["id"], raw, beats_gen

def _compute_hint(sims: np.ndarray, yc: str, top1_raw: float, best_in_cat_raw: float, max_nw: float) -> tuple[str | None, bool]:
    oo_cat, oo_oid, oo_raw, oo_gen_ok = _best_other(sims, yc, WASTE_INDICES)
    if oo_cat is None or not oo_gen_ok:
        return None, False
    if (
        oo_raw >= CROSS_HINT_MIN_RAW
        and oo_raw >= top1_raw + CROSS_HINT_MARGIN
        and oo_raw >= best_in_cat_raw + CROSS_HINT_MARGIN
        and (max_nw < 0.0 or oo_raw >= max_nw + CROSS_HINT_NW_MARGIN)
    ):
        return oo_oid, (oo_oid in HAZARDOUS_OOD_IDS)
    return None, False

def _eval_hint_from_state(st: dict, t_hint: float, m_hint: float) -> tuple[str | None, bool]:
    oo_cat, oo_oid, oo_raw, oo_gen_ok = st["oo"]
    if oo_cat is None or not oo_gen_ok:
        return None, False
    if (
        oo_raw >= t_hint
        and oo_raw >= st["top1_raw"] + m_hint
        and oo_raw >= st["best_in_cat_raw"] + m_hint
        and (st["max_nw"] < 0.0 or oo_raw >= st["max_nw"] + CROSS_HINT_NW_MARGIN)
    ):
        return oo_oid, (oo_oid in HAZARDOUS_OOD_IDS)
    return None, False

def precompute_stage2_state(sims_mat: np.ndarray, df: pd.DataFrame) -> list[dict]:
    states = []
    for ri in range(len(df)):
        row = df.iloc[ri]
        yc = row["yolo_cls"]
        if yc == "MISS" or yc not in WASTE_BY_CAT:
            states.append({"detected": False})
            continue
        sims = sims_mat[ri]
        cat_idx = WASTE_BY_CAT[yc]
        best_in_cat_idx = max(cat_idx, key=lambda idx: float(sims[idx]))
        best_in_cat_raw = float(sims[best_in_cat_idx])
        top1_idx, top1_raw = _hier_top1(sims, cat_idx)
        top1_oid = CATALOG_ITEMS[top1_idx]["id"]
        gen_idx = GENERIC_BY_CAT.get(yc)
        gen_sim = float(sims[gen_idx]) if gen_idx is not None else -1.0
        min_raw = CATEGORY_MIN_RAW.get(yc, 0.25)
        is_unk = (top1_raw < min_raw) or (gen_sim >= 0.0 and top1_raw < gen_sim)
        max_nw = max(float(sims[i]) for i in NON_WASTE_INDICES) if NON_WASTE_INDICES else -1.0

        o6_cat, o6_oid, o6_raw, o6_gen_ok = _best_other(sims, yc, WASTE_6_INDICES)
        oo_cat, oo_oid, oo_raw, oo_gen_ok = _best_other(sims, yc, WASTE_INDICES)
        hint_oid, hint_haz = _compute_hint(sims, yc, top1_raw, best_in_cat_raw, max_nw) if is_unk else (None, False)

        # Soft-Prior 6-class fusion: argmax_c (max_sim_in_cat(c) + alpha * yolo_conf * I[c==yc])
        soft_scores = {
            c: max(float(sims[i]) for i in WASTE_BY_CAT[c]) + (SOFT_PRIOR_ALPHA * float(row["yolo_conf"]) if c == yc else 0.0)
            for c in CLASSES_6
        }
        soft_cls = max(soft_scores.items(), key=lambda kv: kv[1])[0]
        soft_cat_idx = WASTE_BY_CAT[soft_cls]
        soft_top1_idx, soft_top1_raw = _hier_top1(sims, soft_cat_idx)
        soft_oid = CATALOG_ITEMS[soft_top1_idx]["id"]
        soft_gen_idx = GENERIC_BY_CAT.get(soft_cls)
        soft_gen_sim = float(sims[soft_gen_idx]) if soft_gen_idx is not None else -1.0
        soft_is_unk = (soft_top1_raw < CATEGORY_MIN_RAW.get(soft_cls, 0.25)) or (soft_gen_sim >= 0.0 and soft_top1_raw < soft_gen_sim)
        soft_best_in_raw = max(float(sims[i]) for i in soft_cat_idx)
        soft_hint_oid, soft_hint_haz = _compute_hint(sims, soft_cls, soft_top1_raw, soft_best_in_raw, max_nw) if soft_is_unk else (None, False)

        states.append({
            "detected": True,
            "is_unk": is_unk,
            "top1_oid": top1_oid,
            "top1_raw": top1_raw,
            "gen_sim": gen_sim,
            "best_in_cat_raw": best_in_cat_raw,
            "max_nw": max_nw,
            "o6": (o6_cat, o6_oid, o6_raw, o6_gen_ok),
            "oo": (oo_cat, oo_oid, oo_raw, oo_gen_ok),
            "hint_oid": hint_oid,
            "hint_haz": hint_haz,
            "soft_cls": soft_cls,
            "soft_oid": soft_oid,
            "soft_is_unk": soft_is_unk,
            "soft_hint_oid": soft_hint_oid,
            "soft_hint_haz": soft_hint_haz,
        })
    return states

def _decide_prediction(row, st: dict, spec: dict) -> dict:
    yc = row["yolo_cls"]
    if not st["detected"]:
        return {
            "pred_cls": "MISS", "pred_kb": "MISS", "is_unk": True,
            "overridden": False, "pred_stream": "MISS",
            "hint_oid": None, "hint_haz": False,
        }
    method = spec["method"]
    if method == "yolo_only":
        return {
            "pred_cls": yc, "pred_kb": "COARSE", "is_unk": False,
            "overridden": False, "pred_stream": YOLO_COARSE_STREAM.get(yc, "OOD"),
            "hint_oid": None, "hint_haz": False,
        }
    custom_2a = ("min_raw_base" in spec and spec["min_raw_base"] is not None)
    custom_2c = ("t_hint" in spec and spec["t_hint"] is not None) or ("m_hint" in spec and spec["m_hint"] is not None)
    if custom_2a:
        mr_base = float(spec["min_raw_base"])
        eff_min_raw = round(mr_base - 0.01, 4) if (spec.get("textile_offset", True) and yc == "textile") else mr_base
        is_unk_2a = (st["top1_raw"] < eff_min_raw) or (st["gen_sim"] >= 0.0 and st["top1_raw"] < st["gen_sim"])
    else:
        is_unk_2a = st["is_unk"]

    def _resolve_hint() -> tuple[str | None, bool]:
        if custom_2a or custom_2c:
            return _eval_hint_from_state(
                st,
                float(spec.get("t_hint", CROSS_HINT_MIN_RAW)),
                float(spec.get("m_hint", CROSS_HINT_MARGIN)),
            )
        return st["hint_oid"], st["hint_haz"]

    if method == "support_only":
        if is_unk_2a:
            h_oid, h_haz = _resolve_hint()
            return {
                "pred_cls": yc, "pred_kb": "UNKNOWN", "is_unk": True,
                "overridden": False, "pred_stream": UNKNOWN_STREAM,
                "hint_oid": h_oid, "hint_haz": h_haz,
            }
        return {
            "pred_cls": yc, "pred_kb": st["top1_oid"], "is_unk": False,
            "overridden": False, "pred_stream": OBJECT_TO_STREAM.get(st["top1_oid"], UNKNOWN_STREAM),
            "hint_oid": None, "hint_haz": False,
        }
    if method == "soft_prior":
        sc, so = st["soft_cls"], st["soft_oid"]
        return {
            "pred_cls": sc, "pred_kb": so, "is_unk": False,
            "overridden": (sc != yc),
            "pred_stream": OBJECT_TO_STREAM.get(so, UNKNOWN_STREAM),
            "hint_oid": None, "hint_haz": False,
        }
    if method == "soft_prior_reject":
        sc, so = st["soft_cls"], st["soft_oid"]
        if st["soft_is_unk"]:
            return {
                "pred_cls": sc, "pred_kb": "UNKNOWN", "is_unk": True,
                "overridden": (sc != yc), "pred_stream": UNKNOWN_STREAM,
                "hint_oid": st["soft_hint_oid"], "hint_haz": st["soft_hint_haz"],
            }
        return {
            "pred_cls": sc, "pred_kb": so, "is_unk": False,
            "overridden": (sc != yc),
            "pred_stream": OBJECT_TO_STREAM.get(so, UNKNOWN_STREAM),
            "hint_oid": None, "hint_haz": False,
        }

    # Unknown-Gated / Always-On Cross-Class Override
    use_unk_gate = spec.get("use_unk_gate", True)
    use_gen = spec.get("use_generic", True)
    use_nw = spec.get("use_nw", True)
    t_other = spec.get("t_other", OVERRIDE_MIN_RAW)
    m_margin = spec.get("m_margin", OVERRIDE_MARGIN)
    nw_margin = spec.get("nw_margin", OVERRIDE_NW_MARGIN)
    t_yconf = spec.get("t_yconf", OVERRIDE_MAX_YOLO_CONF)
    slot = "oo" if spec.get("mode", "6cls_only") == "6cls_plus_ood" else "o6"

    gate_ok = (is_unk_2a if use_unk_gate else True) and (float(row["yolo_conf"]) <= t_yconf)
    if gate_ok:
        oc, ooid, oraw, ogen_ok = st[slot]
        gen_ok = ogen_ok if use_gen else True
        nw_ok = (st["max_nw"] < 0.0 or oraw >= st["max_nw"] + nw_margin) if use_nw else True
        if oc is not None and gen_ok and nw_ok and oraw >= t_other and (oraw - st["best_in_cat_raw"]) >= m_margin:
            return {
                "pred_cls": oc, "pred_kb": ooid, "is_unk": False,
                "overridden": True,
                "pred_stream": OBJECT_TO_STREAM.get(ooid, UNKNOWN_STREAM),
                "hint_oid": None, "hint_haz": False,
            }

    if is_unk_2a:
        h_oid, h_haz = _resolve_hint()
        return {
            "pred_cls": yc, "pred_kb": "UNKNOWN", "is_unk": True,
            "overridden": False, "pred_stream": UNKNOWN_STREAM,
            "hint_oid": h_oid, "hint_haz": h_haz,
        }
    return {
        "pred_cls": yc, "pred_kb": st["top1_oid"], "is_unk": False,
        "overridden": False, "pred_stream": OBJECT_TO_STREAM.get(st["top1_oid"], UNKNOWN_STREAM),
        "hint_oid": None, "hint_haz": False,
    }

def _run_spec(df: pd.DataFrame, states: list[dict], spec: dict) -> tuple[dict, list[dict], list[dict]]:
    datasets = sorted(df["dataset"].unique().tolist())
    per_ds, ood_rows = [], []
    tot_h = tot_u = tot_w2w = tot_in = tot_in_det = tot_in_unk = tot_false_ood = 0
    tot_false_hint = tot_false_haz_hint = 0
    tot_ov_cnt = tot_ov_ok = 0
    tot_ood_det = tot_ood_blk = tot_ood_safe_stream = tot_ood_hint_den = tot_ood_hint_ok = 0
    vn_match = vn_match_ok = vn_stream_ok_e2e = vn_stream_ok_m = vn_n = 0
    ak_match = ak_match_ok = 0
    ak_stream_tots: dict[str, int] = {}
    ak_stream_hits_e2e: dict[str, int] = {}
    ak_stream_tots_m: dict[str, int] = {}
    ak_stream_hits_m: dict[str, int] = {}

    for ds in datasets:
        idx_in = np.where(((df["dataset"] == ds) & (df["role"] == "IN_DOMAIN")).to_numpy())[0]
        base_ok = new_ok = helped = hurt = w2w = false_ood = ov_cnt = ov_ok = 0
        for ri in idx_in:
            row = df.iloc[ri]
            dec = _decide_prediction(row, states[ri], spec)
            ec, yc = row["expected_cls"], row["yolo_cls"]
            b_ok = (yc == ec)
            n_ok = (dec["pred_cls"] == ec)
            base_ok += int(b_ok)
            new_ok += int(n_ok)
            if (not b_ok) and n_ok:
                helped += 1
            elif b_ok and (not n_ok):
                hurt += 1
            elif dec["overridden"] and (not b_ok) and (not n_ok):
                w2w += 1
            if dec["pred_cls"] != "MISS" and dec["pred_cls"] not in CLASSES_6_SET:
                false_ood += 1
            if dec["overridden"]:
                ov_cnt += 1
                ov_ok += int(n_ok)
            if states[ri]["detected"]:
                tot_in_det += 1
                if dec["is_unk"]:
                    tot_in_unk += 1
                if dec["hint_oid"] is not None:
                    tot_false_hint += 1
                    if dec["hint_haz"]:
                        tot_false_haz_hint += 1

            kbs = [k for k in str(row["expected_kbs"]).split("|") if k]
            es = row["expected_stream"]
            is_matched = (not dec["is_unk"]) and dec["pred_kb"] not in {"MISS", "COARSE", "UNKNOWN"}
            if ds == "vn_test":
                vn_n += 1
                if dec["pred_stream"] == es:
                    vn_stream_ok_e2e += 1
                if is_matched or (spec["method"] == "yolo_only" and states[ri]["detected"]):
                    if dec["pred_stream"] == es:
                        vn_stream_ok_m += 1
                if is_matched:
                    vn_match += 1
                    if dec["pred_kb"] in kbs:
                        vn_match_ok += 1
            elif ds == "ak_rw":
                ak_stream_tots[es] = ak_stream_tots.get(es, 0) + 1
                if dec["pred_stream"] == es:
                    ak_stream_hits_e2e[es] = ak_stream_hits_e2e.get(es, 0) + 1
                if is_matched:
                    ak_stream_tots_m[es] = ak_stream_tots_m.get(es, 0) + 1
                    if dec["pred_stream"] == es:
                        ak_stream_hits_m[es] = ak_stream_hits_m.get(es, 0) + 1
                    if kbs:
                        ak_match += 1
                        if dec["pred_kb"] in kbs:
                            ak_match_ok += 1

        n_in = max(1, len(idx_in))
        n_disc = helped + hurt
        p_val = float(binomtest(helped, n_disc, 0.5).pvalue) if n_disc > 0 else None
        per_ds.append({
            "method": spec["label"], "dataset": ds, "n_in": len(idx_in),
            "base_acc_pct": round(base_ok / n_in * 100.0, 2),
            "acc_pct": round(new_ok / n_in * 100.0, 2),
            "delta_pp": round((new_ok - base_ok) / n_in * 100.0, 2),
            "helped": helped, "hurt": hurt, "w2w": w2w, "net": helped - hurt,
            "mcnemar_p": round(p_val, 6) if p_val is not None else None,
            "false_ood_pct": round(false_ood / n_in * 100.0, 2),
        })
        tot_h += helped; tot_u += hurt; tot_w2w += w2w
        tot_in += len(idx_in); tot_false_ood += false_ood
        tot_ov_cnt += ov_cnt; tot_ov_ok += ov_ok

        idx_ood = np.where(((df["dataset"] == ds) & (df["role"] == "OOD")).to_numpy())[0]
        if len(idx_ood) > 0:
            ood_det = ood_blk = ood_safe_st = ood_h_den = ood_h_ok = 0
            for ri in idx_ood:
                row = df.iloc[ri]
                dec = _decide_prediction(row, states[ri], spec)
                if not states[ri]["detected"]:
                    continue
                ood_det += 1
                if dec["is_unk"]:
                    ood_blk += 1
                if dec["pred_stream"] == UNKNOWN_STREAM or dec["pred_stream"] == row["expected_stream"]:
                    ood_safe_st += 1
                kbs = [k for k in str(row["expected_kbs"]).split("|") if k]
                if kbs:
                    ood_h_den += 1
                    if dec["hint_oid"] in kbs:
                        ood_h_ok += 1
            ood_rows.append({
                "method": spec["label"], "dataset": ds,
                "ood_detected": ood_det, "ood_blocked_unknown": ood_blk,
                "ood_block_rate_pct": round(ood_blk / max(1, ood_det) * 100.0, 2),
                "safe_ood_stream_rate_pct": round(ood_safe_st / max(1, ood_det) * 100.0, 2),
                "ood_hint_den": ood_h_den,
                "ood_hint_recall_pct": round(ood_h_ok / max(1, ood_h_den) * 100.0, 2) if ood_h_den else None,
            })
            tot_ood_det += ood_det; tot_ood_blk += ood_blk
            tot_ood_safe_stream += ood_safe_st
            tot_ood_hint_den += ood_h_den; tot_ood_hint_ok += ood_h_ok

    n_disc_tot = tot_h + tot_u
    p_tot = float(binomtest(tot_h, n_disc_tot, 0.5).pvalue) if n_disc_tot > 0 else None
    ratio = round(tot_h / tot_u, 2) if tot_u > 0 else (float("inf") if tot_h > 0 else 0.0)
    ds_acc_map = {r["dataset"]: r["acc_pct"] for r in per_ds}
    ds_delta_map = {r["dataset"]: r["delta_pp"] for r in per_ds}
    in_unk_pct = round(tot_in_unk / max(1, tot_in_det) * 100.0, 2) if tot_in_det else 0.0
    ak_macro_e2e = (
        round(float(np.mean([ak_stream_hits_e2e.get(s, 0) / max(1, ak_stream_tots[s]) * 100.0 for s in sorted(ak_stream_tots)])), 2)
        if ak_stream_tots else 0.0
    )
    ak_macro_matched = (
        round(float(np.mean([ak_stream_hits_m.get(s, 0) / max(1, ak_stream_tots_m[s]) * 100.0 for s in sorted(ak_stream_tots_m)])), 2)
        if ak_stream_tots_m else None
    )

    summary = {
        "method": spec["label"],
        "mb_acc_pct": ds_acc_map.get("mostafaabla", 0.0),
        "vn_acc_pct": ds_acc_map.get("vn_test", 0.0),
        "ak_acc_pct": ds_acc_map.get("ak_rw", 0.0),
        "rw_acc_pct": ds_acc_map.get("realwaste", 0.0),
        "mb_delta_pp": ds_delta_map.get("mostafaabla", 0.0),
        "vn_delta_pp": ds_delta_map.get("vn_test", 0.0),
        "ak_delta_pp": ds_delta_map.get("ak_rw", 0.0),
        "rw_delta_pp": ds_delta_map.get("realwaste", 0.0),
        "macro_4ds_acc_pct": round(float(np.mean(list(ds_acc_map.values()))), 2) if ds_acc_map else 0.0,
        "helped": tot_h, "hurt": tot_u, "w2w": tot_w2w, "net": tot_h - tot_u,
        "help_hurt_ratio": ratio,
        "mcnemar_p": round(p_tot, 6) if p_tot is not None else None,
        "false_ood_pct": round(tot_false_ood / max(1, tot_in) * 100.0, 2),
        "in_unknown_rate_pct": in_unk_pct,
        "matched_coverage_pct": round(100.0 - in_unk_pct, 2),
        "false_hint_rate_pct": round(tot_false_hint / max(1, tot_in_det) * 100.0, 2) if tot_in_det else 0.0,
        "false_hazard_hint_rate_pct": round(tot_false_haz_hint / max(1, tot_in_det) * 100.0, 2) if tot_in_det else 0.0,
        "ood_block_rate_pct": round(tot_ood_blk / max(1, tot_ood_det) * 100.0, 2) if tot_ood_det else None,
        "safe_ood_stream_rate_pct": round(tot_ood_safe_stream / max(1, tot_ood_det) * 100.0, 2) if tot_ood_det else None,
        "ood_hint_den": tot_ood_hint_den,
        "ood_hint_recall_pct": round(tot_ood_hint_ok / max(1, tot_ood_hint_den) * 100.0, 2) if tot_ood_hint_den else None,
        "override_cnt": tot_ov_cnt,
        "override_6cls_prec_pct": round(tot_ov_ok / tot_ov_cnt * 100.0, 2) if tot_ov_cnt else None,
        "vn_prec_matched_pct": round(vn_match_ok / vn_match * 100.0, 2) if vn_match else None,
        "vn_stream_prec_matched_pct": round(vn_stream_ok_m / vn_match * 100.0, 2) if vn_match else None,
        "vn_stream_e2e_acc_pct": round(vn_stream_ok_e2e / max(1, vn_n) * 100.0, 2) if vn_n else None,
        "ak_prec_matched_pct": round(ak_match_ok / ak_match * 100.0, 2) if ak_match else None,
        "ak_macro_stream_matched_pct": ak_macro_matched,
        "ak_macro_stream_e2e_pct": ak_macro_e2e,
    }
    return summary, per_ds, ood_rows

def evaluate_methods(df: pd.DataFrame, states: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    specs = [
        {"label": "1. YOLO26s v8 Only (Baseline)", "method": "yolo_only"},
        {"label": "2. YOLO + CLIP Support-Only", "method": "support_only"},
        {"label": "3. Soft-Prior (a=0.025, No Reject)", "method": "soft_prior"},
        {"label": "4. Soft-Prior + Unknown Gate (Fair)", "method": "soft_prior_reject"},
        {"label": "5. Unknown-Gated (6cls_plus_ood, Y=1.0)", "method": "override", "mode": "6cls_plus_ood", "t_yconf": 1.0},
        {"label": "6. Unknown-Gated (6cls_only — Base, Y=1.0)", "method": "override", "mode": "6cls_only", "t_yconf": 1.0},
        {"label": "7. Unknown-Gated (6cls_only — Prod, Y=0.85)", "method": "override", "mode": "6cls_only", "t_yconf": OVERRIDE_MAX_YOLO_CONF},
    ]
    sums, pds, oods = [], [], []
    for sp in specs:
        s, p, o = _run_spec(df, states, sp)
        sums.append(s); pds.extend(p); oods.extend(o)
    return pd.DataFrame(sums), pd.DataFrame(pds), pd.DataFrame(oods)

def evaluate_guard_ablation(df: pd.DataFrame, states: list[dict]) -> pd.DataFrame:
    specs = [
        {"label": "P0. Production (5 Guards, M=0.08, Y=0.85)", "method": "override", "mode": "6cls_only", "m_margin": 0.08, "t_yconf": 0.85, "use_generic": True, "use_nw": True, "use_unk_gate": True},
        {"label": "P1. No Conf Cap (M=0.08, Y=1.0)", "method": "override", "mode": "6cls_only", "m_margin": 0.08, "t_yconf": 1.0, "use_generic": True, "use_nw": True, "use_unk_gate": True},
        {"label": "P2. Stricter Margin (M=0.10, Y=0.85)", "method": "override", "mode": "6cls_only", "m_margin": 0.10, "t_yconf": 0.85, "use_generic": True, "use_nw": True, "use_unk_gate": True},
        {"label": "P3. Looser Margin (M=0.04, Y=0.85)", "method": "override", "mode": "6cls_only", "m_margin": 0.04, "t_yconf": 0.85, "use_generic": True, "use_nw": True, "use_unk_gate": True},
        {"label": "P4. No Margin Guard (M=0.00, Y=0.85)", "method": "override", "mode": "6cls_only", "m_margin": 0.00, "t_yconf": 0.85, "use_generic": True, "use_nw": True, "use_unk_gate": True},
        {"label": "P5. No Generic Anchor (Gen=OFF, Y=0.85)", "method": "override", "mode": "6cls_only", "m_margin": 0.08, "t_yconf": 0.85, "use_generic": False, "use_nw": True, "use_unk_gate": True},
        {"label": "P6. No Non-Waste Guard (NW=OFF, Y=0.85)", "method": "override", "mode": "6cls_only", "m_margin": 0.08, "t_yconf": 0.85, "use_generic": True, "use_nw": False, "use_unk_gate": True},
        {"label": "P7. No Unknown Gate (Always-On, Y=0.85)", "method": "override", "mode": "6cls_only", "m_margin": 0.08, "t_yconf": 0.85, "use_generic": True, "use_nw": True, "use_unk_gate": False},
    ]
    return pd.DataFrame([_run_spec(df, states, sp)[0] for sp in specs])

def compare_pair_mcnemar(df: pd.DataFrame, states: list[dict], spec_a: dict, spec_b: dict) -> dict:
    a_wins = b_wins = 0
    idx_in = np.where((df["role"] == "IN_DOMAIN").to_numpy())[0]
    for ri in idx_in:
        row = df.iloc[ri]
        ec = row["expected_cls"]
        ok_a = (_decide_prediction(row, states[ri], spec_a)["pred_cls"] == ec)
        ok_b = (_decide_prediction(row, states[ri], spec_b)["pred_cls"] == ec)
        if ok_a and not ok_b:
            a_wins += 1
        elif ok_b and not ok_a:
            b_wins += 1
    n = a_wins + b_wins
    p_val = float(binomtest(a_wins, n, 0.5).pvalue) if n > 0 else None
    return {
        "pair": f"{spec_a['label']} vs {spec_b['label']}",
        "a_only_correct": a_wins, "b_only_correct": b_wins,
        "mcnemar_p": round(p_val, 6) if p_val is not None else None,
    }

def evaluate_tier1_recovery(df: pd.DataFrame, rec_sims_map: dict[int, list[tuple[str, float, np.ndarray]]]) -> pd.DataFrame:
    rows = []
    for ds in sorted(df["dataset"].unique().tolist()):
        idx_miss = np.where(((df["dataset"] == ds) & (df["yolo_cls"] == "MISS")).to_numpy())[0]
        with_cands = promoted_in = rescued_ok = rescued_bad = promoted_ood = 0
        for ri in idx_miss:
            cands = rec_sims_map.get(int(ri), [])
            if not cands:
                continue
            with_cands += 1
            row = df.iloc[ri]
            accepted = []
            for cname, cf, sims in cands:
                if cname not in WASTE_BY_CAT:
                    continue
                cat_idx = WASTE_BY_CAT[cname]
                _, top1_raw = _hier_top1(sims, cat_idx)
                gen_idx = GENERIC_BY_CAT.get(cname)
                gen_sim = float(sims[gen_idx]) if gen_idx is not None else -1.0
                max_nw = max(float(sims[i]) for i in NON_WASTE_INDICES) if NON_WASTE_INDICES else -1.0
                matched = (top1_raw >= CATEGORY_MIN_RAW.get(cname, 0.25)) and (gen_sim < 0.0 or top1_raw >= gen_sim)
                beats_nw = (max_nw < 0.0 or top1_raw > max_nw)
                if matched and top1_raw >= RECOVERY_MIN_RAW and beats_nw:
                    accepted.append((cname, cf, top1_raw))
            if not accepted:
                continue
            best_c = max(accepted, key=lambda x: x[2])[0]
            if row["role"] == "IN_DOMAIN":
                promoted_in += 1
                if best_c == row["expected_cls"]:
                    rescued_ok += 1
                else:
                    rescued_bad += 1
            else:
                promoted_ood += 1
        rows.append({
            "dataset": ds, "primary_miss": len(idx_miss), "miss_with_recovery_cands": with_cands,
            "promoted_in_domain": promoted_in, "rescued_right": rescued_ok,
            "rescued_wrong": rescued_bad, "promoted_ood_false": promoted_ood,
        })
    return pd.DataFrame(rows)

def evaluate_split_stability(df: pd.DataFrame, states: list[dict]) -> pd.DataFrame:
    mask_ho = (df["eval_split"] == "held_out").to_numpy()
    df_ho = df.loc[mask_ho].reset_index(drop=True)
    st_ho = [s for s, keep in zip(states, mask_ho) if keep]
    df_t1_ho, _, _ = evaluate_methods(df_ho, st_ho)
    df_t1_ho.insert(0, "split", "held_out_50%")
    return df_t1_ho

# ===================== VECTORIZED GRID SEARCH ENGINE (DEV 50% ONLY) =====================
def _extract_grid_arrays(df: pd.DataFrame, states: list[dict]) -> dict:
    in_idxs = np.where((df["role"] == "IN_DOMAIN").to_numpy())[0]
    ood_idxs = np.where(((df["role"] == "OOD").to_numpy()))[0]
    ood_det_idxs = [int(i) for i in ood_idxs if states[int(i)]["detected"]]

    ds_names = sorted(df["dataset"].unique().tolist())
    ds_to_code = {d: c for c, d in enumerate(ds_names)}
    ak_streams = sorted({
        str(df.iloc[int(i)]["expected_stream"])
        for i in in_idxs
        if str(df.iloc[int(i)]["dataset"]) == "ak_rw"
    })
    ak_st_to_code = {s: c for c, s in enumerate(ak_streams)}

    n_in = len(in_idxs)
    in_ds_code = np.empty(n_in, dtype=np.int32)
    in_det = np.zeros(n_in, dtype=bool)
    in_is_textile = np.zeros(n_in, dtype=bool)
    in_yconf = np.zeros(n_in, dtype=np.float64)
    in_top1_raw = np.full(n_in, -1.0, dtype=np.float64)
    in_gen_sim = np.full(n_in, -1.0, dtype=np.float64)
    in_best_in_raw = np.full(n_in, -1.0, dtype=np.float64)
    in_max_nw = np.full(n_in, -1.0, dtype=np.float64)
    in_o6_valid = np.zeros(n_in, dtype=bool)
    in_o6_raw = np.full(n_in, -1.0, dtype=np.float64)
    in_base_ok = np.zeros(n_in, dtype=bool)
    in_o6_ok = np.zeros(n_in, dtype=bool)

    in_vn_mask = np.zeros(n_in, dtype=bool)
    in_vn_top1_kb_ok = np.zeros(n_in, dtype=bool)
    in_vn_o6_kb_ok = np.zeros(n_in, dtype=bool)
    in_vn_top1_st_ok = np.zeros(n_in, dtype=bool)
    in_vn_o6_st_ok = np.zeros(n_in, dtype=bool)

    in_ak_kbs_mask = np.zeros(n_in, dtype=bool)
    in_ak_top1_kb_ok = np.zeros(n_in, dtype=bool)
    in_ak_o6_kb_ok = np.zeros(n_in, dtype=bool)
    in_ak_stream_code = np.full(n_in, -1, dtype=np.int32)
    in_ak_top1_st_ok = np.zeros(n_in, dtype=bool)
    in_ak_o6_st_ok = np.zeros(n_in, dtype=bool)
    in_ak_unk_st_ok = np.zeros(n_in, dtype=bool)

    in_oo_valid_base = np.zeros(n_in, dtype=bool)
    in_oo_raw = np.full(n_in, -1.0, dtype=np.float64)
    in_oo_is_haz = np.zeros(n_in, dtype=bool)

    for p, ri_np in enumerate(in_idxs):
        ri = int(ri_np)
        row = df.iloc[ri]
        st = states[ri]
        ds = str(row["dataset"])
        yc = str(row["yolo_cls"])
        ec = str(row["expected_cls"])
        es = str(row["expected_stream"])
        kbs = [k for k in str(row["expected_kbs"]).split("|") if k]

        in_ds_code[p] = ds_to_code[ds]
        in_base_ok[p] = (yc == ec)
        if ds == "ak_rw":
            in_ak_stream_code[p] = ak_st_to_code[es]
            in_ak_unk_st_ok[p] = (es == UNKNOWN_STREAM)
        if not st["detected"]:
            continue

        in_det[p] = True
        in_is_textile[p] = (yc == "textile")
        in_yconf[p] = float(row["yolo_conf"])
        in_top1_raw[p] = float(st["top1_raw"])
        in_gen_sim[p] = float(st["gen_sim"])
        in_best_in_raw[p] = float(st["best_in_cat_raw"])
        in_max_nw[p] = float(st["max_nw"])

        o6_cat, o6_oid, o6_raw, o6_gen_ok = st["o6"]
        nw_ok = (in_max_nw[p] < 0.0 or float(o6_raw) >= in_max_nw[p] + OVERRIDE_NW_MARGIN)
        if o6_cat is not None and o6_gen_ok and nw_ok:
            in_o6_valid[p] = True
            in_o6_raw[p] = float(o6_raw)
            in_o6_ok[p] = (o6_cat == ec)

        top1_oid = st["top1_oid"]
        top1_st = OBJECT_TO_STREAM.get(top1_oid, UNKNOWN_STREAM)
        o6_st = OBJECT_TO_STREAM.get(o6_oid, UNKNOWN_STREAM) if o6_oid is not None else UNKNOWN_STREAM

        if ds == "vn_test":
            in_vn_mask[p] = True
            in_vn_top1_kb_ok[p] = (top1_oid in kbs)
            in_vn_o6_kb_ok[p] = (o6_oid in kbs) if o6_oid is not None else False
            in_vn_top1_st_ok[p] = (top1_st == es)
            in_vn_o6_st_ok[p] = (o6_st == es)
        elif ds == "ak_rw":
            in_ak_top1_st_ok[p] = (top1_st == es)
            in_ak_o6_st_ok[p] = (o6_st == es)
            if kbs:
                in_ak_kbs_mask[p] = True
                in_ak_top1_kb_ok[p] = (top1_oid in kbs)
                in_ak_o6_kb_ok[p] = (o6_oid in kbs) if o6_oid is not None else False

        oo_cat, oo_oid, oo_raw, oo_gen_ok = st["oo"]
        if oo_cat is not None and oo_gen_ok and (in_max_nw[p] < 0.0 or float(oo_raw) >= in_max_nw[p] + CROSS_HINT_NW_MARGIN):
            in_oo_valid_base[p] = True
            in_oo_raw[p] = float(oo_raw)
            in_oo_is_haz[p] = (oo_oid in HAZARDOUS_OOD_IDS)

    n_ood = len(ood_det_idxs)
    ood_is_textile = np.zeros(n_ood, dtype=bool)
    ood_yconf = np.zeros(n_ood, dtype=np.float64)
    ood_top1_raw = np.full(n_ood, -1.0, dtype=np.float64)
    ood_gen_sim = np.full(n_ood, -1.0, dtype=np.float64)
    ood_best_in_raw = np.full(n_ood, -1.0, dtype=np.float64)
    ood_max_nw = np.full(n_ood, -1.0, dtype=np.float64)
    ood_o6_valid = np.zeros(n_ood, dtype=bool)
    ood_o6_raw = np.full(n_ood, -1.0, dtype=np.float64)
    ood_top1_st_eq_exp = np.zeros(n_ood, dtype=bool)
    ood_o6_st_eq_exp = np.zeros(n_ood, dtype=bool)
    ood_oo_valid_base = np.zeros(n_ood, dtype=bool)
    ood_oo_raw = np.full(n_ood, -1.0, dtype=np.float64)
    ood_oo_has_exp_kbs = np.zeros(n_ood, dtype=bool)
    ood_oo_hit_exp_kbs = np.zeros(n_ood, dtype=bool)

    for p, ri in enumerate(ood_det_idxs):
        row = df.iloc[ri]
        st = states[ri]
        es = str(row["expected_stream"])
        kbs = [k for k in str(row["expected_kbs"]).split("|") if k]

        ood_is_textile[p] = (str(row["yolo_cls"]) == "textile")
        ood_yconf[p] = float(row["yolo_conf"])
        ood_top1_raw[p] = float(st["top1_raw"])
        ood_gen_sim[p] = float(st["gen_sim"])
        ood_best_in_raw[p] = float(st["best_in_cat_raw"])
        ood_max_nw[p] = float(st["max_nw"])

        top1_st = OBJECT_TO_STREAM.get(st["top1_oid"], UNKNOWN_STREAM)
        ood_top1_st_eq_exp[p] = (top1_st == es)

        o6_cat, o6_oid, o6_raw, o6_gen_ok = st["o6"]
        nw_ok = (ood_max_nw[p] < 0.0 or float(o6_raw) >= ood_max_nw[p] + OVERRIDE_NW_MARGIN)
        if o6_cat is not None and o6_gen_ok and nw_ok:
            ood_o6_valid[p] = True
            ood_o6_raw[p] = float(o6_raw)
            ood_o6_st_eq_exp[p] = (OBJECT_TO_STREAM.get(o6_oid, UNKNOWN_STREAM) == es)

        oo_cat, oo_oid, oo_raw, oo_gen_ok = st["oo"]
        if kbs:
            ood_oo_has_exp_kbs[p] = True
        if oo_cat is not None and oo_gen_ok and (ood_max_nw[p] < 0.0 or float(oo_raw) >= ood_max_nw[p] + CROSS_HINT_NW_MARGIN):
            ood_oo_valid_base[p] = True
            ood_oo_raw[p] = float(oo_raw)
            if kbs and oo_oid in kbs:
                ood_oo_hit_exp_kbs[p] = True

    ds_masks = {d: (in_ds_code == c) for d, c in ds_to_code.items()}
    ds_counts = {d: max(1, int(np.sum(m))) for d, m in ds_masks.items()}
    ak_st_masks = {s: (in_ak_stream_code == c) for s, c in ak_st_to_code.items()}

    return {
        "ds_names": ds_names, "ds_masks": ds_masks, "ds_counts": ds_counts,
        "in_det": in_det, "n_in_det": int(np.sum(in_det)),
        "in_is_textile": in_is_textile, "in_yconf": in_yconf,
        "in_top1_raw": in_top1_raw, "in_gen_sim": in_gen_sim,
        "in_best_in_raw": in_best_in_raw, "in_max_nw": in_max_nw,
        "in_o6_valid": in_o6_valid, "in_o6_raw": in_o6_raw,
        "in_base_ok": in_base_ok, "in_o6_ok": in_o6_ok,
        "in_vn_mask": in_vn_mask,
        "in_vn_top1_kb_ok": in_vn_top1_kb_ok, "in_vn_o6_kb_ok": in_vn_o6_kb_ok,
        "in_vn_top1_st_ok": in_vn_top1_st_ok, "in_vn_o6_st_ok": in_vn_o6_st_ok,
        "in_ak_kbs_mask": in_ak_kbs_mask,
        "in_ak_top1_kb_ok": in_ak_top1_kb_ok, "in_ak_o6_kb_ok": in_ak_o6_kb_ok,
        "ak_streams": ak_streams, "ak_st_masks": ak_st_masks,
        "in_ak_top1_st_ok": in_ak_top1_st_ok, "in_ak_o6_st_ok": in_ak_o6_st_ok,
        "in_ak_unk_st_ok": in_ak_unk_st_ok,
        "in_oo_valid_base": in_oo_valid_base, "in_oo_raw": in_oo_raw, "in_oo_is_haz": in_oo_is_haz,
        "n_ood": n_ood,
        "ood_is_textile": ood_is_textile, "ood_yconf": ood_yconf,
        "ood_top1_raw": ood_top1_raw, "ood_gen_sim": ood_gen_sim,
        "ood_best_in_raw": ood_best_in_raw, "ood_max_nw": ood_max_nw,
        "ood_o6_valid": ood_o6_valid, "ood_o6_raw": ood_o6_raw,
        "ood_top1_st_eq_exp": ood_top1_st_eq_exp, "ood_o6_st_eq_exp": ood_o6_st_eq_exp,
        "ood_oo_valid_base": ood_oo_valid_base, "ood_oo_raw": ood_oo_raw,
        "ood_oo_has_exp_kbs": ood_oo_has_exp_kbs, "ood_oo_hit_exp_kbs": ood_oo_hit_exp_kbs,
    }

def _mark_pareto_frontier(rows: list[dict]) -> None:
    if not rows:
        return
    vals = np.array([
        [
            float(r["macro_4ds_acc_pct"]),
            float(r["ood_block_rate_pct"]) if r["ood_block_rate_pct"] is not None else -1.0,
            -float(r["in_unknown_rate_pct"]),
            -float(r["hurt"]),
        ]
        for r in rows
    ], dtype=np.float64)
    for i in range(len(rows)):
        ge = (vals >= vals[i]).all(axis=1)
        gt = (vals > vals[i]).any(axis=1)
        rows[i]["is_pareto"] = bool(not (ge & gt).any())

def run_grid_search_2ab(df_dev: pd.DataFrame, st_dev: list[dict], grid_cfg: dict | None = None) -> pd.DataFrame:
    cfg = grid_cfg or {
        "min_raw_list": [0.22, 0.23, 0.24, 0.25, 0.26, 0.27],
        "textile_offset_list": [False, True],
        "t_other_list": [0.26, 0.28, 0.30, 0.32],
        "m_margin_list": [0.04, 0.06, 0.08, 0.10, 0.12],
        "t_yconf_list": [0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
    }
    arr = _extract_grid_arrays(df_dev, st_dev)
    in_det = arr["in_det"]
    n_in_det = arr["n_in_det"]
    in_base_ok = arr["in_base_ok"]
    in_o6_ok = arr["in_o6_ok"]
    n_ood = arr["n_ood"]
    ds_names = arr["ds_names"]
    ds_masks = arr["ds_masks"]
    ds_counts = arr["ds_counts"]

    rows = []
    for min_raw in cfg["min_raw_list"]:
        tx_min = round(float(min_raw) - 0.01, 4)
        for tx_off in cfg["textile_offset_list"]:
            eff_in_min = np.where(arr["in_is_textile"], tx_min, min_raw) if tx_off else min_raw
            in_is_unk_2a = in_det & (
                (arr["in_top1_raw"] < eff_in_min)
                | ((arr["in_gen_sim"] >= 0.0) & (arr["in_top1_raw"] < arr["in_gen_sim"]))
            )
            eff_ood_min = np.where(arr["ood_is_textile"], tx_min, min_raw) if tx_off else min_raw
            ood_is_unk_2a = (
                (arr["ood_top1_raw"] < eff_ood_min)
                | ((arr["ood_gen_sim"] >= 0.0) & (arr["ood_top1_raw"] < arr["ood_gen_sim"]))
            )
            in_margin = arr["in_o6_raw"] - arr["in_best_in_raw"]
            ood_margin = arr["ood_o6_raw"] - arr["ood_best_in_raw"]

            for t_other in cfg["t_other_list"]:
                if t_other < min_raw - 1e-9:
                    continue
                in_t_ok = arr["in_o6_valid"] & (arr["in_o6_raw"] >= t_other)
                ood_t_ok = arr["ood_o6_valid"] & (arr["ood_o6_raw"] >= t_other)
                for m_margin in cfg["m_margin_list"]:
                    in_tm_ok = in_t_ok & (in_margin >= m_margin)
                    ood_tm_ok = ood_t_ok & (ood_margin >= m_margin)
                    for t_yconf in cfg["t_yconf_list"]:
                        do_ov = in_is_unk_2a & (arr["in_yconf"] <= t_yconf) & in_tm_ok
                        final_unk = in_is_unk_2a & (~do_ov)
                        final_matched = in_det & (~final_unk)
                        n_ok = np.where(do_ov, in_o6_ok, in_base_ok)

                        helped = int(np.sum((~in_base_ok) & n_ok))
                        hurt = int(np.sum(in_base_ok & (~n_ok)))
                        w2w = int(np.sum(do_ov & (~in_base_ok) & (~n_ok)))
                        ov_cnt = int(np.sum(do_ov))
                        ov_ok = int(np.sum(do_ov & in_o6_ok))

                        ds_acc = {d: round(int(np.sum(n_ok & ds_masks[d])) / ds_counts[d] * 100.0, 2) for d in ds_names}
                        macro_4ds = round(float(np.mean(list(ds_acc.values()))), 2) if ds_acc else 0.0
                        in_unk_pct = round(int(np.sum(final_unk)) / max(1, n_in_det) * 100.0, 2) if n_in_det else 0.0

                        if n_ood > 0:
                            ood_do_ov = ood_is_unk_2a & (arr["ood_yconf"] <= t_yconf) & ood_tm_ok
                            ood_final_unk = ood_is_unk_2a & (~ood_do_ov)
                            ood_safe = ood_final_unk | np.where(ood_do_ov, arr["ood_o6_st_eq_exp"], arr["ood_top1_st_eq_exp"])
                            ood_blk_pct = round(int(np.sum(ood_final_unk)) / max(1, n_ood) * 100.0, 2)
                            safe_ood_pct = round(int(np.sum(ood_safe)) / max(1, n_ood) * 100.0, 2)
                        else:
                            ood_blk_pct = None
                            safe_ood_pct = None

                        sep_pp = round(ood_blk_pct - in_unk_pct, 2) if ood_blk_pct is not None else None

                        vn_m = int(np.sum(arr["in_vn_mask"] & final_matched))
                        vn_m_ok = int(np.sum(arr["in_vn_mask"] & final_matched & np.where(do_ov, arr["in_vn_o6_kb_ok"], arr["in_vn_top1_kb_ok"])))
                        ak_m = int(np.sum(arr["in_ak_kbs_mask"] & final_matched))
                        ak_m_ok = int(np.sum(arr["in_ak_kbs_mask"] & final_matched & np.where(do_ov, arr["in_ak_o6_kb_ok"], arr["in_ak_top1_kb_ok"])))

                        ak_st_ok_m = np.where(do_ov, arr["in_ak_o6_st_ok"], arr["in_ak_top1_st_ok"])
                        ak_e2e_vals, ak_m_vals = [], []
                        for s in arr["ak_streams"]:
                            sm = arr["ak_st_masks"][s]
                            tot_e2e = int(np.sum(sm))
                            if tot_e2e > 0:
                                hit_e2e = int(np.sum(sm & np.where(final_matched, ak_st_ok_m, final_unk & arr["in_ak_unk_st_ok"])))
                                ak_e2e_vals.append(hit_e2e / tot_e2e * 100.0)
                            tot_m = int(np.sum(sm & final_matched))
                            if tot_m > 0:
                                hit_m = int(np.sum(sm & final_matched & ak_st_ok_m))
                                ak_m_vals.append(hit_m / tot_m * 100.0)

                        rows.append({
                            "min_raw": float(min_raw),
                            "textile_offset": bool(tx_off),
                            "t_other": float(t_other),
                            "m_margin": float(m_margin),
                            "t_yconf": float(t_yconf),
                            "mb_acc_pct": ds_acc.get("mostafaabla", 0.0),
                            "vn_acc_pct": ds_acc.get("vn_test", 0.0),
                            "ak_acc_pct": ds_acc.get("ak_rw", 0.0),
                            "rw_acc_pct": ds_acc.get("realwaste", 0.0),
                            "macro_4ds_acc_pct": macro_4ds,
                            "helped": helped, "hurt": hurt, "w2w": w2w, "net": helped - hurt,
                            "override_cnt": ov_cnt,
                            "override_6cls_prec_pct": round(ov_ok / ov_cnt * 100.0, 2) if ov_cnt else None,
                            "in_unknown_rate_pct": in_unk_pct,
                            "matched_coverage_pct": round(100.0 - in_unk_pct, 2),
                            "ood_block_rate_pct": ood_blk_pct,
                            "safe_ood_stream_rate_pct": safe_ood_pct,
                            "separation_pp": sep_pp,
                            "vn_prec_matched_pct": round(vn_m_ok / vn_m * 100.0, 2) if vn_m else None,
                            "ak_prec_matched_pct": round(ak_m_ok / ak_m * 100.0, 2) if ak_m else None,
                            "ak_macro_stream_matched_pct": round(float(np.mean(ak_m_vals)), 2) if ak_m_vals else None,
                            "ak_macro_stream_e2e_pct": round(float(np.mean(ak_e2e_vals)), 2) if ak_e2e_vals else 0.0,
                            "is_pareto": False,
                        })

    _mark_pareto_frontier(rows)
    return pd.DataFrame(rows)

def _cfg_from_row(name: str, r: dict, note: str) -> dict:
    return {
        "name": name,
        "min_raw": float(r["min_raw"]),
        "textile_offset": bool(r["textile_offset"]),
        "t_other": float(r["t_other"]),
        "m_margin": float(r["m_margin"]),
        "t_yconf": float(r["t_yconf"]),
        "selection_note": note,
    }

def select_operating_points_from_dev(df_grid: pd.DataFrame) -> list[dict]:
    all_rows = [dict(r) for _, r in df_grid.iterrows()]

    def _safe_num(v, default=-1.0):
        return default if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)

    def _pick(name, preds_tiers, key_fn):
        for note, pred in preds_tiers:
            cands = [r for r in all_rows if pred(r)]
            if cands:
                best = max(cands, key=key_fn)
                return _cfg_from_row(name, best, note)
        best = max(all_rows, key=key_fn)
        return _cfg_from_row(name, best, "relaxed_fallback")

    # 1) Current Prod Reference
    prod_hits = [
        r for r in all_rows
        if abs(float(r["min_raw"]) - 0.25) < 1e-6
        and bool(r["textile_offset"]) is True
        and abs(float(r["t_other"]) - OVERRIDE_MIN_RAW) < 1e-6
        and abs(float(r["m_margin"]) - OVERRIDE_MARGIN) < 1e-6
        and abs(float(r["t_yconf"]) - OVERRIDE_MAX_YOLO_CONF) < 1e-6
    ]
    if prod_hits:
        ref_cfg = _cfg_from_row("Current Prod (Ref)", prod_hits[0], "reference")
    else:
        ref_cfg = {
            "name": "Current Prod (Ref)", "min_raw": 0.25, "textile_offset": True,
            "t_other": float(OVERRIDE_MIN_RAW), "m_margin": float(OVERRIDE_MARGIN),
            "t_yconf": float(OVERRIDE_MAX_YOLO_CONF), "selection_note": "reference",
        }

    # 2) Grid-A: Precision-First Max Acc
    tiers_pf = [
        ("exact_constraints", lambda r: (
            r["override_cnt"] > 0 and r["hurt"] <= 1
            and _safe_num(r["override_6cls_prec_pct"]) >= 95.0
            and _safe_num(r["ood_block_rate_pct"]) >= 85.0
            and _safe_num(r["ak_prec_matched_pct"]) >= 80.0
        )),
        ("relaxed_fallback", lambda r: (
            r["override_cnt"] > 0 and r["hurt"] <= 1
            and _safe_num(r["ood_block_rate_pct"]) >= 85.0
        )),
        ("relaxed_fallback", lambda r: r["hurt"] <= 1),
    ]
    cfg_a = _pick(
        "Grid-A (Precision-First Max Acc)",
        tiers_pf,
        lambda r: (
            float(r["macro_4ds_acc_pct"]), _safe_num(r["separation_pp"]),
            -int(r["hurt"]), _safe_num(r["ood_block_rate_pct"]), -int(bool(r["textile_offset"])),
        ),
    )

    # 3) Grid-B: Precision-First Max Separation
    cfg_b = _pick(
        "Grid-B (Precision-First Max Sep)",
        tiers_pf,
        lambda r: (
            _safe_num(r["separation_pp"]), float(r["macro_4ds_acc_pct"]),
            -int(r["hurt"]), _safe_num(r["ood_block_rate_pct"]), -int(bool(r["textile_offset"])),
        ),
    )

    # 4) Grid-C: Balanced Acc + OOD
    tiers_bal = [
        ("exact_constraints", lambda r: (
            r["override_cnt"] > 0
            and _safe_num(r["override_6cls_prec_pct"]) >= 93.0
            and _safe_num(r["ood_block_rate_pct"]) >= 82.0
            and _safe_num(r["ak_prec_matched_pct"]) >= 80.0
        )),
        ("relaxed_fallback", lambda r: (
            r["override_cnt"] > 0
            and _safe_num(r["ood_block_rate_pct"]) >= 80.0
        )),
    ]
    cfg_c = _pick(
        "Grid-C (Balanced Acc + OOD)",
        tiers_bal,
        lambda r: (
            float(r["macro_4ds_acc_pct"]), _safe_num(r["ood_block_rate_pct"]),
            -int(r["hurt"]), _safe_num(r["separation_pp"]), -int(bool(r["textile_offset"])),
        ),
    )
    return [ref_cfg, cfg_a, cfg_b, cfg_c]

def compute_1d_marginal_sensitivity(df_grid: pd.DataFrame, center: dict | None = None) -> pd.DataFrame:
    c = center or {
        "min_raw": 0.25, "textile_offset": True,
        "t_other": float(OVERRIDE_MIN_RAW), "m_margin": float(OVERRIDE_MARGIN),
        "t_yconf": float(OVERRIDE_MAX_YOLO_CONF),
    }
    axes = ["min_raw", "textile_offset", "t_other", "m_margin", "t_yconf"]
    all_rows = [dict(r) for _, r in df_grid.iterrows()]
    out = []
    for ax in axes:
        for r in all_rows:
            ok = True
            for other in axes:
                if other == ax:
                    continue
                if other == "textile_offset":
                    if bool(r[other]) != bool(c[other]):
                        ok = False; break
                elif abs(float(r[other]) - float(c[other])) >= 1e-6:
                    ok = False; break
            if ok:
                out.append({
                    "axis": ax,
                    "value": r[ax],
                    "macro_4ds_acc_pct": r["macro_4ds_acc_pct"],
                    "helped": int(r["helped"]),
                    "hurt": int(r["hurt"]),
                    "w2w": int(r["w2w"]),
                    "override_6cls_prec_pct": r["override_6cls_prec_pct"],
                    "in_unknown_rate_pct": r["in_unknown_rate_pct"],
                    "ood_block_rate_pct": r["ood_block_rate_pct"],
                    "safe_ood_stream_rate_pct": r["safe_ood_stream_rate_pct"],
                    "separation_pp": r["separation_pp"],
                    "ak_prec_matched_pct": r["ak_prec_matched_pct"],
                })
    out.sort(key=lambda x: (axes.index(x["axis"]), float(x["value"])))
    return pd.DataFrame(out)

def run_grid_search_2c_hint(df_dev: pd.DataFrame, st_dev: list[dict], locked_cfg: dict) -> tuple[pd.DataFrame, dict]:
    arr = _extract_grid_arrays(df_dev, st_dev)
    min_raw = float(locked_cfg["min_raw"])
    tx_off = bool(locked_cfg["textile_offset"])
    t_other = float(locked_cfg["t_other"])
    m_margin = float(locked_cfg["m_margin"])
    t_yconf = float(locked_cfg["t_yconf"])

    tx_min = round(min_raw - 0.01, 4)
    eff_in_min = np.where(arr["in_is_textile"], tx_min, min_raw) if tx_off else min_raw
    in_is_unk_2a = arr["in_det"] & (
        (arr["in_top1_raw"] < eff_in_min)
        | ((arr["in_gen_sim"] >= 0.0) & (arr["in_top1_raw"] < arr["in_gen_sim"]))
    )
    in_do_ov = (
        in_is_unk_2a & (arr["in_yconf"] <= t_yconf) & arr["in_o6_valid"]
        & (arr["in_o6_raw"] >= t_other) & ((arr["in_o6_raw"] - arr["in_best_in_raw"]) >= m_margin)
    )
    in_final_unk = in_is_unk_2a & (~in_do_ov)
    in_hint_base = in_final_unk & arr["in_oo_valid_base"]

    eff_ood_min = np.where(arr["ood_is_textile"], tx_min, min_raw) if tx_off else min_raw
    ood_is_unk_2a = (
        (arr["ood_top1_raw"] < eff_ood_min)
        | ((arr["ood_gen_sim"] >= 0.0) & (arr["ood_top1_raw"] < arr["ood_gen_sim"]))
    )
    ood_do_ov = (
        ood_is_unk_2a & (arr["ood_yconf"] <= t_yconf) & arr["ood_o6_valid"]
        & (arr["ood_o6_raw"] >= t_other) & ((arr["ood_o6_raw"] - arr["ood_best_in_raw"]) >= m_margin)
    )
    ood_final_unk = ood_is_unk_2a & (~ood_do_ov)
    ood_hint_base = ood_final_unk & arr["ood_oo_valid_base"] & arr["ood_oo_hit_exp_kbs"]
    ood_hint_den = int(np.sum(arr["ood_oo_has_exp_kbs"]))

    t_list = [0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32]
    m_list = [0.02, 0.04, 0.06, 0.08]
    rows = []
    for th in t_list:
        for mh in m_list:
            in_h = (
                in_hint_base
                & (arr["in_oo_raw"] >= th)
                & (arr["in_oo_raw"] >= arr["in_top1_raw"] + mh)
                & (arr["in_oo_raw"] >= arr["in_best_in_raw"] + mh)
            )
            false_h_pct = round(int(np.sum(in_h)) / max(1, arr["n_in_det"]) * 100.0, 2) if arr["n_in_det"] else 0.0
            false_haz_pct = round(int(np.sum(in_h & arr["in_oo_is_haz"])) / max(1, arr["n_in_det"]) * 100.0, 2) if arr["n_in_det"] else 0.0
            if ood_hint_den > 0:
                ood_h = (
                    ood_hint_base
                    & (arr["ood_oo_raw"] >= th)
                    & (arr["ood_oo_raw"] >= arr["ood_top1_raw"] + mh)
                    & (arr["ood_oo_raw"] >= arr["ood_best_in_raw"] + mh)
                )
                rec_pct = round(int(np.sum(ood_h)) / max(1, ood_hint_den) * 100.0, 2)
            else:
                rec_pct = 0.0
            rows.append({
                "t_hint": float(th), "m_hint": float(mh),
                "ood_hint_recall_pct": rec_pct,
                "false_hint_rate_pct": false_h_pct,
                "false_hazard_hint_rate_pct": false_haz_pct,
            })

    cands = [r for r in rows if r["false_hazard_hint_rate_pct"] <= 1.50 and r["false_hint_rate_pct"] <= 6.00]
    note = "exact_constraints"
    if not cands:
        cands = rows
        note = "relaxed_fallback"
    best = max(cands, key=lambda r: (r["ood_hint_recall_pct"], -r["false_hazard_hint_rate_pct"], -r["false_hint_rate_pct"]))
    best_2c = {**best, "selection_note": note}
    rows.sort(key=lambda r: (r["ood_hint_recall_pct"], -r["false_hazard_hint_rate_pct"], -r["false_hint_rate_pct"]), reverse=True)
    return pd.DataFrame(rows), best_2c

def _cfg_to_spec(cfg: dict, t_hint: float | None = None, m_hint: float | None = None, label_override: str | None = None) -> dict:
    sp = {
        "label": label_override or cfg["name"],
        "method": "override",
        "mode": "6cls_only",
        "min_raw_base": float(cfg["min_raw"]),
        "textile_offset": bool(cfg["textile_offset"]),
        "t_other": float(cfg["t_other"]),
        "m_margin": float(cfg["m_margin"]),
        "t_yconf": float(cfg["t_yconf"]),
        "use_generic": True,
        "use_nw": True,
        "use_unk_gate": True,
    }
    if t_hint is not None:
        sp["t_hint"] = float(t_hint)
    if m_hint is not None:
        sp["m_hint"] = float(m_hint)
    return sp

def evaluate_selected_dev_vs_heldout(
    df: pd.DataFrame, states: list[dict], selected_cfgs: list[dict], best_2c: dict | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    mask_dev = (df["eval_split"] == "dev").to_numpy()
    mask_ho = (df["eval_split"] == "held_out").to_numpy()
    df_dev = df.loc[mask_dev].reset_index(drop=True)
    st_dev = [s for s, k in zip(states, mask_dev) if k]
    df_ho = df.loc[mask_ho].reset_index(drop=True)
    st_ho = [s for s, k in zip(states, mask_ho) if k]

    specs = [(_cfg_to_spec(c), c.get("selection_note", "")) for c in selected_cfgs]
    if best_2c is not None and len(selected_cfgs) >= 2:
        if abs(best_2c["t_hint"] - CROSS_HINT_MIN_RAW) > 1e-6 or abs(best_2c["m_hint"] - CROSS_HINT_MARGIN) > 1e-6:
            specs.append((
                _cfg_to_spec(
                    selected_cfgs[1],
                    t_hint=best_2c["t_hint"],
                    m_hint=best_2c["m_hint"],
                    label_override="Grid-A + Best-2C Hint",
                ),
                f"2c_{best_2c.get('selection_note', '')}",
            ))

    rows = []
    for sp, note in specs:
        for split_name, d_sub, s_sub in [("dev_50%", df_dev, st_dev), ("held_out_50%", df_ho, st_ho)]:
            s, _, _ = _run_spec(d_sub, s_sub, sp)
            ood_blk = s["ood_block_rate_pct"]
            in_unk = s["in_unknown_rate_pct"]
            sep_pp = round(ood_blk - in_unk, 2) if ood_blk is not None else None
            rows.append({
                "config": sp["label"],
                "split": split_name,
                "min_raw": sp["min_raw_base"],
                "textile_offset": sp["textile_offset"],
                "t_other": sp["t_other"],
                "m_margin": sp["m_margin"],
                "t_yconf": sp["t_yconf"],
                "t_hint": sp.get("t_hint", float(CROSS_HINT_MIN_RAW)),
                "m_hint": sp.get("m_hint", float(CROSS_HINT_MARGIN)),
                "selection_note": note,
                "macro_4ds_acc_pct": s["macro_4ds_acc_pct"],
                "helped": s["helped"],
                "hurt": s["hurt"],
                "w2w": s["w2w"],
                "override_6cls_prec_pct": s["override_6cls_prec_pct"],
                "in_unknown_rate_pct": in_unk,
                "ood_block_rate_pct": ood_blk,
                "safe_ood_stream_rate_pct": s["safe_ood_stream_rate_pct"],
                "separation_pp": sep_pp,
                "ood_hint_recall_pct": s["ood_hint_recall_pct"],
                "false_hint_rate_pct": s["false_hint_rate_pct"],
                "false_hazard_hint_rate_pct": s["false_hazard_hint_rate_pct"],
                "vn_prec_matched_pct": s["vn_prec_matched_pct"],
                "ak_prec_matched_pct": s["ak_prec_matched_pct"],
                "ak_macro_stream_matched_pct": s["ak_macro_stream_matched_pct"],
                "ak_macro_stream_e2e_pct": s["ak_macro_stream_e2e_pct"],
            })

    ref_sp = specs[0][0]
    gs_pair_tests = [
        compare_pair_mcnemar(df_ho, st_ho, ref_sp, sp)
        for sp, _ in specs[1:4]
    ]
    return pd.DataFrame(rows), gs_pair_tests

def build_report_markdown(
    df_t1, df_t2, df_ood, df_rec, df_ho, pair_tests,
    df_gs_cmp=None, df_gs_1d=None, df_gs_2c=None, gs_pair_tests=None, gs_meta=None,
) -> str:
    def _fmt(v, suffix=""):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "—"
        if isinstance(v, float) and math.isinf(v):
            return "∞"
        return f"{v}{suffix}"

    lines = [
        "# Báo Cáo Đánh Giá Sạch v2 — SOICTERRA (`ViT-B-32`, Honest `UNKNOWN` Stream)",
        "",
        f"Tham số production: `textile={CATEGORY_MIN_RAW['textile']}`, `T_other={OVERRIDE_MIN_RAW}`, `M_margin={OVERRIDE_MARGIN}`, `NW_margin={OVERRIDE_NW_MARGIN}`, `Y_max={OVERRIDE_MAX_YOLO_CONF}`, `UNKNOWN_STREAM={UNKNOWN_STREAM}`.",
        "",
        "## Bảng 1 — So sánh đối chứng 7 phương án (Toàn bộ 4 tập)",
        "",
        "| Phương án | MB | VN | AK | RW | TB 4 | H:U (w2w) | p | F-OOD | In-UNK | Cov | F-Hint (Haz) | OOD Blk | Safe-OOD | Hint | VN Prec | VN Str(M) | VN Str(E2E) | AK Prec | AK M-Str(M) | AK M-Str(E2E) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_t1.iterrows():
        lines.append(
            f"| {r['method']} | {r['mb_acc_pct']:.2f}% | {r['vn_acc_pct']:.2f}% | {r['ak_acc_pct']:.2f}% | {r['rw_acc_pct']:.2f}% "
            f"| {r['macro_4ds_acc_pct']:.2f}% | {int(r['helped'])}:{int(r['hurt'])} ({int(r['w2w'])}) | {_fmt(r['mcnemar_p'])} "
            f"| {r['false_ood_pct']:.2f}% | {r['in_unknown_rate_pct']:.2f}% | {r['matched_coverage_pct']:.2f}% "
            f"| {r['false_hint_rate_pct']:.2f}% ({r['false_hazard_hint_rate_pct']:.2f}%) "
            f"| {_fmt(r['ood_block_rate_pct'], '%')} | {_fmt(r['safe_ood_stream_rate_pct'], '%')} | {_fmt(r['ood_hint_recall_pct'], '%')} "
            f"| {_fmt(r['vn_prec_matched_pct'], '%')} | {_fmt(r['vn_stream_prec_matched_pct'], '%')} | {_fmt(r['vn_stream_e2e_acc_pct'], '%')} "
            f"| {_fmt(r['ak_prec_matched_pct'], '%')} | {_fmt(r['ak_macro_stream_matched_pct'], '%')} | {_fmt(r['ak_macro_stream_e2e_pct'], '%')} |"
        )

    lines.extend([
        "",
        "## Bảng 2 — Ablation 8 cấu hình đặt đúng tâm Production (`Y = 0.85`)",
        "",
        "| Cấu hình | ΔMB | ΔVN | ΔAK | ΔRW | H:U (w2w) | Ratio | p | In-UNK | OOD Blk | Safe-OOD | AK M-Str(E2E) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_t2.iterrows():
        lines.append(
            f"| {r['method']} | {r['mb_delta_pp']:+.2f}% | {r['vn_delta_pp']:+.2f}% | {r['ak_delta_pp']:+.2f}% | {r['rw_delta_pp']:+.2f}% "
            f"| {int(r['helped'])}:{int(r['hurt'])} ({int(r['w2w'])}) | {_fmt(r['help_hurt_ratio'])} | {_fmt(r['mcnemar_p'])} "
            f"| {r['in_unknown_rate_pct']:.2f}% | {_fmt(r['ood_block_rate_pct'], '%')} | {_fmt(r['safe_ood_stream_rate_pct'], '%')} | {_fmt(r['ak_macro_stream_e2e_pct'], '%')} |"
        )

    lines.extend(["", "### Kiểm định McNemar bắt cặp trực tiếp", ""])
    for pt in pair_tests:
        lines.append(f"- **{pt['pair']}**: A thắng `{pt['a_only_correct']}` | B thắng `{pt['b_only_correct']}` | p = `{_fmt(pt['mcnemar_p'])}`")

    lines.extend([
        "",
        "## Bảng 3 — Đánh giá Tier-1 Recovery (`conf 0.15–0.35`, khi Primary `MISS`)",
        "",
        "| Tập dữ liệu | Primary MISS | Có ứng viên | In-Domain cứu | Cứu ĐÚNG | Cứu SAI | OOD lọt sai |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_rec.iterrows():
        lines.append(
            f"| {r['dataset']} | {int(r['primary_miss'])} | {int(r['miss_with_recovery_cands'])} "
            f"| {int(r['promoted_in_domain'])} | {int(r['rescued_right'])} | {int(r['rescued_wrong'])} | {int(r['promoted_ood_false'])} |"
        )

    lines.extend([
        "",
        "## Bảng 4 — Kiểm tra ổn định trên `held_out` 50%",
        "",
        "| Phương án | MB | VN | AK | RW | TB 4 | H:U (w2w) | In-UNK | OOD Blk | Safe-OOD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_ho.iterrows():
        lines.append(
            f"| {r['method']} | {r['mb_acc_pct']:.2f}% | {r['vn_acc_pct']:.2f}% | {r['ak_acc_pct']:.2f}% | {r['rw_acc_pct']:.2f}% "
            f"| {r['macro_4ds_acc_pct']:.2f}% | {int(r['helped'])}:{int(r['hurt'])} ({int(r['w2w'])}) "
            f"| {r['in_unknown_rate_pct']:.2f}% | {_fmt(r['ood_block_rate_pct'], '%')} | {_fmt(r['safe_ood_stream_rate_pct'], '%')} |"
        )

    lines.extend([
        "",
        "## Phụ lục — Chi tiết OOD theo từng tập",
        "",
        "| Phương án | Tập OOD | Phát hiện | Chặn `UNKNOWN` | `OOD Block` | `Safe OOD Stream` | `Hint Den` | `1-Tap Hint` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_ood.iterrows():
        lines.append(
            f"| {r['method']} | {r['dataset']} | {int(r['ood_detected'])} | {int(r['ood_blocked_unknown'])} "
            f"| {r['ood_block_rate_pct']:.2f}% | {r['safe_ood_stream_rate_pct']:.2f}% | {int(r['ood_hint_den'])} | {_fmt(r['ood_hint_recall_pct'], '%')} |"
        )

    if df_gs_cmp is not None:
        meta_txt = ""
        if gs_meta:
            meta_txt = (
                f"Đã quét `{gs_meta.get('n_configs', 0)}` tổ hợp hợp lệ (điểm Pareto: `{gs_meta.get('n_pareto', 0)}`, "
                f"thời gian: `{gs_meta.get('elapsed_s', 0)}s`) **chỉ trên `dev` (50%)**, sau đó khóa tham số và kiểm chứng độc lập trên `held_out` (50%)."
            )
        lines.extend([
            "",
            "## Bảng 5 — Grid Search trên `dev` (50%) & Kiểm chứng độc lập trên `held_out` (50%)",
            "",
            meta_txt,
            "",
            "| Cấu hình | Split | `min_raw` | `tx-0.01` | `T` | `M` | `Y` | `T_h/M_h` | TB 4 | `H:U (w2w)` | Ovr Prec | In-UNK | OOD Blk | Safe-OOD | Sep | VN Prec | AK Prec | AK M-Str(M/E2E) | Hint Rec | F-Hint (Haz) | Ghi chú |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for _, r in df_gs_cmp.iterrows():
            lines.append(
                f"| {r['config']} | {r['split']} | {r['min_raw']:.2f} | {'Yes' if r['textile_offset'] else 'No'} "
                f"| {r['t_other']:.2f} | {r['m_margin']:.2f} | {r['t_yconf']:.2f} | {r['t_hint']:.2f}/{r['m_hint']:.2f} "
                f"| {r['macro_4ds_acc_pct']:.2f}% | {int(r['helped'])}:{int(r['hurt'])} ({int(r['w2w'])}) "
                f"| {_fmt(r['override_6cls_prec_pct'], '%')} | {r['in_unknown_rate_pct']:.2f}% "
                f"| {_fmt(r['ood_block_rate_pct'], '%')} | {_fmt(r['safe_ood_stream_rate_pct'], '%')} "
                f"| {_fmt(r['separation_pp'], ' pp')} | {_fmt(r['vn_prec_matched_pct'], '%')} | {_fmt(r['ak_prec_matched_pct'], '%')} "
                f"| {_fmt(r['ak_macro_stream_matched_pct'], '%')} / {_fmt(r['ak_macro_stream_e2e_pct'], '%')} "
                f"| {_fmt(r['ood_hint_recall_pct'], '%')} "
                f"| {r['false_hint_rate_pct']:.2f}% ({r['false_hazard_hint_rate_pct']:.2f}%) | {r['selection_note']} |"
            )

    if gs_pair_tests:
        lines.extend(["", "### Kiểm định McNemar bắt cặp trên `held_out` (50%) — So với Current Prod", ""])
        for pt in gs_pair_tests:
            lines.append(f"- **{pt['pair']}**: A thắng `{pt['a_only_correct']}` | B thắng `{pt['b_only_correct']}` | p = `{_fmt(pt['mcnemar_p'])}`")

    if df_gs_1d is not None:
        lines.extend([
            "",
            "### Bảng 5B — Độ nhạy 1 chiều từng ngưỡng quyết định trên `dev` (50%) quanh Production",
            "",
            "| Trục | Giá trị | TB 4 | `H:U (w2w)` | Ovr Prec | In-UNK | OOD Blk | Safe-OOD | Sep | AK Prec |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for _, r in df_gs_1d.iterrows():
            lines.append(
                f"| `{r['axis']}` | {r['value']} | {r['macro_4ds_acc_pct']:.2f}% "
                f"| {int(r['helped'])}:{int(r['hurt'])} ({int(r['w2w'])}) | {_fmt(r['override_6cls_prec_pct'], '%')} "
                f"| {r['in_unknown_rate_pct']:.2f}% | {_fmt(r['ood_block_rate_pct'], '%')} "
                f"| {_fmt(r['safe_ood_stream_rate_pct'], '%')} | {_fmt(r['separation_pp'], ' pp')} | {_fmt(r['ak_prec_matched_pct'], '%')} |"
            )

    if df_gs_2c is not None:
        locked_txt = gs_meta.get("locked_2c_label", "Grid-A") if gs_meta else "Grid-A"
        lines.extend([
            "",
            f"### Bảng 5C — Lưới phụ Stage 2C (OOD 1-Tap Hint) trên `dev` (50%) — khóa 2A/2B theo `{locked_txt}` (Top 8 + Prod)",
            "",
            "| `T_hint` | `M_hint` | `OOD Hint Recall` | `False Hint` | `False Hazard Hint` |",
            "|---:|---:|---:|---:|---:|",
        ])
        shown_keys = set()
        for idx_r, (_, r) in enumerate(df_gs_2c.iterrows()):
            key = (round(float(r["t_hint"]), 2), round(float(r["m_hint"]), 2))
            is_cur = (abs(key[0] - CROSS_HINT_MIN_RAW) < 1e-6 and abs(key[1] - CROSS_HINT_MARGIN) < 1e-6)
            if idx_r < 8 or is_cur:
                if key in shown_keys:
                    continue
                shown_keys.add(key)
                tag = " *(Prod)*" if is_cur else ""
                lines.append(
                    f"| {r['t_hint']:.2f}{tag} | {r['m_hint']:.2f} | {r['ood_hint_recall_pct']:.2f}% "
                    f"| {r['false_hint_rate_pct']:.2f}% | {r['false_hazard_hint_rate_pct']:.2f}% |"
                )

    return "\\n".join(lines) + "\\n"
""")

md("## Cell 4 — Chạy Encoding CLIP & In Bảng 1–4 + McNemar bắt cặp")

code("""
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    CLIP_MODEL, pretrained=CLIP_PRETRAINED, device=DEVICE,
)
clip_model.eval()
clip_tokenizer = open_clip.get_tokenizer(CLIP_MODEL)

sims_mat, rec_sims_map = encode_primary_and_recovery(clip_model, clip_preprocess, clip_tokenizer, df_eval)
del clip_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

states = precompute_stage2_state(sims_mat, df_eval)

df_t1, df_t1_ds, df_ood = evaluate_methods(df_eval, states)
df_t2 = evaluate_guard_ablation(df_eval, states)
df_rec = evaluate_tier1_recovery(df_eval, rec_sims_map)
df_ho = evaluate_split_stability(df_eval, states)

p0_spec = {"label": "P0 (Y=0.85)", "method": "override", "mode": "6cls_only", "m_margin": 0.08, "t_yconf": 0.85, "use_generic": True, "use_nw": True, "use_unk_gate": True}
p1_spec = {"label": "P1 (Y=1.0)", "method": "override", "mode": "6cls_only", "m_margin": 0.08, "t_yconf": 1.0, "use_generic": True, "use_nw": True, "use_unk_gate": True}
p7_spec = {"label": "P7 (No Unknown Gate, Y=0.85)", "method": "override", "mode": "6cls_only", "m_margin": 0.08, "t_yconf": 0.85, "use_generic": True, "use_nw": True, "use_unk_gate": False}
pair_tests = [
    compare_pair_mcnemar(df_eval, states, p0_spec, p1_spec),
    compare_pair_mcnemar(df_eval, states, p0_spec, p7_spec),
]

print("=== BẢNG 1: SO SÁNH ĐỐI CHỨNG 7 PHƯƠNG ÁN ===")
display(df_t1)
print("\\n=== BẢNG 2: ABLATION 8 CẤU HÌNH (TÂM PRODUCTION Y=0.85) ===")
display(df_t2)
print("\\n=== MCNEMAR BẮT CẶP ===")
for pt in pair_tests:
    print(pt)
print("\\n=== BẢNG 3: TIER-1 RECOVERY ===")
display(df_rec)
print("\\n=== BẢNG 4: HELD-OUT 50% STABILITY ===")
display(df_ho)

# Lưu cache điểm CLIP + metadata (không dùng pickle) để có thể tái phân tích cục bộ sau này
meta_rows = [
    {
        "dataset": str(df_eval.iloc[i]["dataset"]),
        "path": str(df_eval.iloc[i]["path"]),
        "folder": str(df_eval.iloc[i]["folder"]),
        "role": str(df_eval.iloc[i]["role"]),
        "expected_cls": str(df_eval.iloc[i]["expected_cls"]),
        "expected_kbs": str(df_eval.iloc[i]["expected_kbs"]),
        "expected_stream": str(df_eval.iloc[i]["expected_stream"]),
        "eval_split": str(df_eval.iloc[i]["eval_split"]),
        "yolo_cls": str(df_eval.iloc[i]["yolo_cls"]),
        "yolo_conf": float(df_eval.iloc[i]["yolo_conf"]),
    }
    for i in range(len(df_eval))
]
cache_npz = OUT_DIR / "stage2_score_cache_v2.npz"
np.savez_compressed(
    cache_npz,
    sims_mat=sims_mat.astype(np.float32),
    meta_json_bytes=np.frombuffer(json.dumps(meta_rows, ensure_ascii=False).encode("utf-8"), dtype=np.uint8),
)
print(f"Đã lưu cache điểm Stage 2: {cache_npz} ({cache_npz.stat().st_size / 1024:.1f} KB)")
""")

md("## Cell 5 — Grid Search chống rò rỉ dữ liệu trên `dev` (50%) + Pareto + Kiểm chứng `held_out` (50%)")

code("""
import time

mask_dev = (df_eval["eval_split"] == "dev").to_numpy()
df_dev = df_eval.loc[mask_dev].reset_index(drop=True)
st_dev = [s for s, k in zip(states, mask_dev) if k]
print(f"Chạy Grid Search CHỈ trên dev (50%): {len(df_dev)} ảnh ({(df_dev['role']=='IN_DOMAIN').sum()} In-Domain, {(df_dev['role']=='OOD').sum()} OOD)")

t0 = time.perf_counter()
df_grid_2ab = run_grid_search_2ab(df_dev, st_dev)
elapsed_s = round(time.perf_counter() - t0, 2)
n_pareto = int(df_grid_2ab["is_pareto"].sum())
gs_meta = {"n_configs": len(df_grid_2ab), "n_pareto": n_pareto, "elapsed_s": elapsed_s}
print(f"Hoàn tất {len(df_grid_2ab)} tổ hợp hợp lệ trong {elapsed_s:.2f}s | Số điểm biên Pareto: {n_pareto}")

# Kiểm tra đối khớp chính xác (NaN-safe, float-tolerant) giữa engine vector hóa và _run_spec tại Current Prod
def _eq_nan_safe(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    return a == b

prod_spec_chk = {
    "label": "Current Prod (Ref)", "method": "override", "mode": "6cls_only",
    "min_raw_base": 0.25, "textile_offset": True,
    "t_other": OVERRIDE_MIN_RAW, "m_margin": OVERRIDE_MARGIN, "t_yconf": OVERRIDE_MAX_YOLO_CONF,
    "use_generic": True, "use_nw": True, "use_unk_gate": True,
}
ref_exact, _, _ = _run_spec(df_dev, st_dev, prod_spec_chk)
ref_mask = (
    np.isclose(df_grid_2ab["min_raw"].to_numpy(dtype=float), 0.25, atol=1e-6)
    & (df_grid_2ab["textile_offset"].to_numpy(dtype=bool))
    & np.isclose(df_grid_2ab["t_other"].to_numpy(dtype=float), OVERRIDE_MIN_RAW, atol=1e-6)
    & np.isclose(df_grid_2ab["m_margin"].to_numpy(dtype=float), OVERRIDE_MARGIN, atol=1e-6)
    & np.isclose(df_grid_2ab["t_yconf"].to_numpy(dtype=float), OVERRIDE_MAX_YOLO_CONF, atol=1e-6)
)
ref_vec = df_grid_2ab.loc[ref_mask].iloc[0]
for col in [
    "macro_4ds_acc_pct", "helped", "hurt", "w2w",
    "in_unknown_rate_pct", "ood_block_rate_pct", "safe_ood_stream_rate_pct",
    "vn_prec_matched_pct", "ak_prec_matched_pct", "ak_macro_stream_matched_pct", "ak_macro_stream_e2e_pct",
]:
    assert _eq_nan_safe(ref_vec[col], ref_exact[col]), f"Parity mismatch on {col}: vec={ref_vec[col]} vs exact={ref_exact[col]}"
print("PARITY CHECK 2A/2B OK: Engine vector hóa khớp chính xác 100% với _run_spec tại Current Prod trên dev (50%).")

selected_cfgs = select_operating_points_from_dev(df_grid_2ab)
df_gs_1d = compute_1d_marginal_sensitivity(df_grid_2ab)
df_gs_2c, best_2c = run_grid_search_2c_hint(df_dev, st_dev, selected_cfgs[1])
gs_meta["locked_2c_label"] = (
    f"{selected_cfgs[1]['name']} (min_raw={selected_cfgs[1]['min_raw']:.2f}, "
    f"tx_off={selected_cfgs[1]['textile_offset']}, T={selected_cfgs[1]['t_other']:.2f}, "
    f"M={selected_cfgs[1]['m_margin']:.2f}, Y={selected_cfgs[1]['t_yconf']:.2f})"
)

# Kiểm tra đối khớp chính xác cho Stage 2C tại (CROSS_HINT_MIN_RAW, CROSS_HINT_MARGIN)
chk_2c_sp = _cfg_to_spec(selected_cfgs[1], t_hint=CROSS_HINT_MIN_RAW, m_hint=CROSS_HINT_MARGIN, label_override="2C_chk")
chk_2c_exact, _, _ = _run_spec(df_dev, st_dev, chk_2c_sp)
chk_2c_mask = (
    np.isclose(df_gs_2c["t_hint"].to_numpy(dtype=float), CROSS_HINT_MIN_RAW, atol=1e-6)
    & np.isclose(df_gs_2c["m_hint"].to_numpy(dtype=float), CROSS_HINT_MARGIN, atol=1e-6)
)
chk_2c_vec = df_gs_2c.loc[chk_2c_mask].iloc[0]
for col in ["ood_hint_recall_pct", "false_hint_rate_pct", "false_hazard_hint_rate_pct"]:
    assert _eq_nan_safe(chk_2c_vec[col], chk_2c_exact[col]), f"2C parity mismatch on {col}: vec={chk_2c_vec[col]} vs exact={chk_2c_exact[col]}"
print("PARITY CHECK 2C OK: Lưới phụ Stage 2C khớp chính xác 100% với _run_spec trên dev (50%).")

df_gs_cmp, gs_pair_tests = evaluate_selected_dev_vs_heldout(df_eval, states, selected_cfgs, best_2c=best_2c)

# Nếu Grid-A khác Current Prod, in thêm Best 2C khóa theo Current Prod để dễ so sánh
grid_a_same_as_prod = (
    abs(selected_cfgs[1]["min_raw"] - selected_cfgs[0]["min_raw"]) < 1e-6
    and bool(selected_cfgs[1]["textile_offset"]) == bool(selected_cfgs[0]["textile_offset"])
    and abs(selected_cfgs[1]["t_other"] - selected_cfgs[0]["t_other"]) < 1e-6
    and abs(selected_cfgs[1]["m_margin"] - selected_cfgs[0]["m_margin"]) < 1e-6
    and abs(selected_cfgs[1]["t_yconf"] - selected_cfgs[0]["t_yconf"]) < 1e-6
)
best_2c_prod = None
if not grid_a_same_as_prod:
    _, best_2c_prod = run_grid_search_2c_hint(df_dev, st_dev, selected_cfgs[0])

print("\\n=== BẢNG 5: SO SÁNH CURRENT PROD VS ĐIỂM GRID SEARCH (DEV 50% vs HELD-OUT 50%) ===")
display(df_gs_cmp)
print("\\n=== MCNEMAR BẮT CẶP TRÊN HELD-OUT (50%) ===")
for pt in gs_pair_tests:
    print(pt)
print("\\n=== BẢNG 5B: ĐỘ NHẠY 1 CHIỀU QUANH PRODUCTION (DEV 50%) ===")
display(df_gs_1d)
print("\\n=== BẢNG 5C: LƯỚI PHỤ STAGE 2C (OOD HINT TRÊN GRID-A, DEV 50%) ===")
print("Best 2C (Grid-A):", best_2c)
if best_2c_prod is not None:
    print("Best 2C (Current Prod):", best_2c_prod)
display(df_gs_2c.head(10))
""")

md("## Cell 6 — Vẽ 4 biểu đồ v2 (kèm Pareto/Heatmap), xuất `REPORT_TABLES_V2.md` & đóng gói `eval_v2_clean_report.zip`")

code("""
df_t1.to_csv(OUT_DIR / "table1_summary_v2.csv", index=False)
df_t1_ds.to_csv(OUT_DIR / "table1_per_dataset_v2.csv", index=False)
df_t2.to_csv(OUT_DIR / "table2_guard_ablation_v2.csv", index=False)
df_ood.to_csv(OUT_DIR / "ood_safety_breakdown_v2.csv", index=False)
df_rec.to_csv(OUT_DIR / "table3_tier1_recovery_v2.csv", index=False)
df_ho.to_csv(OUT_DIR / "table4_heldout50_v2.csv", index=False)

df_grid_2ab.to_csv(OUT_DIR / "grid_search_2ab_dev_v2.csv", index=False)
df_grid_2ab[df_grid_2ab["is_pareto"]].to_csv(OUT_DIR / "grid_search_2ab_pareto_dev_v2.csv", index=False)
df_gs_1d.to_csv(OUT_DIR / "grid_search_1d_sensitivity_dev_v2.csv", index=False)
df_gs_2c.to_csv(OUT_DIR / "grid_search_2c_hint_dev_v2.csv", index=False)
df_gs_cmp.to_csv(OUT_DIR / "grid_search_dev_vs_heldout_v2.csv", index=False)

report_md = build_report_markdown(
    df_t1, df_t2, df_ood, df_rec, df_ho, pair_tests,
    df_gs_cmp=df_gs_cmp, df_gs_1d=df_gs_1d, df_gs_2c=df_gs_2c,
    gs_pair_tests=gs_pair_tests, gs_meta=gs_meta,
)
(OUT_DIR / "REPORT_TABLES_V2.md").write_text(report_md, encoding="utf-8")

# Fig 1: Method Comparison (7 methods)
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
x_ds = np.arange(4)
w = 0.115
ds_cols = ["mb_acc_pct", "vn_acc_pct", "ak_acc_pct", "rw_acc_pct"]
ds_labels = ["mostafaabla", "vn_test", "ak_rw", "RealWaste"]
for i, (_, r) in enumerate(df_t1.iterrows()):
    axes[0].bar(x_ds + (i - 3.0) * w, [r[c] for c in ds_cols], width=w, label=r["method"])
axes[0].set_xticks(x_ds)
axes[0].set_xticklabels(ds_labels)
axes[0].set_ylabel("Độ chính xác 6 lớp (%)")
axes[0].set_title("(a) Độ chính xác 6 lớp — 7 phương án (gồm Soft-Prior công bằng)")
axes[0].set_ylim(0, 118)
axes[0].legend(fontsize=7.2, loc="upper right")
axes[0].grid(axis="y", alpha=0.35)

sub_m = df_t1.iloc[1:]
xm = np.arange(len(sub_m))
axes[1].bar(xm - 0.19, sub_m["ood_block_rate_pct"].fillna(0.0), width=0.36, label="OOD Block Rate (%)", color="#2563eb")
axes[1].bar(xm + 0.19, sub_m["in_unknown_rate_pct"].fillna(0.0), width=0.36, label="In-Domain Unknown Rate (%)", color="#f59e0b")
axes[1].set_xticks(xm)
axes[1].set_xticklabels([m.split(" ")[0] for m in sub_m["method"]])
axes[1].set_ylabel("%")
axes[1].set_title("(b) Đánh đổi từ chối OOD vs tỷ lệ UNKNOWN trên rác thường")
axes[1].set_ylim(0, 110)
axes[1].legend(fontsize=8.2)
axes[1].grid(axis="y", alpha=0.35)
plt.tight_layout()
fig.savefig(OUT_DIR / "fig1_method_comparison_v2.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# Fig 2: Guard Ablation centered on Production Y=0.85
fig2, ax = plt.subplots(figsize=(13.0, 5.2))
xa = np.arange(len(df_t2))
ax.bar(xa - 0.24, df_t2["helped"], width=0.24, label="Helped (Sai→Đúng)", color="#16a34a")
ax.bar(xa, df_t2["hurt"], width=0.24, label="Hurt (Đúng→Sai)", color="#dc2626")
ax.bar(xa + 0.24, df_t2["w2w"], width=0.24, label="Wrong→Wrong", color="#64748b")
for i, r in df_t2.iterrows():
    ax.text(i - 0.24, r["helped"] + 5, str(int(r["helped"])), ha="center", va="bottom", fontsize=7.8)
    ax.text(i, r["hurt"] + 5, str(int(r["hurt"])), ha="center", va="bottom", fontsize=7.8)
    ax.text(i + 0.24, r["w2w"] + 5, str(int(r["w2w"])), ha="center", va="bottom", fontsize=7.8)
ax.set_xticks(xa)
ax.set_xticklabels([lbl.split("(")[0].strip() for lbl in df_t2["method"]], rotation=18, ha="right", fontsize=8.5)
ax.set_ylabel("Số ảnh trên tổng 4 bộ dữ liệu")
ax.set_title("Ablation 5 chốt & neo quanh đúng Production (Y=0.85, T=0.28): Helped / Hurt / Wrong→Wrong")
ax.legend()
ax.grid(axis="y", alpha=0.35)
plt.tight_layout()
fig2.savefig(OUT_DIR / "fig2_guard_ablation_v2.png", dpi=180, bbox_inches="tight")
plt.close(fig2)

# Fig 3: Safe OOD Stream Rate vs Matched Coverage
fig3, ax3 = plt.subplots(figsize=(9.5, 4.8))
for _, r in df_t1.iterrows():
    cov = r["matched_coverage_pct"]
    safe = r["safe_ood_stream_rate_pct"] if r["safe_ood_stream_rate_pct"] is not None else 0.0
    ax3.scatter(cov, safe, s=110)
    ax3.annotate(r["method"].split(" ")[0], (cov, safe), xytext=(6, 4), textcoords="offset points", fontsize=9, fontweight="bold")
ax3.set_xlabel("Matched Coverage trên In-Domain (%)")
ax3.set_ylabel("Safe OOD Stream Rate (%) — không rơi về Tái chế")
ax3.set_title("Cân bằng Độ phủ nhận diện vs Tỷ lệ xử lý OOD an toàn")
ax3.set_xlim(40, 105)
ax3.set_ylim(-5, 108)
ax3.grid(True, alpha=0.35)
plt.tight_layout()
fig3.savefig(OUT_DIR / "fig3_coverage_vs_ood_v2.png", dpi=180, bbox_inches="tight")
plt.close(fig3)

def _num_or_zero(v) -> float:
    return 0.0 if pd.isna(v) else float(v)

# Fig 4: Grid Search Pareto Frontier & (M_margin x Y_cap) Heatmap on dev (50%)
fig4, axes4 = plt.subplots(1, 2, figsize=(15.2, 5.7))

sc = axes4[0].scatter(
    df_grid_2ab["in_unknown_rate_pct"].to_numpy(dtype=float),
    np.array([_num_or_zero(v) for v in df_grid_2ab["ood_block_rate_pct"].tolist()], dtype=float),
    c=df_grid_2ab["macro_4ds_acc_pct"].to_numpy(dtype=float),
    cmap="viridis", s=26, alpha=0.58, edgecolors="none",
)
cbar = plt.colorbar(sc, ax=axes4[0])
cbar.set_label("6-Class Acc TB 4 (%)")

par = df_grid_2ab[df_grid_2ab["is_pareto"]]
axes4[0].scatter(
    par["in_unknown_rate_pct"].to_numpy(dtype=float),
    np.array([_num_or_zero(v) for v in par["ood_block_rate_pct"].tolist()], dtype=float),
    facecolors="none", edgecolors="#0f172a", linewidths=1.1, s=55,
    label=f"Biên Pareto ({len(par)} điểm)",
)

marker_styles = [
    ("Current Prod (Ref)", "*", 250, "#dc2626", "Current Prod", 6),
    ("Grid-C (Balanced Acc + OOD)", "^", 120, "#16a34a", "Grid-C (Balanced)", 7),
    ("Grid-B (Precision-First Max Sep)", "s", 90, "#7c3aed", "Grid-B (PF Max Sep)", 8),
    ("Grid-A (Precision-First Max Acc)", "D", 60, "#2563eb", "Grid-A (PF Max Acc)", 9),
]
dev_cmp = df_gs_cmp[df_gs_cmp["split"] == "dev_50%"]
for cfg_name, mk, sz, col, leg_lbl, zord in marker_styles:
    hit = dev_cmp[dev_cmp["config"] == cfg_name]
    if len(hit) > 0:
        hr = hit.iloc[0]
        axes4[0].scatter(
            [_num_or_zero(hr["in_unknown_rate_pct"])], [_num_or_zero(hr["ood_block_rate_pct"])],
            marker=mk, s=sz, c=col, edgecolors="white", linewidths=0.9, zorder=zord,
            label=f"{leg_lbl} ({hr['min_raw']:.2f}, T={hr['t_other']:.2f}, M={hr['m_margin']:.2f}, Y={hr['t_yconf']:.2f})",
        )
axes4[0].set_xlabel("In-Domain Unknown Rate trên dev (%)")
axes4[0].set_ylabel("OOD Block Rate trên dev (%)")
axes4[0].set_title(f"(a) {len(df_grid_2ab)} tổ hợp Grid Search trên dev (50%) & biên Pareto")
axes4[0].legend(fontsize=7.3, loc="lower right", framealpha=0.92)
axes4[0].grid(True, alpha=0.35)

# Panel (b): Heatmap M_margin x Y_cap sliced at (min_raw=0.25, tx_off=True, T=0.28)
sl_mask = (
    np.isclose(df_grid_2ab["min_raw"].to_numpy(dtype=float), 0.25, atol=1e-6)
    & (df_grid_2ab["textile_offset"].to_numpy(dtype=bool))
    & np.isclose(df_grid_2ab["t_other"].to_numpy(dtype=float), OVERRIDE_MIN_RAW, atol=1e-6)
)
sl = df_grid_2ab.loc[sl_mask]
m_vals = sorted(sl["m_margin"].unique().tolist())
y_vals = sorted(sl["t_yconf"].unique().tolist())
hmap = np.full((len(m_vals), len(y_vals)), np.nan)
cell_txt = {}
for _, r in sl.iterrows():
    mi = m_vals.index(r["m_margin"])
    yi = y_vals.index(r["t_yconf"])
    ood_b = _num_or_zero(r["ood_block_rate_pct"])
    hmap[mi, yi] = ood_b
    cell_txt[(mi, yi)] = f"{int(r['helped'])}:{int(r['hurt'])}\\n{ood_b:.1f}%"

im = axes4[1].imshow(hmap, cmap="YlGnBu", aspect="auto")
cbar2 = plt.colorbar(im, ax=axes4[1])
cbar2.set_label("OOD Block Rate (%)")
axes4[1].set_xticks(np.arange(len(y_vals)))
axes4[1].set_xticklabels([f"{y:.2f}" for y in y_vals])
axes4[1].set_yticks(np.arange(len(m_vals)))
axes4[1].set_yticklabels([f"{m:.2f}" for m in m_vals])
axes4[1].set_xlabel("Trần độ tin cậy YOLO (Y_cap)")
axes4[1].set_ylabel("Biên áp đảo lớp mới (M_margin)")
axes4[1].set_title("(b) Lát cắt dev: M_margin × Y_cap (min_raw=0.25, tx-0.01, T=0.28)\\nô: Helped:Hurt / OOD Blk% · khung đỏ: Prod (M=0.08, Y=0.85)", fontsize=10.2)
hmap_min, hmap_max = float(np.nanmin(hmap)), float(np.nanmax(hmap))
mid = (hmap_min + hmap_max) / 2.0
for (mi, yi), txt in cell_txt.items():
    tcol = "white" if hmap[mi, yi] > mid else "#0f172a"
    axes4[1].text(yi, mi, txt, ha="center", va="center", fontsize=7.6, color=tcol, fontweight="bold")
if OVERRIDE_MARGIN in m_vals and OVERRIDE_MAX_YOLO_CONF in y_vals:
    pm = m_vals.index(OVERRIDE_MARGIN)
    py = y_vals.index(OVERRIDE_MAX_YOLO_CONF)
    rect = plt.Rectangle((py - 0.5, pm - 0.5), 1.0, 1.0, fill=False, edgecolor="#dc2626", linewidth=2.6)
    axes4[1].add_patch(rect)

plt.tight_layout()
fig4.savefig(OUT_DIR / "fig4_grid_search_pareto_v2.png", dpi=180, bbox_inches="tight")
plt.close(fig4)

zip_path = Path("eval_v2_clean_report.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(OUT_DIR.iterdir()):
        if f.is_file():
            zf.write(f, arcname=f.name)

print(f"Đã xuất báo cáo v2 sạch: {zip_path.resolve()} ({zip_path.stat().st_size / 1024:.1f} KB)")
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    pass
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote {NB_PATH} ({len(cells)} cells, {NB_PATH.stat().st_size / 1024:.1f} KB)")
