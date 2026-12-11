"""Tests for 2-stage Strict 6-Class Support-Only YOLO + Local CLIP + Quick Advice pipeline."""
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.clip_classifier import LocalCLIPRefiner, load_clip_catalog
from backend.main import build_app
from backend.quick_advice import build_quick_card
from backend.services import Detection


def _png_bytes(width=120, height=90) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), "#d9e2ec").save(buf, format="PNG")
    return buf.getvalue()


def test_clip_catalog_aligns_with_kb():
    items = load_clip_catalog()
    waste_items = [item for item in items if item.get("role") == "kb_object"]
    generic_items = [item for item in items if item.get("role") == "generic_anchor"]
    non_waste = [item for item in items if not item.get("is_waste", True)]
    assert len(waste_items) >= 50
    assert len(generic_items) == 6
    assert len(non_waste) == 5


def test_clip_support_only_refines_within_yolo_class():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.12] * len(refiner.items)
    sims[refiner._item_index["plastic_bottle"]] = 0.31
    sims[refiner._item_index["takeout_plastic_box"]] = 0.24
    sims[refiner._item_index["plastic_bag"]] = 0.22
    sims[refiner._item_index["_generic_plastic"]] = 0.26

    out = refiner.score_similarities(sims, yolo_category_id="plastic", yolo_conf=0.88)
    assert out["is_waste"] is True
    assert out["stage2_override"] is False
    assert out["match_status"] == "matched"
    assert out["category_id"] == "plastic"
    assert out["kb_object_id"] == "plastic_bottle"
    assert len(out["top_candidates"]) == 3
    assert all(c["category_id"] == "plastic" for c in out["top_candidates"])


def test_clip_support_only_never_overrides_yolo_class():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.10] * len(refiner.items)
    sims[refiner._item_index["cardboard"]] = 0.28
    sims[refiner._item_index["battery_aa"]] = 0.39  # Stronger cross-class signal must NOT override YOLO

    out = refiner.score_similarities(sims, yolo_category_id="paper", yolo_conf=0.86)
    assert out["is_waste"] is True
    assert out["stage2_override"] is False
    assert out["category_id"] == "paper"
    assert out["kb_object_id"] == "cardboard"
    assert out["match_status"] == "matched"
    assert all(c["category_id"] == "paper" for c in out["top_candidates"])


def test_clip_support_only_never_drops_non_waste():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.11] * len(refiner.items)
    sims[refiner._item_index["_non_waste_trash_bin"]] = 0.35
    sims[refiner._item_index["_non_waste_worn_clothes"]] = 0.34
    sims[refiner._item_index["old_tshirt"]] = 0.25

    out = refiner.score_similarities(sims, yolo_category_id="textile", yolo_conf=0.88)
    assert out["is_waste"] is True
    assert out["non_waste_reason"] is None
    assert out["stage2_override"] is False
    assert out["category_id"] == "textile"
    assert out["kb_object_id"] == "old_tshirt"


def test_clip_support_only_unknown_when_generic_anchor_clearly_wins():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.12] * len(refiner.items)
    sims[refiner._item_index["_generic_plastic"]] = 0.275
    sims[refiner._item_index["shampoo_bottle"]] = 0.250
    sims[refiner._item_index["plastic_bottle"]] = 0.245

    out = refiner.score_similarities(sims, yolo_category_id="plastic", yolo_conf=0.65)
    assert out["is_waste"] is True
    assert out["stage2_override"] is False
    assert out["match_status"] == "unknown_object"
    assert out["kb_object_id"] is None
    assert out["category_id"] == "plastic"
    assert out["item_name_vi"] == "Nhựa (món khác)"


def test_clip_support_only_unknown_when_low_similarity():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.15] * len(refiner.items)

    out = refiner.score_similarities(sims, yolo_category_id="plastic", yolo_conf=0.78)
    assert out["is_waste"] is True
    assert out["stage2_override"] is False
    assert out["match_status"] == "unknown_object"
    assert out["kb_object_id"] is None
    assert out["category_id"] == "plastic"
    assert len(out["top_candidates"]) == 3
    assert all(c["category_id"] == "plastic" for c in out["top_candidates"])

    card = build_quick_card(
        object_id=out["kb_object_id"],
        category_id=out["category_id"],
        match_status=out["match_status"],
        detected_category_id="plastic",
    )
    assert card["mode"] == "coarse_fallback"
    assert card["stream_id"] == "recyclable"


def test_clip_precision_first_rejects_borderline_similarity():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.12] * len(refiner.items)
    sims[refiner._item_index["fruit_peel"]] = 0.23  # Below 0.25 precision cutoff
    sims[refiner._item_index["_generic_organic"]] = 0.20

    out = refiner.score_similarities(sims, yolo_category_id="organic", yolo_conf=0.89)
    assert out["is_waste"] is True
    assert out["match_status"] == "unknown_object"
    assert out["kb_object_id"] is None
    assert out["category_id"] == "organic"
    assert out["item_name_vi"] == "Rác hữu cơ (món khác)"


def test_scan_endpoint_runs_stage2_support_only_and_preserves_yolo_classes():
    class FakeYOLO:
        mode = "real"
        model_version = "yolo26s-fixture"
        supported_category_ids = ["plastic", "paper", "metal", "glass", "organic", "textile"]

        def predict(self, image, filename):
            return [
                Detection(1, 0.86, [10, 10, 50, 70], "ai", "paper", model_version=self.model_version),
                Detection(5, 0.82, [60, 10, 110, 80], "ai", "textile", model_version=self.model_version),
            ]

    class FakeRefiner:
        ready = True
        model_name = "ViT-B-32"
        pretrained = "laion2b_s34b_b79k"
        waste_items = [{}] * 67

        def classify_crop(self, image, bbox_xyxy, yolo_category_id, yolo_conf=None):
            if yolo_category_id == "paper":
                return {
                    "is_waste": True,
                    "non_waste_reason": None,
                    "category_id": "paper",
                    "kb_object_id": "cardboard",
                    "item_name_vi": "Thùng carton, bìa cứng",
                    "match_status": "matched",
                    "stage2_override": False,
                    "override_note_vi": None,
                    "clip_confidence": 0.91,
                    "raw_similarity": 0.31,
                    "top_candidates": [
                        {"object_id": "cardboard", "name_vi": "Thùng carton, bìa cứng", "category_id": "paper", "prob": 0.91, "raw_similarity": 0.31}
                    ],
                    "stage2_ms": 42.0,
                }
            return {
                "is_waste": True,
                "non_waste_reason": None,
                "category_id": "textile",
                "kb_object_id": "old_tshirt",
                "item_name_vi": "Áo thun, quần áo cũ",
                "match_status": "matched",
                "stage2_override": False,
                "override_note_vi": None,
                "clip_confidence": 0.84,
                "raw_similarity": 0.29,
                "top_candidates": [
                    {"object_id": "old_tshirt", "name_vi": "Áo thun, quần áo cũ", "category_id": "textile", "prob": 0.84, "raw_similarity": 0.29}
                ],
                "stage2_ms": 38.0,
            }

    client = TestClient(build_app(detector=FakeYOLO(), clip_refiner=FakeRefiner()))
    resp = client.post("/api/v1/scans", files={"image": ("test.png", _png_bytes(), "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["stage2_enabled"] is True
    assert body["filtered_non_waste"] == 0
    assert len(body["detections"]) == 2
    for det in body["detections"]:
        assert det["stage2_override"] is False
        assert det["category_id"] == det["yolo_category_id"]
        assert det["quick_card"] is not None
        assert len(det["quick_card"]["do_now"]) >= 1
    by_cat = {det["category_id"]: det for det in body["detections"]}
    assert by_cat["paper"]["kb_object_id"] == "cardboard"
    assert by_cat["textile"]["kb_object_id"] == "old_tshirt"


def test_quick_advice_chip_recalculation():
    client = TestClient(build_app(mode="demo"))
    clean = client.post(
        "/api/v1/quick-advice",
        json={"object_id": "plastic_bottle", "answers": {"contamination": "clean"}, "source": "detected", "detected_category_id": "plastic"},
    )
    assert clean.status_code == 200
    assert clean.json()["stream_id"] == "recyclable"

    oily = client.post(
        "/api/v1/quick-advice",
        json={"object_id": "plastic_bottle", "answers": {"contamination": "food"}, "source": "detected", "detected_category_id": "plastic"},
    )
    assert oily.status_code == 200
    assert oily.json()["stream_id"] == "special_collection"
