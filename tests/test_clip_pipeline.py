"""Tests for 2-stage Coarse-to-Fine YOLO + Local CLIP + Quick Advice pipeline."""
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


def test_clip_rejects_trash_bin_as_non_waste():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.10] * len(refiner.items)
    sims[refiner._item_index["_non_waste_trash_bin"]] = 0.33
    sims[refiner._item_index["yogurt_cup"]] = 0.22

    out = refiner.score_similarities(sims, yolo_category_id="plastic", yolo_conf=0.90)
    assert out["is_waste"] is False
    assert out["non_waste_reason"] == "_non_waste_trash_bin"


def test_clip_rejects_when_generic_anchor_beats_specific_kb():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.12] * len(refiner.items)
    sims[refiner._item_index["_generic_plastic"]] = 0.255
    sims[refiner._item_index["shampoo_bottle"]] = 0.250
    sims[refiner._item_index["plastic_bottle"]] = 0.248

    out = refiner.score_similarities(sims, yolo_category_id="plastic", yolo_conf=0.45)
    assert out["is_waste"] is True
    assert out["match_status"] == "unknown_object"
    assert out["kb_object_id"] is None


def test_clip_overrides_yolo_misclassification_for_battery():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.10] * len(refiner.items)
    cardboard_idx = refiner._item_index["cardboard"]
    battery_idx = refiner._item_index["battery_aa"]
    sims[cardboard_idx] = 0.16
    sims[battery_idx] = 0.34

    out = refiner.score_similarities(sims, yolo_category_id="paper", yolo_conf=0.86)
    assert out["is_waste"] is True
    assert out["match_status"] == "matched"
    assert out["category_id"] == "battery"
    assert out["kb_object_id"] == "battery_aa"
    assert out["stage2_override"] is True
    assert "Pin" in (out["override_note_vi"] or "")


def test_clip_rejects_unknown_object_outside_kb():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.15] * len(refiner.items)
    out = refiner.score_similarities(sims, yolo_category_id="plastic", yolo_conf=0.78)
    assert out["is_waste"] is True
    assert out["match_status"] == "unknown_object"
    assert out["kb_object_id"] is None
    assert out["category_id"] == "plastic"
    assert len(out["top_candidates"]) == 3

    card = build_quick_card(
        object_id=out["kb_object_id"],
        category_id=out["category_id"],
        match_status=out["match_status"],
        detected_category_id="plastic",
    )
    assert card["mode"] == "coarse_fallback"
    assert card["stream_id"] == "recyclable"


def test_clip_filters_non_waste_face_or_worn_clothes():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.11] * len(refiner.items)
    sims[refiner._item_index["_non_waste_worn_clothes"]] = 0.32
    sims[refiner._item_index["old_tshirt"]] = 0.21

    out = refiner.score_similarities(sims, yolo_category_id="textile", yolo_conf=0.88)
    assert out["is_waste"] is False
    assert out["non_waste_reason"] == "_non_waste_worn_clothes"


def test_scan_endpoint_runs_stage2_and_builds_quick_card():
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
                    "category_id": "battery",
                    "kb_object_id": "battery_aa",
                    "item_name_vi": "Pin tiểu, pin sạc rời",
                    "match_status": "matched",
                    "stage2_override": True,
                    "override_note_vi": "YOLO gợi ý Giấy / bìa (86%) → CLIP hiệu chỉnh: Pin tiểu, pin sạc rời (Pin / ắc quy)",
                    "clip_confidence": 0.91,
                    "raw_similarity": 0.34,
                    "top_candidates": [
                        {"object_id": "battery_aa", "name_vi": "Pin tiểu, pin sạc rời", "category_id": "battery", "prob": 0.91, "raw_similarity": 0.34}
                    ],
                    "stage2_ms": 42.0,
                }
            return {
                "is_waste": False,
                "non_waste_reason": "_non_waste_worn_clothes",
                "category_id": None,
                "kb_object_id": None,
                "item_name_vi": "Quần áo đang mặc trên người",
                "match_status": "non_waste",
                "stage2_override": True,
                "override_note_vi": "Đã lọc nhiễu",
                "clip_confidence": 0.31,
                "raw_similarity": 0.31,
                "top_candidates": [],
                "stage2_ms": 38.0,
            }

    client = TestClient(build_app(detector=FakeYOLO(), clip_refiner=FakeRefiner()))
    resp = client.post("/api/v1/scans", files={"image": ("test.png", _png_bytes(), "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["stage2_enabled"] is True
    assert body["filtered_non_waste"] == 1
    assert len(body["detections"]) == 1
    det = body["detections"][0]
    assert det["yolo_category_id"] == "paper"
    assert det["category_id"] == "battery"
    assert det["kb_object_id"] == "battery_aa"
    assert det["quick_card"]["stream_id"] == "hazardous"
    assert len(det["quick_card"]["do_now"]) >= 1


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
