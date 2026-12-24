"""Tests for 2-stage Strict 6-Class Support-Only YOLO + Local CLIP + Quick Advice pipeline."""
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.clip_classifier import LocalCLIPRefiner, load_clip_catalog
from backend.main import build_app
from backend.quick_advice import build_quick_card
from backend.services import Detection, dedupe_cross_class_overlaps, merge_organic_clusters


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
    assert out["item_name_vi"] == "Chưa xác định (nghi Nhựa)"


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
    assert card["stream_id"] == "unknown"
    assert card["bin_label"] == "CHƯA XÁC ĐỊNH · CẦN KIỂM TRA"
    assert card["tone"] == "neutral"
    assert card["review_status"] == "unknown_object_abstention"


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
    assert out["item_name_vi"] == "Chưa xác định (nghi Rác hữu cơ)"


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


def test_pad_to_square_preserves_tall_crop():
    tall = Image.new("RGB", (100, 320), "#ffffff")
    sq = LocalCLIPRefiner.pad_to_square(tall)
    assert sq.size == (320, 320)


def test_cross_class_hint_only_fires_on_unknown_and_beats_non_waste():
    refiner = LocalCLIPRefiner(enabled=False)
    # 1) Unknown paper with strong milk_carton signal -> hint fires
    sims = [0.15] * len(refiner.items)
    sims[refiner._item_index["paper_sheet"]] = 0.20
    sims[refiner._item_index["milk_carton"]] = 0.33
    out = refiner.score_similarities(sims, yolo_category_id="paper", yolo_conf=0.80)
    assert out["match_status"] == "unknown_object"
    assert out["cross_class_hint"] is not None
    assert out["cross_class_hint"]["object_id"] == "milk_carton"
    assert out["cross_class_hint"]["category_id"] == "composite_packaging"
    assert out["cross_class_hint"]["is_hazardous"] is False

    # 2) Same milk_carton signal but matched paper -> hint stays None
    sims_matched = list(sims)
    sims_matched[refiner._item_index["cardboard"]] = 0.28
    out_m = refiner.score_similarities(sims_matched, yolo_category_id="paper", yolo_conf=0.80)
    assert out_m["match_status"] == "matched"
    assert out_m["cross_class_hint"] is None

    # 3) Non-waste nearly tied with milk_carton -> hint suppressed
    sims_nw = list(sims)
    sims_nw[refiner._item_index["_non_waste_room_bg"]] = 0.32
    out_nw = refiner.score_similarities(sims_nw, yolo_category_id="paper", yolo_conf=0.80)
    assert out_nw["match_status"] == "unknown_object"
    assert out_nw["cross_class_hint"] is None


def test_cross_class_hint_calibrated_thresholds_026_and_008():
    refiner = LocalCLIPRefiner(enabled=False)
    # 1) raw 0.27 >= 0.26 and margin 0.27 - 0.18 = 0.09 >= 0.08 -> hint fires
    sims_ok = [0.12] * len(refiner.items)
    sims_ok[refiner._item_index["paper_sheet"]] = 0.18
    sims_ok[refiner._item_index["milk_carton"]] = 0.27
    sims_ok[refiner._item_index["_non_waste_room_bg"]] = 0.15
    out_ok = refiner.score_similarities(sims_ok, yolo_category_id="paper", yolo_conf=0.80)
    assert out_ok["match_status"] == "unknown_object"
    assert out_ok["cross_class_hint"] is not None
    assert out_ok["cross_class_hint"]["object_id"] == "milk_carton"

    # 2) raw 0.30 >= 0.26 but margin 0.30 - 0.23 = 0.07 < 0.08 -> suppresses false hazard hint
    sims_margin_fail = [0.12] * len(refiner.items)
    sims_margin_fail[refiner._item_index["aluminum_can"]] = 0.23
    sims_margin_fail[refiner._item_index["battery_aa"]] = 0.30
    sims_margin_fail[refiner._item_index["_non_waste_room_bg"]] = 0.15
    out_mf = refiner.score_similarities(sims_margin_fail, yolo_category_id="metal", yolo_conf=0.80)
    assert out_mf["match_status"] == "unknown_object"
    assert out_mf["cross_class_hint"] is None

    # 3) margin 0.25 - 0.15 = 0.10 >= 0.08 but raw 0.25 < 0.26 -> suppressed
    sims_raw_fail = [0.12] * len(refiner.items)
    sims_raw_fail[refiner._item_index["paper_sheet"]] = 0.15
    sims_raw_fail[refiner._item_index["milk_carton"]] = 0.25
    sims_raw_fail[refiner._item_index["_non_waste_room_bg"]] = 0.15
    out_rf = refiner.score_similarities(sims_raw_fail, yolo_category_id="paper", yolo_conf=0.80)
    assert out_rf["match_status"] == "unknown_object"
    assert out_rf["cross_class_hint"] is None


def test_textile_calibrated_threshold_requires_024_while_organic_requires_025():
    refiner = LocalCLIPRefiner(enabled=False)
    sims_tex_ok = [0.12] * len(refiner.items)
    sims_tex_ok[refiner._item_index["old_tshirt"]] = 0.24
    sims_tex_ok[refiner._item_index["_generic_textile"]] = 0.18
    out_tex_ok = refiner.score_similarities(sims_tex_ok, yolo_category_id="textile", yolo_conf=0.85)
    assert out_tex_ok["match_status"] == "matched"
    assert out_tex_ok["kb_object_id"] == "old_tshirt"

    sims_tex_low = [0.12] * len(refiner.items)
    sims_tex_low[refiner._item_index["old_tshirt"]] = 0.23
    sims_tex_low[refiner._item_index["_generic_textile"]] = 0.18
    out_tex_low = refiner.score_similarities(sims_tex_low, yolo_category_id="textile", yolo_conf=0.85)
    assert out_tex_low["match_status"] == "unknown_object"
    assert out_tex_low["kb_object_id"] is None

    sims_org = [0.12] * len(refiner.items)
    sims_org[refiner._item_index["fruit_peel"]] = 0.24
    sims_org[refiner._item_index["_generic_organic"]] = 0.18
    out_org = refiner.score_similarities(sims_org, yolo_category_id="organic", yolo_conf=0.85)
    assert out_org["match_status"] == "unknown_object"
    assert out_org["kb_object_id"] is None


def test_unknown_gated_override_fixes_misclassified_6cls_when_all_guards_pass():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.12] * len(refiner.items)
    sims[refiner._item_index["old_tshirt"]] = 0.17  # Below textile cutoff -> UNKNOWN
    sims[refiner._item_index["fruit_peel"]] = 0.31  # >= 0.28 and margin 0.14 >= 0.08
    sims[refiner._item_index["_generic_organic"]] = 0.25
    sims[refiner._item_index["_non_waste_room_bg"]] = 0.15

    out = refiner.score_similarities(sims, yolo_category_id="textile", yolo_conf=0.79)
    assert out["stage2_override"] is True
    assert out["category_id"] == "organic"
    assert out["kb_object_id"] == "fruit_peel"
    assert out["match_status"] == "matched"
    assert out["cross_class_hint"] is None
    assert "tự điều chỉnh" in (out["override_note_vi"] or "")
    assert len(out["top_candidates"]) == 3
    assert all(c["category_id"] == "organic" for c in out["top_candidates"])


def test_unknown_gated_override_never_auto_overrides_to_ood():
    refiner = LocalCLIPRefiner(enabled=False)
    sims = [0.12] * len(refiner.items)
    sims[refiner._item_index["paper_sheet"]] = 0.17  # UNKNOWN in paper
    sims[refiner._item_index["milk_carton"]] = 0.35  # OOD composite_packaging

    out = refiner.score_similarities(sims, yolo_category_id="paper", yolo_conf=0.85)
    assert out["stage2_override"] is False
    assert out["match_status"] == "unknown_object"
    assert out["category_id"] == "paper"
    assert out["kb_object_id"] is None
    assert out["cross_class_hint"] is not None
    assert out["cross_class_hint"]["object_id"] == "milk_carton"


def test_unknown_gated_override_stays_unknown_when_margin_or_non_waste_fails():
    refiner = LocalCLIPRefiner(enabled=False)
    # 1) Margin too small (0.29 - 0.23 = 0.06 < 0.08)
    sims_margin = [0.12] * len(refiner.items)
    sims_margin[refiner._item_index["old_tshirt"]] = 0.23
    sims_margin[refiner._item_index["fruit_peel"]] = 0.29
    out_margin = refiner.score_similarities(sims_margin, yolo_category_id="textile", yolo_conf=0.79)
    assert out_margin["stage2_override"] is False
    assert out_margin["match_status"] == "unknown_object"
    assert out_margin["category_id"] == "textile"

    # 2) Non-waste beats the candidate
    sims_nw = [0.12] * len(refiner.items)
    sims_nw[refiner._item_index["old_tshirt"]] = 0.17
    sims_nw[refiner._item_index["fruit_peel"]] = 0.30
    sims_nw[refiner._item_index["_generic_organic"]] = 0.24
    sims_nw[refiner._item_index["_non_waste_room_bg"]] = 0.31
    out_nw = refiner.score_similarities(sims_nw, yolo_category_id="textile", yolo_conf=0.79)
    assert out_nw["stage2_override"] is False
    assert out_nw["match_status"] == "unknown_object"
    assert out_nw["category_id"] == "textile"

    # 3) Borderline non-waste margin (0.30 - 0.29 = 0.01 < 0.02) must also be rejected
    sims_nw_border = [0.12] * len(refiner.items)
    sims_nw_border[refiner._item_index["old_tshirt"]] = 0.17
    sims_nw_border[refiner._item_index["fruit_peel"]] = 0.30
    sims_nw_border[refiner._item_index["_generic_organic"]] = 0.24
    sims_nw_border[refiner._item_index["_non_waste_room_bg"]] = 0.29
    out_nw_border = refiner.score_similarities(sims_nw_border, yolo_category_id="textile", yolo_conf=0.79)
    assert out_nw_border["stage2_override"] is False
    assert out_nw_border["match_status"] == "unknown_object"
    assert out_nw_border["category_id"] == "textile"

    # 4) High YOLO confidence (> 0.85) suppresses auto-override
    sims_high_conf = [0.12] * len(refiner.items)
    sims_high_conf[refiner._item_index["old_tshirt"]] = 0.17
    sims_high_conf[refiner._item_index["fruit_peel"]] = 0.31
    sims_high_conf[refiner._item_index["_generic_organic"]] = 0.25
    sims_high_conf[refiner._item_index["_non_waste_room_bg"]] = 0.15
    out_high_conf = refiner.score_similarities(sims_high_conf, yolo_category_id="textile", yolo_conf=0.91)
    assert out_high_conf["stage2_override"] is False
    assert out_high_conf["match_status"] == "unknown_object"
    assert out_high_conf["category_id"] == "textile"


def test_scan_endpoint_propagates_valid_6cls_stage2_override_and_blocks_ood_override():
    class FakeYOLO:
        mode = "real"
        model_version = "yolo26s-fixture"
        supported_category_ids = ["plastic", "paper", "metal", "glass", "organic", "textile"]

        def predict(self, image, filename):
            return [
                Detection(5, 0.79, [10, 10, 50, 70], "ai", "textile", model_version=self.model_version),
                Detection(1, 0.84, [60, 10, 110, 80], "ai", "paper", model_version=self.model_version),
            ]

    class FakeRefiner:
        ready = True
        model_name = "ViT-B-32"
        pretrained = "laion2b_s34b_b79k"
        waste_items = [{}] * 66

        def classify_crops_batch(self, image, specs):
            outs = []
            for _, cat, _ in specs:
                if cat == "textile":
                    outs.append({
                        "is_waste": True,
                        "non_waste_reason": None,
                        "category_id": "organic",
                        "kb_object_id": "fruit_peel",
                        "item_name_vi": "Vỏ trái cây",
                        "match_status": "matched",
                        "stage2_override": True,
                        "override_note_vi": "CLIP không khớp nhóm Vải và tự điều chỉnh sang Rác hữu cơ (Vỏ trái cây).",
                        "clip_confidence": 0.92,
                        "raw_similarity": 0.31,
                        "max_non_waste_similarity": 0.15,
                        "cross_class_hint": None,
                        "top_candidates": [
                            {"object_id": "fruit_peel", "name_vi": "Vỏ trái cây", "category_id": "organic", "prob": 0.92, "raw_similarity": 0.31}
                        ],
                        "stage2_ms": 20.0,
                    })
                else:
                    # Attempted OOD override must be blocked by main.py
                    outs.append({
                        "is_waste": True,
                        "non_waste_reason": None,
                        "category_id": "composite_packaging",
                        "kb_object_id": "milk_carton",
                        "item_name_vi": "Hộp sữa giấy",
                        "match_status": "matched",
                        "stage2_override": True,
                        "override_note_vi": "should be blocked",
                        "clip_confidence": 0.88,
                        "raw_similarity": 0.33,
                        "max_non_waste_similarity": 0.15,
                        "cross_class_hint": None,
                        "top_candidates": [],
                        "stage2_ms": 18.0,
                    })
            return outs

    client = TestClient(build_app(detector=FakeYOLO(), clip_refiner=FakeRefiner()))
    resp = client.post("/api/v1/scans", files={"image": ("test.png", _png_bytes(), "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    by_yolo = {det["yolo_category_id"]: det for det in body["detections"]}

    tex_det = by_yolo["textile"]
    assert tex_det["stage2_override"] is True
    assert tex_det["category_id"] == "organic"
    assert tex_det["kb_object_id"] == "fruit_peel"
    assert tex_det["quick_card"]["category_id"] == "organic"

    paper_det = by_yolo["paper"]
    assert paper_det["stage2_override"] is False
    assert paper_det["category_id"] == "paper"
    assert paper_det["quick_card"]["category_id"] == "paper"

    summary_cats = {row["category_id"] for row in body["summary"]}
    assert summary_cats == {"organic", "paper"}

    health = client.get("/api/v1/health").json()
    assert health["stage2_mode"] == "unknown_gated_override_6cls"
    assert "unknown_gated_override_6cls" in health["stage2_features"]


def test_merge_organic_clusters_collapses_fragments_without_touching_plastic():
    dets = [
        Detection(4, 0.72, [10, 10, 30, 30], "ai", "organic", model_version="v8"),
        Detection(4, 0.65, [25, 12, 48, 32], "ai", "organic", model_version="v8"),
        Detection(4, 0.81, [45, 20, 65, 45], "ai", "organic", model_version="v8"),
        Detection(4, 0.59, [58, 30, 78, 52], "ai", "organic", model_version="v8"),
        Detection(0, 0.88, [10, 10, 30, 30], "ai", "plastic", model_version="v8"),
    ]
    merged = merge_organic_clusters(dets)
    assert len(merged) == 2
    org = [d for d in merged if d.category_id == "organic"]
    pla = [d for d in merged if d.category_id == "plastic"]
    assert len(org) == 1
    assert org[0].merged_count == 4
    assert org[0].bbox_xyxy == [10, 10, 78, 52]
    assert org[0].confidence == 0.81
    assert len(pla) == 1 and pla[0].merged_count == 1


def test_dedupe_cross_class_overlaps_uses_arbiter():
    dets = [
        Detection(3, 0.62, [10, 10, 60, 80], "ai", "glass", model_version="v8"),
        Detection(0, 0.55, [12, 12, 58, 78], "ai", "plastic", model_version="v8"),
    ]
    calls = []

    def arbiter(box, cats):
        calls.append(tuple(cats))
        return "plastic"

    kept = dedupe_cross_class_overlaps(dets, iou_threshold=0.70, arbiter=arbiter)
    assert len(kept) == 1
    assert kept[0].category_id == "plastic"
    assert calls == [("glass", "plastic")]


def test_scan_tier1_recovery_promotes_verified_candidate_and_drops_weak():
    class RecoveryYOLO:
        mode = "real"
        model_version = "yolo26s-fixture"
        supported_category_ids = ["plastic", "paper", "metal", "glass", "organic", "textile"]

        def predict(self, image, filename):
            return []

        def predict_with_recovery(self, image, filename, *, conf_primary=0.35, conf_recovery=0.15):
            return [], [
                Detection(4, 0.27, [10, 10, 60, 60], "ai", "organic", model_version=self.model_version),
                Detection(5, 0.20, [70, 10, 110, 70], "ai", "textile", model_version=self.model_version),
            ]

    class BatchRefiner:
        ready = True
        model_name = "ViT-B-32"
        pretrained = "laion2b_s34b_b79k"
        waste_items = [{}] * 66

        def classify_crops_batch(self, image, specs):
            outs = []
            for _, cat, _ in specs:
                if cat == "organic":
                    outs.append({
                        "is_waste": True, "non_waste_reason": None, "category_id": "organic",
                        "kb_object_id": "leftover_food", "item_name_vi": "Thức ăn thừa đã nấu",
                        "match_status": "matched", "stage2_override": False, "override_note_vi": None,
                        "clip_confidence": 0.90, "raw_similarity": 0.31,
                        "max_non_waste_similarity": 0.19, "cross_class_hint": None,
                        "top_candidates": [], "stage2_ms": 12.0,
                    })
                else:
                    outs.append({
                        "is_waste": True, "non_waste_reason": None, "category_id": "textile",
                        "kb_object_id": "old_tshirt", "item_name_vi": "Áo thun cũ",
                        "match_status": "matched", "stage2_override": False, "override_note_vi": None,
                        "clip_confidence": 0.60, "raw_similarity": 0.22,
                        "max_non_waste_similarity": 0.18, "cross_class_hint": None,
                        "top_candidates": [], "stage2_ms": 12.0,
                    })
            return outs

    client = TestClient(build_app(detector=RecoveryYOLO(), clip_refiner=BatchRefiner()))
    resp = client.post("/api/v1/scans", files={"image": ("test.png", _png_bytes(), "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["detections"]) == 1
    assert body["detections"][0]["category_id"] == "organic"
    assert body["detections"][0]["origin"] == "ai_recovery"
    assert body["detections"][0]["kb_object_id"] == "leftover_food"
    assert any("CLIP xác minh" in w for w in body["warnings"])


def test_unknown_object_never_defaults_to_recyclable_while_coarse_only_preserves_category_stream():
    unknown_card = build_quick_card(
        object_id=None,
        category_id="metal",
        match_status="unknown_object",
        detected_category_id="metal",
    )
    assert unknown_card["mode"] == "coarse_fallback"
    assert unknown_card["match_status"] == "unknown_object"
    assert unknown_card["stream_id"] == "unknown"
    assert unknown_card["stream_id"] != "recyclable"
    assert "CHƯA XÁC ĐỊNH" in unknown_card["bin_label"]
    assert unknown_card["tone"] == "neutral"
    assert unknown_card["review_status"] == "unknown_object_abstention"

    manual_coarse = build_quick_card(
        object_id=None,
        category_id="metal",
        match_status="coarse_only",
        source="corrected",
        detected_category_id="metal",
    )
    assert manual_coarse["mode"] == "coarse_fallback"
    assert manual_coarse["match_status"] == "coarse_only"
    assert manual_coarse["stream_id"] == "recyclable"
    assert manual_coarse["review_status"] == "coarse_material_fallback"
