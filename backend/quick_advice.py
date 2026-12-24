"""Flexible Quick-Action Card builder backed by the deterministic KB & safety rules."""
from __future__ import annotations

from typing import Any

from .recommendations import KB, OBJECTS, QUESTIONS, RESPONSE_OBJECTS, STREAMS, recommend
from .services import MATERIALS, TAXONOMY_ITEMS

STREAM_VISUALS: dict[str, dict[str, Any]] = {
    "hazardous": {
        "bin_label": "NGUY HẠI · THU GOM RIÊNG",
        "bin_color": "#b42318",
        "tone": "danger",
        "priority": 1,
    },
    "medical": {
        "bin_label": "CHẤT THẢI Y TẾ",
        "bin_color": "#991b1b",
        "tone": "danger",
        "priority": 1,
    },
    "sharps": {
        "bin_label": "VẬT SẮC NHỌN · BỌC KÍN",
        "bin_color": "#c2410c",
        "tone": "danger",
        "priority": 2,
    },
    "ewaste": {
        "bin_label": "THU HỒI ĐIỆN TỬ",
        "bin_color": "#6d28d9",
        "tone": "warning",
        "priority": 3,
    },
    "special_collection": {
        "bin_label": "THU GOM RIÊNG / KIỂM TRA ĐIỂM NHẬN",
        "bin_color": "#b45309",
        "tone": "warning",
        "priority": 4,
    },
    "organic": {
        "bin_label": "RÁC HỮU CƠ / Ủ PHÂN",
        "bin_color": "#15803d",
        "tone": "organic",
        "priority": 5,
    },
    "recyclable": {
        "bin_label": "TÁI CHẾ / VE CHAI",
        "bin_color": "#1d4ed8",
        "tone": "recyclable",
        "priority": 6,
    },
    "reuse": {
        "bin_label": "ƯU TIÊN TÁI SỬ DỤNG / CHO TẶNG",
        "bin_color": "#0f766e",
        "tone": "reuse",
        "priority": 6,
    },
    "residual": {
        "bin_label": "RÁC SINH HOẠT CÒN LẠI",
        "bin_color": "#475569",
        "tone": "neutral",
        "priority": 7,
    },
    "unknown": {
        "bin_label": "CHƯA XÁC ĐỊNH · CẦN KIỂM TRA",
        "bin_color": "#64748b",
        "tone": "neutral",
        "priority": 4,
    },
}

CATEGORY_DEFAULT_STREAM: dict[str, str] = {
    "plastic": "recyclable",
    "paper": "recyclable",
    "metal": "recyclable",
    "glass": "recyclable",
    "organic": "organic",
    "textile": "reuse",
    "battery": "hazardous",
    "e_waste": "ewaste",
    "chemical_container": "hazardous",
    "sharps": "sharps",
    "sanitary_waste": "residual",
    "composite_packaging": "special_collection",
    "ceramic": "residual",
    "wood": "special_collection",
    "rubber": "special_collection",
    "cigarette_litter": "residual",
}


def conservative_default_answers(object_id: str) -> dict[str, str]:
    """Build safe default answers so users see an Action Card immediately without a 5-step form."""
    item = OBJECTS[object_id]
    cat = item["category_id"]
    defaults: dict[str, str] = {}
    for qid in item["question_ids"]:
        allowed = {opt["id"] for opt in QUESTIONS[qid]["options"]}
        if qid == "contamination":
            if cat in {"chemical_container", "battery", "sharps", "sanitary_waste"}:
                defaults[qid] = "unknown" if "unknown" in allowed else next(iter(allowed))
            else:
                defaults[qid] = "clean" if "clean" in allowed else "unknown"
        elif qid == "condition":
            # Never auto-assume reusable/safe for glass or damaged risk items; keep packaging pragmatic.
            if cat in {"glass", "ceramic", "sharps"} or item["default_stream"] == "reuse":
                defaults[qid] = "unknown" if "unknown" in allowed else "damaged"
            else:
                defaults[qid] = "damaged" if "damaged" in allowed else "unknown"
        elif qid == "hot":
            defaults[qid] = "no"  # Never assume cigarette butt is cool from a 2D photo
        elif qid == "pressure":
            defaults[qid] = "yes"  # Assume pressurized aerosol unless confirmed empty
        elif qid == "chemical_state":
            defaults[qid] = "yes"  # Assume chemical container may hold residue
        elif qid == "battery_state":
            defaults[qid] = "unknown"
        elif qid == "bulb_type":
            defaults[qid] = "unknown"
        elif qid == "coating":
            defaults[qid] = "yes"
        elif qid == "sharp":
            defaults[qid] = "yes" if item["category_id"] == "sharps" else "no"
        elif qid == "material":
            defaults[qid] = "unknown"
        else:
            defaults[qid] = QUESTIONS[qid]["options"][-1]["id"]
    return defaults


def _quick_chips_for_object(
    object_id: str, answers: dict[str, str], explicit_answers: dict[str, str]
) -> list[dict[str, Any]]:
    item = OBJECTS[object_id]
    chips = []
    for qid in item["question_ids"]:
        q = QUESTIONS[qid]
        if object_id == "banana_peel" and qid == "contamination":
            chips.append({
                "question_id": qid,
                "label": "Vỏ chuối có nghi dính hóa chất hoặc chất lạ không?",
                "selected": explicit_answers.get(qid),
                "options": [
                    {"id": "clean", "label": "Không thấy"},
                    {"id": "hazardous", "label": "Có / nghi có"},
                    {"id": "unknown", "label": "Không chắc"},
                ],
            })
            continue
        chips.append({
            "question_id": qid,
            "label": q["label"],
            "selected": explicit_answers.get(qid),
            "options": q["options"],
        })
    return chips


def build_quick_card(
    object_id: str | None = None,
    category_id: str | None = None,
    answers: dict[str, str] | None = None,
    *,
    match_status: str = "matched",
    source: str = "detected",
    detected_category_id: str | None = None,
) -> dict[str, Any]:
    """Return a concise, actionable guidance card from either the 201-item KB or coarse material fallback."""
    if object_id and object_id in OBJECTS:
        item = OBJECTS[object_id]
        effective_answers = conservative_default_answers(object_id)
        if answers:
            for key, value in answers.items():
                if key in item["question_ids"]:
                    effective_answers[key] = value
        rec = recommend(
            object_id,
            effective_answers,
            source=source if (source in {"detected", "corrected"} and detected_category_id) else "manual",
            detected_category_id=detected_category_id if source in {"detected", "corrected"} else None,
        )
        stream_id = rec["stream_id"]
        visual = STREAM_VISUALS.get(stream_id, STREAM_VISUALS["residual"])
        steps = [s for s in rec.get("practical_steps", []) if s][:3]
        if not steps and rec.get("recommendation"):
            steps = [rec["recommendation"]]
        if rec.get("safety_override") and not answers and item["default_stream"] not in {"hazardous", "medical", "sharps"}:
            # Before the user confirms a condition, show conditional item steps.
            steps = [step["text"] for step in RESPONSE_OBJECTS[object_id]["guidance"]["practical_steps"][:3]]
        elif rec.get("safety_override"):
            # A safety decision takes precedence over ordinary reuse or sorting steps.
            steps = [rec["recommendation"]]
        primary_advice = rec["recommendation"] if rec.get("safety_override") else (rec.get("context_response") or rec["recommendation"])

        return {
            "mode": "kb_object",
            "match_status": match_status,
            "object_id": object_id,
            "object_name": rec["object_name"],
            "category_id": rec["category_id"],
            "stream_id": stream_id,
            "stream_label": rec["stream_label"],
            "bin_label": visual["bin_label"],
            "bin_color": visual["bin_color"],
            "tone": visual["tone"],
            "priority": visual["priority"],
            "headline": rec["headline"],
            "primary_advice": primary_advice,
            "do_now": steps,
            "avoid_now": rec.get("avoid", [])[:2],
            "cautions": (rec.get("cautions", [])[1:] if object_id == "banana_peel" and rec.get("safety_override") else rec.get("cautions", []))[:2],
            "quick_chips": _quick_chips_for_object(object_id, effective_answers, answers or {}),
            "answers": effective_answers,
            "why": rec.get("why"),
            "next_step": None if rec.get("safety_override") or rec.get("next_step") in steps else rec.get("next_step"),
            "sources": rec.get("sources", []),
            "notice": rec.get("notice"),
            "review_status": rec.get("review_status"),
            "safety_override": rec.get("safety_override", False),
        }

    # Open-set / Unknown object fallback (when item is NOT in the 201-object KB or CLIP couldn't match cleanly).
    cat_key = category_id if (category_id and category_id in TAXONOMY_ITEMS) else "plastic"
    cat_info = TAXONOMY_ITEMS.get(cat_key, {})
    mat = MATERIALS.get(cat_key) or MATERIALS.get(cat_info.get("material_id", ""), {})
    cat_name = cat_info.get("name_vi") or mat.get("name") or "Chưa xác định"

    is_unknown_abstention = match_status in {"unknown_object", "matched"}
    if is_unknown_abstention:
        visual = STREAM_VISUALS["unknown"]
        do_now = [
            "Kiểm tra chất liệu thực tế và chọn món gần đúng trong danh sách gợi ý hoặc tra cứu 201 mục KB bên dưới.",
            "Giữ riêng tạm thời nếu nghi là bao bì nhiều lớp (hộp sữa, cốc giấy tráng nhựa), pin, đồ điện tử hoặc có dính dầu mỡ/hóa chất.",
        ]
        if mat.get("do"):
            do_now.append(f"Chỉ áp dụng hướng dẫn nhóm {cat_name} nếu bạn tự xác nhận đúng chất liệu: {mat['do'][0]}")
        avoid_now = [
            "Không mặc định bỏ vào thùng tái chế khi chưa xác định rõ loại vật liệu hoặc tình trạng sạch.",
            "Không trộn chung với rác ướt hoặc rác nguy hại khi chưa chắc chắn.",
        ]
        cautions = ([mat["caution"]] if mat.get("caution") else [])[:2]

        return {
            "mode": "coarse_fallback",
            "match_status": "unknown_object",
            "object_id": None,
            "object_name": f"Chưa xác định rõ (nghi nhóm {cat_name})",
            "category_id": cat_key,
            "stream_id": "unknown",
            "stream_label": "Chưa xác định (cần kiểm tra)",
            "bin_label": visual["bin_label"],
            "bin_color": visual["bin_color"],
            "tone": visual["tone"],
            "priority": visual["priority"],
            "headline": f"Hệ thống chưa xác định chắc chắn món đồ này (Stage 1 nghi nhóm {cat_name}) — chưa xếp vào luồng Tái chế.",
            "primary_advice": f"Món đồ chưa khớp rõ mẫu nào trong phạm vi nhận diện tự động (có thể thuộc nhóm {cat_name} hoặc nằm ngoài 6 nhóm hỗ trợ). Vui lòng chọn món gần đúng hoặc tra cứu thủ công trong 201 mục KB.",
            "do_now": do_now,
            "avoid_now": avoid_now,
            "cautions": cautions,
            "quick_chips": [],
            "answers": {},
            "why": "Hệ thống áp dụng nguyên tắc Precision-First: khi không chắc chắn tên vật thể hoặc gặp món ngoài 6 nhóm huấn luyện, hệ thống giữ trạng thái CHƯA XÁC ĐỊNH thay vì đoán bừa luồng xử lý.",
            "next_step": mat.get("vn_tip"),
            "sources": [],
            "notice": KB["notice"],
            "review_status": "unknown_object_abstention",
        }

    stream_id = CATEGORY_DEFAULT_STREAM.get(cat_key, "special_collection")
    visual = STREAM_VISUALS.get(stream_id, STREAM_VISUALS["special_collection"])

    do_now = list(mat.get("do", []))[:3] or [
        "Kiểm tra chất liệu thực tế và mức độ sạch trước khi bỏ chung.",
        "Giữ riêng nếu nghi ngờ dính dầu mỡ, pin hoặc hóa chất.",
    ]
    avoid_now = list(mat.get("avoid", []))[:2] or ["Không đốt hoặc trộn chung với rác ướt nếu chưa rõ loại."]
    cautions = [mat["caution"]] if mat.get("caution") else []
    if mat.get("vn_tip"):
        cautions.append(mat["vn_tip"])

    return {
        "mode": "coarse_fallback",
        "match_status": match_status,
        "object_id": None,
        "object_name": f"Vật thể thuộc nhóm {cat_name}",
        "category_id": cat_key,
        "stream_id": stream_id,
        "stream_label": STREAMS.get(stream_id, visual["bin_label"]),
        "bin_label": visual["bin_label"],
        "bin_color": visual["bin_color"],
        "tone": visual["tone"],
        "priority": visual["priority"],
        "headline": f"Món đồ này chưa khớp chính xác tên trong 201 mục KB — tạm áp dụng quy tắc nhóm {cat_name}.",
        "primary_advice": mat.get("description") or f"Vật thể mang đặc điểm nhóm {cat_name}; hãy chọn món gần đúng hoặc hỏi Trợ lý AI để nhận hướng dẫn sát nhất.",
        "do_now": do_now,
        "avoid_now": avoid_now,
        "cautions": cautions[:2],
        "quick_chips": [],
        "answers": {},
        "why": "Hệ thống nhận diện an toàn theo nguyên tắc: khi không chắc chắn tên vật thể cụ thể, giữ hướng dẫn ở mức nhóm vật liệu và mời người dùng chọn món gần nhất hoặc hỏi Trợ lý AI.",
        "next_step": mat.get("vn_tip"),
        "sources": [],
        "notice": KB["notice"],
        "review_status": "coarse_material_fallback",
    }
