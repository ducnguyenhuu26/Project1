"""Local Stage-2 CLIP fine-grained classifier (Support-Only + Unknown-Gated 6-Class Override)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from threading import Lock
from typing import Any

from PIL import Image

from .quick_advice import build_quick_card
from .recommendations import KB, OBJECTS, TAXONOMY

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
CATALOG_PATH = ROOT / "clip_catalog.json"
CATEGORY_NAMES_VI = {row["id"]: row["name_vi"] for row in TAXONOMY["categories"]}
YOLO_SIX_CLASSES: frozenset[str] = frozenset({"plastic", "paper", "metal", "glass", "organic", "textile"})
CATEGORY_MIN_RAW: dict[str, float] = {
    "plastic": 0.25,
    "paper": 0.25,
    "metal": 0.25,
    "glass": 0.25,
    "organic": 0.25,
    "textile": 0.24,
}
DEFAULT_MIN_RAW = 0.25
OVERRIDE_MIN_RAW = 0.28
OVERRIDE_MARGIN = 0.08
OVERRIDE_NW_MARGIN = 0.02
OVERRIDE_MAX_YOLO_CONF = 0.85
CROSS_HINT_MIN_RAW = 0.26
CROSS_HINT_MARGIN = 0.08
CROSS_HINT_NW_MARGIN = 0.02
DUAL_SCALE_TIGHT_WEIGHT = 0.65
DUAL_SCALE_CTX_WEIGHT = 0.35

# Inject isolated prototype dependencies if present (keeps root .venv untouched).
_PYDEPS_DIR = ROOT.parent / ".pydeps"
if _PYDEPS_DIR.is_dir() and str(_PYDEPS_DIR) not in sys.path:
    sys.path.insert(0, str(_PYDEPS_DIR))


def load_clip_catalog(path: Path = CATALOG_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items", [])
    for item in items:
        role = item.get("role") or ("kb_object" if item.get("is_waste", True) else "non_waste")
        item["role"] = role
        if item.get("is_waste", True) and role == "kb_object":
            if item["id"] not in OBJECTS:
                raise ValueError(f"clip_catalog item {item['id']!r} not found in recommendation_kb.json")
            expected_cat = OBJECTS[item["id"]]["category_id"]
            if item["category_id"] != expected_cat:
                raise ValueError(
                    f"clip_catalog item {item['id']!r} category {item['category_id']!r} != KB category {expected_cat!r}"
                )
    return items


class LocalCLIPRefiner:
    """Zero-shot fine-grained classifier with Support-Only matching and Unknown-Gated 6-class override."""

    def __init__(
        self,
        enabled: bool | None = None,
        model_name: str | None = None,
        pretrained: str | None = None,
        catalog_path: Path = CATALOG_PATH,
    ):
        env_enabled = os.getenv("CLIP_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
        self.enabled = env_enabled if enabled is None else enabled
        self.model_name = model_name or os.getenv("CLIP_MODEL", "ViT-B-32")
        self.pretrained = pretrained or os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")
        self.items = load_clip_catalog(catalog_path)
        self.waste_items = [item for item in self.items if item.get("role") == "kb_object"]
        self.generic_items = [item for item in self.items if item.get("role") == "generic_anchor"]
        self.non_waste_items = [item for item in self.items if not item.get("is_waste", True)]
        self.ready = False
        self.load_error: str | None = None
        self.load_ms: float | None = None

        self._lock = Lock()
        self._torch = None
        self._model = None
        self._preprocess = None
        self._text_features = None
        # Keep index ranges for fast lookup
        self._item_index = {item["id"]: idx for idx, item in enumerate(self.items)}
        self._waste_indices = [idx for idx, item in enumerate(self.items) if item.get("role") == "kb_object"]
        self._yolo_waste_indices = [
            idx for idx in self._waste_indices if self.items[idx]["category_id"] in YOLO_SIX_CLASSES
        ]
        self._generic_by_cat = {
            item["category_id"]: idx for idx, item in enumerate(self.items) if item.get("role") == "generic_anchor"
        }
        self._waste_indices_by_cat: dict[str, list[int]] = {}
        for idx in self._waste_indices:
            self._waste_indices_by_cat.setdefault(self.items[idx]["category_id"], []).append(idx)
        self._non_waste_indices = [idx for idx, item in enumerate(self.items) if not item.get("is_waste", True)]
        self._object_stream: dict[str, str] = {}
        for idx in self._waste_indices:
            item = self.items[idx]
            oid = item["id"]
            cat = item["category_id"]
            try:
                card = build_quick_card(
                    object_id=oid,
                    category_id=cat,
                    match_status="matched",
                    source="detected",
                    detected_category_id=cat,
                )
                self._object_stream[oid] = card["stream_id"]
            except (KeyError, ValueError):
                self._object_stream[oid] = OBJECTS.get(oid, {}).get("default_stream", "recyclable")

        if self.enabled:
            self._load_model()

    def _load_model(self) -> None:
        started = time.perf_counter()
        try:
            import open_clip
            import torch
            import torch.nn.functional as F

            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device="cpu",
            )
            model.eval()

            catalog_hash = hashlib.sha256(
                f"{self.model_name}:{self.pretrained}:{CATALOG_PATH.read_text(encoding='utf-8')}".encode("utf-8")
            ).hexdigest()[:12]
            cache_dir = ROOT.parent / "outputs"
            cache_path = cache_dir / f".clip_text_cache_{catalog_hash}.pt"
            if cache_path.is_file():
                cached = torch.load(cache_path, map_location="cpu", weights_only=True)
                if isinstance(cached, torch.Tensor) and cached.shape[0] == len(self.items):
                    self._text_features = cached
            if self._text_features is None:
                tokenizer = open_clip.get_tokenizer(self.model_name)
                # Prompt-ensemble each item's visual descriptions into one normalized prototype vector.
                item_embeddings = []
                with torch.inference_mode():
                    for item in self.items:
                        prompts = [f"a photo of {text}" for text in item["prompts"]]
                        tokens = tokenizer(prompts)
                        feats = model.encode_text(tokens)
                        feats = F.normalize(feats, dim=-1)
                        proto = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1)
                        item_embeddings.append(proto.squeeze(0))
                    self._text_features = torch.stack(item_embeddings, dim=0)  # [M, D]
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(self._text_features, cache_path)
                except OSError:
                    pass

            self._torch = torch
            self._model = model
            self._preprocess = preprocess
            self.ready = True
            self.load_ms = round((time.perf_counter() - started) * 1000, 1)
            logger.info(
                "LocalCLIPRefiner ready (%s/%s, %d catalog items, %.1f ms)",
                self.model_name,
                self.pretrained,
                len(self.items),
                self.load_ms,
            )
        except Exception as exc:
            self.load_error = str(exc)
            self.ready = False
            logger.warning("LocalCLIPRefiner unavailable (%s); falling back to YOLO coarse classes.", exc)

    @staticmethod
    def pad_to_square(crop: Image.Image) -> Image.Image:
        """Letterbox-pad a rectangular crop to a square canvas using median outer-border RGB."""
        w, h = crop.size
        if w == h:
            return crop
        rgb = crop.convert("RGB")
        pixels = rgb.load()
        assert pixels is not None
        border_r: list[int] = []
        border_g: list[int] = []
        border_b: list[int] = []
        step_x = max(1, w // 32)
        step_y = max(1, h // 32)
        for x in range(0, w, step_x):
            for y in (0, h - 1):
                r, g, b = pixels[x, y]
                border_r.append(r)
                border_g.append(g)
                border_b.append(b)
        for y in range(0, h, step_y):
            for x in (0, w - 1):
                r, g, b = pixels[x, y]
                border_r.append(r)
                border_g.append(g)
                border_b.append(b)
        def _median(vals: list[int]) -> int:
            if not vals:
                return 128
            s = sorted(vals)
            mid = len(s) // 2
            return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) // 2

        fill = (_median(border_r), _median(border_g), _median(border_b))
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), fill)
        canvas.paste(rgb, ((side - w) // 2, (side - h) // 2))
        return canvas

    def dual_scale_crops(self, image: Image.Image, bbox_xyxy: list[float]) -> tuple[Image.Image, Image.Image]:
        tight = self.pad_to_square(self.crop_with_padding(image, bbox_xyxy, pad_ratio=0.06))
        ctx = self.pad_to_square(self.crop_with_padding(image, bbox_xyxy, pad_ratio=0.24))
        return tight, ctx

    def _encode_dual_scale_batch(self, crop_pairs: list[tuple[Image.Image, Image.Image]]) -> list[list[float]]:
        assert self._torch is not None and self._model is not None and self._preprocess is not None
        import torch.nn.functional as F

        if not crop_pairs:
            return []
        tensors = []
        for tight, ctx in crop_pairs:
            tensors.append(self._preprocess(tight))
            tensors.append(self._preprocess(ctx))
        batch = self._torch.stack(tensors, dim=0)
        with self._lock, self._torch.inference_mode():
            feats = self._model.encode_image(batch)
            feats = F.normalize(feats, dim=-1)
            tight_feats = feats[0::2]
            ctx_feats = feats[1::2]
            fused = F.normalize(
                DUAL_SCALE_TIGHT_WEIGHT * tight_feats + DUAL_SCALE_CTX_WEIGHT * ctx_feats,
                dim=-1,
            )
            sims = fused @ self._text_features.T  # [N, M]
        return [[float(x) for x in row] for row in sims.tolist()]

    def _encode_crop(self, crop: Image.Image) -> list[float]:
        assert self._torch is not None and self._model is not None and self._preprocess is not None
        import torch.nn.functional as F

        sq_crop = self.pad_to_square(crop)
        tensor = self._preprocess(sq_crop).unsqueeze(0)
        with self._lock, self._torch.inference_mode():
            img_feat = self._model.encode_image(tensor)
            img_feat = F.normalize(img_feat, dim=-1)
            sims = (img_feat @ self._text_features.T).squeeze(0)
        return [float(x) for x in sims.tolist()]

    def max_non_waste_similarity(self, raw_sims: list[float]) -> float:
        return max((raw_sims[i] for i in self._non_waste_indices), default=-1.0)

    def arbitrate_classes(
        self,
        image: Image.Image,
        bbox_xyxy: list[float],
        candidate_categories: list[str],
    ) -> str | None:
        """Pick the candidate coarse category with highest CLIP similarity for overlapping cross-class boxes."""
        if not self.ready or not candidate_categories:
            return None
        unique_cats = [c for c in dict.fromkeys(candidate_categories) if c in self._waste_indices_by_cat]
        if len(unique_cats) < 2:
            return unique_cats[0] if unique_cats else None
        pair = self.dual_scale_crops(image, bbox_xyxy)
        raw_sims = self._encode_dual_scale_batch([pair])[0]
        best_cat = max(
            unique_cats,
            key=lambda cat: max((raw_sims[i] for i in self._waste_indices_by_cat[cat]), default=-1.0),
        )
        return best_cat

    @staticmethod
    def crop_with_padding(image: Image.Image, bbox_xyxy: list[float], pad_ratio: float = 0.12) -> Image.Image:
        x1, y1, x2, y2 = bbox_xyxy
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        px = bw * pad_ratio
        py = bh * pad_ratio
        left = max(0, int(round(x1 - px)))
        top = max(0, int(round(y1 - py)))
        right = min(image.width, int(round(x2 + px)))
        bottom = min(image.height, int(round(y2 + py)))
        if right <= left + 4 or bottom <= top + 4:
            return image
        return image.crop((left, top, right, bottom))

    def _coarse_only_result(self, yolo_category_id: str | None, *, label_prefix: bool = False) -> dict[str, Any]:
        coarse_name = CATEGORY_NAMES_VI.get(yolo_category_id or "", "Chưa xác định")
        short_coarse = coarse_name.split("/")[0].strip()
        return {
            "is_waste": True,
            "non_waste_reason": None,
            "category_id": yolo_category_id,
            "kb_object_id": None,
            "item_name_vi": f"Nhóm {short_coarse}" if label_prefix else short_coarse,
            "match_status": "coarse_only",
            "stage2_override": False,
            "override_note_vi": None,
            "clip_confidence": None,
            "raw_similarity": None,
            "max_non_waste_similarity": None,
            "cross_class_hint": None,
            "top_candidates": [],
            "stage2_ms": 0.0,
        }

    def classify_crops_batch(
        self,
        image: Image.Image,
        specs: list[tuple[list[float], str | None, float | None]],
    ) -> list[dict[str, Any]]:
        """Encode multiple detections in one batched dual-scale CLIP forward pass."""
        if not specs:
            return []
        if not self.ready:
            return [self._coarse_only_result(cat, label_prefix=True) for _, cat, _ in specs]

        started = time.perf_counter()
        crop_pairs = [self.dual_scale_crops(image, bbox) for bbox, _, _ in specs]
        sims_batch = self._encode_dual_scale_batch(crop_pairs)
        per_ms = round((time.perf_counter() - started) * 1000 / len(specs), 2)
        return [
            self.score_similarities(sims, cat, conf, per_ms)
            for sims, (_, cat, conf) in zip(sims_batch, specs)
        ]

    def classify_crop(
        self,
        image: Image.Image,
        bbox_xyxy: list[float],
        yolo_category_id: str | None,
        yolo_conf: float | None = None,
    ) -> dict[str, Any]:
        """Classify a cropped detection into a fine-grained KB object within YOLO's category."""
        return self.classify_crops_batch(image, [(bbox_xyxy, yolo_category_id, yolo_conf)])[0]

    def _compute_cross_class_hint(
        self,
        raw_sims: list[float],
        yolo_category_id: str | None,
        top1_raw: float,
        best_in_cat_raw: float,
        max_non_waste: float,
    ) -> dict[str, Any] | None:
        other_indices = [
            idx for idx in self._waste_indices if self.items[idx]["category_id"] != yolo_category_id
        ]
        if not other_indices:
            return None
        other_idx = max(other_indices, key=lambda idx: raw_sims[idx])
        other_item = self.items[other_idx]
        other_raw = raw_sims[other_idx]
        if other_raw < CROSS_HINT_MIN_RAW:
            return None
        if other_raw < top1_raw + CROSS_HINT_MARGIN or other_raw < best_in_cat_raw + CROSS_HINT_MARGIN:
            return None
        if max_non_waste >= 0.0 and other_raw < max_non_waste + CROSS_HINT_NW_MARGIN:
            return None
        other_gen_idx = self._generic_by_cat.get(other_item["category_id"])
        if other_gen_idx is not None and raw_sims[other_gen_idx] >= 0.0 and other_raw < raw_sims[other_gen_idx]:
            return None
        return {
            "object_id": other_item["id"],
            "name_vi": other_item["name_vi"],
            "category_id": other_item["category_id"],
            "raw_similarity": round(float(other_raw), 3),
            "is_hazardous": bool(other_item.get("is_hazardous_override", False)),
        }

    def _try_unknown_gated_override(
        self,
        raw_sims: list[float],
        yolo_category_id: str | None,
        yolo_conf: float | None,
        best_in_cat_raw: float,
        max_non_waste: float,
    ) -> dict[str, Any] | None:
        """Auto-override strictly inside YOLO's 6 classes when in-class match is UNKNOWN and all 5 guards pass (T, Margin, Generic, Non-Waste, YOLO conf <= 0.85)."""
        import math

        if yolo_category_id not in YOLO_SIX_CLASSES:
            return None
        if yolo_conf is not None and yolo_conf > OVERRIDE_MAX_YOLO_CONF:
            return None
        other_indices = [
            idx for idx in self._yolo_waste_indices if self.items[idx]["category_id"] != yolo_category_id
        ]
        if not other_indices:
            return None

        other_idx = max(other_indices, key=lambda idx: raw_sims[idx])
        other_item = self.items[other_idx]
        other_raw = raw_sims[other_idx]

        # Guard 1: strong absolute cosine similarity
        if other_raw < OVERRIDE_MIN_RAW:
            return None
        # Guard 2: clear margin above best item inside YOLO's predicted category
        if (other_raw - best_in_cat_raw) < OVERRIDE_MARGIN:
            return None
        # Guard 3: must beat the target category's generic anchor
        new_cat = other_item["category_id"]
        other_gen_idx = self._generic_by_cat.get(new_cat)
        if other_gen_idx is not None and raw_sims[other_gen_idx] >= 0.0 and other_raw < raw_sims[other_gen_idx]:
            return None
        # Guard 4: must beat non-waste anchors by OVERRIDE_NW_MARGIN
        if max_non_waste >= 0.0 and other_raw < max_non_waste + OVERRIDE_NW_MARGIN:
            return None

        new_cat_indices = self._waste_indices_by_cat.get(new_cat, [])
        new_logits = [raw_sims[i] * 65.0 for i in new_cat_indices]
        max_nl = max(new_logits)
        new_exps = [math.exp(v - max_nl) for v in new_logits]
        sum_new_exps = sum(new_exps)
        new_cat_probs = {idx: new_exps[pos] / sum_new_exps for pos, idx in enumerate(new_cat_indices)}
        new_ranked = sorted(new_cat_indices, key=lambda idx: raw_sims[idx], reverse=True)
        new_top_candidates = [
            {
                "object_id": self.items[idx]["id"],
                "name_vi": self.items[idx]["name_vi"],
                "category_id": self.items[idx]["category_id"],
                "prob": round(float(new_cat_probs[idx]), 3),
                "raw_similarity": round(float(raw_sims[idx]), 3),
            }
            for idx in new_ranked[:3]
        ]

        old_vi = CATEGORY_NAMES_VI.get(yolo_category_id, yolo_category_id).split("/")[0].strip()
        new_vi = CATEGORY_NAMES_VI.get(new_cat, new_cat).split("/")[0].strip()
        override_note_vi = f"CLIP không khớp nhóm {old_vi} và tự điều chỉnh sang {new_vi} ({other_item['name_vi']})."

        return {
            "is_waste": True,
            "non_waste_reason": None,
            "category_id": new_cat,
            "kb_object_id": other_item["id"],
            "item_name_vi": other_item["name_vi"],
            "match_status": "matched",
            "stage2_override": True,
            "override_note_vi": override_note_vi,
            "clip_confidence": round(float(new_cat_probs[other_idx]), 3),
            "raw_similarity": round(float(other_raw), 4),
            "max_non_waste_similarity": round(float(max_non_waste), 4),
            "cross_class_hint": None,
            "top_candidates": new_top_candidates,
            "stage2_ms": 0.0,
        }

    def score_similarities(
        self,
        raw_sims: list[float],
        yolo_category_id: str | None,
        yolo_conf: float | None = None,
        stage2_ms: float = 0.0,
    ) -> dict[str, Any]:
        """Support-Only scoring inside YOLO's class, with Unknown-Gated 6-class override fallback."""
        import math

        coarse_name = CATEGORY_NAMES_VI.get(yolo_category_id or "", "Chưa xác định")
        short_coarse = coarse_name.split("/")[0].strip()
        cat_indices = self._waste_indices_by_cat.get(yolo_category_id or "", [])

        if not cat_indices:
            out = self._coarse_only_result(yolo_category_id, label_prefix=False)
            out["stage2_ms"] = stage2_ms
            return out

        # Softmax strictly over KB items belonging to YOLO's predicted category (temperature=65).
        cat_logits = [raw_sims[i] * 65.0 for i in cat_indices]
        max_l = max(cat_logits)
        exps = [math.exp(v - max_l) for v in cat_logits]
        sum_exps = sum(exps)
        cat_probs = {idx: exps[pos] / sum_exps for pos, idx in enumerate(cat_indices)}

        ranked = sorted(cat_indices, key=lambda idx: raw_sims[idx], reverse=True)
        best_in_cat_raw = raw_sims[ranked[0]]

        # Hierarchical stream selection: sum softmax probs per stream inside YOLO's category, then pick top item.
        stream_probs: dict[str, float] = {}
        stream_best_idx: dict[str, int] = {}
        for idx in ranked:
            oid = self.items[idx]["id"]
            stream = self._object_stream.get(oid, "recyclable")
            stream_probs[stream] = stream_probs.get(stream, 0.0) + cat_probs[idx]
            stream_best_idx.setdefault(stream, idx)
        winning_stream = max(stream_probs.items(), key=lambda kv: kv[1])[0]
        top1_idx = stream_best_idx[winning_stream]
        top1_item = self.items[top1_idx]
        top1_raw = raw_sims[top1_idx]
        top1_prob = cat_probs[top1_idx]

        # Build top-3 alternatives strictly inside YOLO's predicted category.
        top_candidates = [
            {
                "object_id": self.items[idx]["id"],
                "name_vi": self.items[idx]["name_vi"],
                "category_id": self.items[idx]["category_id"],
                "prob": round(float(cat_probs[idx]), 3),
                "raw_similarity": round(float(raw_sims[idx]), 3),
            }
            for idx in ranked[:3]
        ]

        max_non_waste = self.max_non_waste_similarity(raw_sims)
        min_raw = CATEGORY_MIN_RAW.get(yolo_category_id or "", DEFAULT_MIN_RAW)

        # Precision-first unknown fallback when similarity is below per-category threshold or beaten by generic anchor.
        gen_idx = self._generic_by_cat.get(yolo_category_id or "")
        generic_sim = raw_sims[gen_idx] if gen_idx is not None else -1.0
        if top1_raw < min_raw or (generic_sim >= 0.0 and top1_raw < generic_sim):
            override = self._try_unknown_gated_override(
                raw_sims,
                yolo_category_id,
                yolo_conf=yolo_conf,
                best_in_cat_raw=best_in_cat_raw,
                max_non_waste=max_non_waste,
            )
            if override is not None:
                override["stage2_ms"] = stage2_ms
                return override
            hint = self._compute_cross_class_hint(
                raw_sims,
                yolo_category_id,
                top1_raw=top1_raw,
                best_in_cat_raw=best_in_cat_raw,
                max_non_waste=max_non_waste,
            )
            return {
                "is_waste": True,
                "non_waste_reason": None,
                "category_id": yolo_category_id,
                "kb_object_id": None,
                "item_name_vi": f"Chưa xác định (nghi {short_coarse})",
                "match_status": "unknown_object",
                "stage2_override": False,
                "override_note_vi": "CLIP chưa khớp rõ món mẫu trong phạm vi hỗ trợ; giữ trạng thái chưa xác định để người dùng kiểm tra.",
                "clip_confidence": round(float(top1_prob), 3),
                "raw_similarity": round(float(top1_raw), 4),
                "max_non_waste_similarity": round(float(max_non_waste), 4),
                "cross_class_hint": hint,
                "top_candidates": top_candidates,
                "stage2_ms": stage2_ms,
            }

        return {
            "is_waste": True,
            "non_waste_reason": None,
            "category_id": yolo_category_id,
            "kb_object_id": top1_item["id"],
            "item_name_vi": top1_item["name_vi"],
            "match_status": "matched",
            "stage2_override": False,
            "override_note_vi": None,
            "clip_confidence": round(float(top1_prob), 3),
            "raw_similarity": round(float(top1_raw), 4),
            "max_non_waste_similarity": round(float(max_non_waste), 4),
            "cross_class_hint": None,
            "top_candidates": top_candidates,
            "stage2_ms": stage2_ms,
        }
