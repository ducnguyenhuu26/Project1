"""Local Stage-2 CLIP fine-grained classifier and OOD/unknown guardrail."""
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

from .recommendations import KB, OBJECTS, TAXONOMY

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
CATALOG_PATH = ROOT / "clip_catalog.json"
CATEGORY_NAMES_VI = {row["id"]: row["name_vi"] for row in TAXONOMY["categories"]}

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
    """Zero-shot fine-grained classifier on YOLO bounding-box crops using local OpenCLIP."""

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
        self._generic_by_cat = {
            item["category_id"]: idx for idx, item in enumerate(self.items) if item.get("role") == "generic_anchor"
        }
        self._non_waste_indices = [idx for idx, item in enumerate(self.items) if not item.get("is_waste", True)]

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

    def _encode_crop(self, crop: Image.Image) -> list[float]:
        assert self._torch is not None and self._model is not None and self._preprocess is not None
        import torch.nn.functional as F

        tensor = self._preprocess(crop).unsqueeze(0)
        with self._lock, self._torch.inference_mode():
            img_feat = self._model.encode_image(tensor)
            img_feat = F.normalize(img_feat, dim=-1)
            sims = (img_feat @ self._text_features.T).squeeze(0)
        return [float(x) for x in sims.tolist()]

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

    def classify_crop(
        self,
        image: Image.Image,
        bbox_xyxy: list[float],
        yolo_category_id: str | None,
        yolo_conf: float | None = None,
    ) -> dict[str, Any]:
        """Classify a cropped detection into a KB object, detect YOLO errors, or reject unknown/non-waste."""
        coarse_name = CATEGORY_NAMES_VI.get(yolo_category_id or "", "Chưa xác định")
        if not self.ready:
            return {
                "is_waste": True,
                "non_waste_reason": None,
                "category_id": yolo_category_id,
                "kb_object_id": None,
                "item_name_vi": f"Nhóm {coarse_name}",
                "match_status": "coarse_only",
                "stage2_override": False,
                "override_note_vi": None,
                "clip_confidence": None,
                "raw_similarity": None,
                "top_candidates": [],
                "stage2_ms": 0.0,
            }

        started = time.perf_counter()
        crop = self.crop_with_padding(image, bbox_xyxy)
        raw_sims = self._encode_crop(crop)
        return self.score_similarities(raw_sims, yolo_category_id, yolo_conf, round((time.perf_counter() - started) * 1000, 2))

    def score_similarities(
        self,
        raw_sims: list[float],
        yolo_category_id: str | None,
        yolo_conf: float | None = None,
        stage2_ms: float = 0.0,
    ) -> dict[str, Any]:
        """Deterministic scoring policy separated from model forward pass for easy unit testing."""
        import math

        coarse_name = CATEGORY_NAMES_VI.get(yolo_category_id or "", "Chưa xác định")
        conf = float(yolo_conf) if yolo_conf is not None else 0.5

        # Softmax over waste items only for relative confidence among KB objects (CLIP scale=65).
        waste_logits = [raw_sims[i] * 65.0 for i in self._waste_indices]
        max_l = max(waste_logits)
        exps = [math.exp(v - max_l) for v in waste_logits]
        sum_exps = sum(exps)
        waste_probs = {idx: exps[pos] / sum_exps for pos, idx in enumerate(self._waste_indices)}

        # Check non-waste rejectors first (e.g., face, worn clothing, desk/wall background, trash bins, plumbing fixtures).
        best_non_waste_idx = max(self._non_waste_indices, key=lambda i: raw_sims[i])
        best_waste_raw_idx = max(self._waste_indices, key=lambda i: raw_sims[i])
        nw_sim = raw_sims[best_non_waste_idx]
        kb_best_sim = raw_sims[best_waste_raw_idx]
        if (nw_sim >= 0.245 and nw_sim - kb_best_sim >= 0.01) or (nw_sim >= 0.28 and nw_sim >= kb_best_sim):
            nw_item = self.items[best_non_waste_idx]
            return {
                "is_waste": False,
                "non_waste_reason": nw_item["id"],
                "category_id": None,
                "kb_object_id": None,
                "item_name_vi": nw_item["name_vi"],
                "match_status": "non_waste",
                "stage2_override": True,
                "override_note_vi": f"Đã lọc ngoài phạm vi ({nw_item['name_vi']})",
                "clip_confidence": round(float(nw_sim), 3),
                "raw_similarity": round(float(nw_sim), 4),
                "top_candidates": [],
                "stage2_ms": stage2_ms,
            }

        # Soft prior fusion: gently favor YOLO's coarse class, NEVER blocking stronger CLIP cross-class evidence.
        fused_scores: list[tuple[int, float]] = []
        best_in_yolo_raw = max(
            (raw_sims[i] for i in self._waste_indices if self.items[i]["category_id"] == yolo_category_id),
            default=-1.0,
        )
        for i in self._waste_indices:
            item = self.items[i]
            prior = (0.025 * conf) if (yolo_category_id and item["category_id"] == yolo_category_id) else 0.0
            fused_scores.append((i, raw_sims[i] + prior))

        fused_scores.sort(key=lambda pair: pair[1], reverse=True)
        top1_idx, _ = fused_scores[0]
        top2_idx, _ = fused_scores[1]
        top1_item = self.items[top1_idx]
        top1_raw = raw_sims[top1_idx]
        top1_prob = waste_probs[top1_idx]
        top2_prob = waste_probs[top2_idx]

        # Build top-3 alternatives for 1-click user switching.
        top_candidates = [
            {
                "object_id": self.items[idx]["id"],
                "name_vi": self.items[idx]["name_vi"],
                "category_id": self.items[idx]["category_id"],
                "prob": round(float(waste_probs[idx]), 3),
                "raw_similarity": round(float(raw_sims[idx]), 3),
            }
            for idx, _ in fused_scores[:3]
        ]

        # Open-set unknown detection using both low absolute similarity AND competition against generic material anchor.
        win_cat = top1_item["category_id"]
        gen_idx = self._generic_by_cat.get(win_cat)
        generic_sim = raw_sims[gen_idx] if gen_idx is not None else -1.0
        if (
            top1_raw < 0.225
            or (generic_sim >= 0.0 and top1_raw < (generic_sim + 0.008))
            or (generic_sim >= 0.0 and top1_raw < (generic_sim + 0.018) and top1_prob < 0.45)
            or (top1_prob < 0.20 and (top1_prob - top2_prob) < 0.05 and top1_raw < 0.28)
        ):
            return {
                "is_waste": True,
                "non_waste_reason": None,
                "category_id": yolo_category_id,
                "kb_object_id": None,
                "item_name_vi": f"Vật thể nhóm {coarse_name} (chưa có trong KB)",
                "match_status": "unknown_object",
                "stage2_override": False,
                "override_note_vi": "Độ khớp thấp với các món mẫu trong KB; dùng hướng dẫn theo nhóm vật liệu hoặc hỏi Trợ lý AI.",
                "clip_confidence": round(float(top1_prob), 3),
                "raw_similarity": round(float(top1_raw), 4),
                "top_candidates": top_candidates,
                "stage2_ms": stage2_ms,
            }

        # Check whether CLIP overrides YOLO's coarse class (e.g., paper -> battery_aa, or paper -> old_tshirt).
        stage2_override = False
        override_note_vi = None
        final_cat = top1_item["category_id"]
        if yolo_category_id and final_cat != yolo_category_id:
            hazard_margin = 0.005 if top1_item.get("is_hazardous_override") else 0.020
            if top1_raw >= 0.235 and (top1_raw - best_in_yolo_raw) >= hazard_margin:
                stage2_override = True
                target_cat_vi = CATEGORY_NAMES_VI.get(final_cat, final_cat)
                override_note_vi = (
                    f"YOLO gợi ý {coarse_name} ({round(conf * 100)}%) → CLIP hiệu chỉnh: "
                    f"{top1_item['name_vi']} ({target_cat_vi})"
                )
            else:
                # If CLIP isn't decisively stronger cross-class, stick to top candidate inside YOLO's category if decent.
                yolo_candidates = [pair for pair in fused_scores if self.items[pair[0]]["category_id"] == yolo_category_id]
                if yolo_candidates and raw_sims[yolo_candidates[0][0]] >= 0.22:
                    top1_idx = yolo_candidates[0][0]
                    top1_item = self.items[top1_idx]
                    top1_raw = raw_sims[top1_idx]
                    top1_prob = waste_probs[top1_idx]
                    final_cat = top1_item["category_id"]
                else:
                    stage2_override = True
                    target_cat_vi = CATEGORY_NAMES_VI.get(final_cat, final_cat)
                    override_note_vi = f"YOLO gợi ý {coarse_name} → CLIP chọn: {top1_item['name_vi']} ({target_cat_vi})"

        return {
            "is_waste": True,
            "non_waste_reason": None,
            "category_id": final_cat,
            "kb_object_id": top1_item["id"],
            "item_name_vi": top1_item["name_vi"],
            "match_status": "matched",
            "stage2_override": stage2_override,
            "override_note_vi": override_note_vi,
            "clip_confidence": round(float(top1_prob), 3),
            "raw_similarity": round(float(top1_raw), 4),
            "top_candidates": top_candidates,
            "stage2_ms": stage2_ms,
        }
