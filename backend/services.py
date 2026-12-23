"""Versioned taxonomy, model adapters, and grounded waste advice."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
from typing import Protocol

from PIL import Image

ROOT = Path(__file__).parent
KNOWLEDGE = json.loads((ROOT / "knowledge.json").read_text(encoding="utf-8"))
TAXONOMY = json.loads((ROOT / "taxonomy.json").read_text(encoding="utf-8"))
TAXONOMY_ITEMS = {item["id"]: item for item in TAXONOMY["categories"]}
MATERIALS = {item["id"]: item for item in KNOWLEDGE["materials"]}
LEGACY_CLASS_MAP = {0: "plastic", 1: "paper", 2: "metal"}
UNSUPPORTED_CHAT_ANSWER = "Cảm ơn bạn đã chia sẻ câu hỏi. Hiện mình chưa có hướng dẫn đủ chắc chắn cho món đồ này nên không muốn đoán cách xử lý khiến bạn gặp rủi ro. Bạn có thể mô tả thêm chất liệu, tình trạng của nó hoặc hỏi đơn vị thu gom tại địa phương; mình sẽ tiếp tục hỗ trợ bạn dựa trên thông tin đó."


@dataclass
class Detection:
    class_id: int
    confidence: float | None
    bbox_xyxy: list[float]
    origin: str = "ai"
    category_id: str | None = None
    label: str | None = None
    status: str = "supported"
    model_version: str | None = None
    merged_count: int = 1

    def as_dict(self):
        category_id = self.category_id or LEGACY_CLASS_MAP.get(self.class_id)
        item = TAXONOMY_ITEMS.get(category_id or "")
        return {"id": f"det-{id(self):x}", "class_id": self.class_id,
                "category_id": category_id, "label": self.label or (item["name_vi"] if item else "Chưa xác định"),
                "material_id": (item.get("material_id") if item else None) or category_id,
                "advice_id": (item.get("advice_id") if item else None) or category_id,
                "confidence": self.confidence, "bbox_xyxy": self.bbox_xyxy,
                "origin": self.origin, "status": self.status if item else "unsupported",
                "model_version": self.model_version, "merged_count": self.merged_count}


def box_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _boxes_close(a: list[float], b: list[float], iou_threshold: float, proximity_ratio: float) -> bool:
    if box_iou(a, b) >= iou_threshold:
        return True
    scale = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1.0)
    margin = proximity_ratio * scale
    return not (a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1])


def merge_organic_clusters(
    detections: list[Detection],
    iou_threshold: float = 0.15,
    proximity_ratio: float = 0.18,
) -> list[Detection]:
    """Merge fragmented/overlapping AI organic detections into compact union boxes."""
    organic = [d for d in detections if d.origin == "ai" and d.category_id == "organic"]
    if len(organic) <= 1:
        return list(detections)
    others = [d for d in detections if not (d.origin == "ai" and d.category_id == "organic")]
    visited = [False] * len(organic)
    merged: list[Detection] = []
    for i in range(len(organic)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[Detection] = []
        while stack:
            cur = stack.pop()
            comp.append(organic[cur])
            for j in range(len(organic)):
                if not visited[j] and _boxes_close(
                    organic[cur].bbox_xyxy, organic[j].bbox_xyxy, iou_threshold, proximity_ratio
                ):
                    visited[j] = True
                    stack.append(j)
        if len(comp) == 1:
            merged.append(comp[0])
        else:
            best = max(comp, key=lambda d: d.confidence if d.confidence is not None else -1.0)
            union_box = [
                min(d.bbox_xyxy[0] for d in comp),
                min(d.bbox_xyxy[1] for d in comp),
                max(d.bbox_xyxy[2] for d in comp),
                max(d.bbox_xyxy[3] for d in comp),
            ]
            confs = [d.confidence for d in comp if d.confidence is not None]
            merged.append(
                Detection(
                    class_id=best.class_id,
                    confidence=max(confs) if confs else None,
                    bbox_xyxy=union_box,
                    origin=best.origin,
                    category_id=best.category_id,
                    label=best.label,
                    status=best.status,
                    model_version=best.model_version,
                    merged_count=sum(d.merged_count for d in comp),
                )
            )
    return others + merged


def dedupe_cross_class_overlaps(
    detections: list[Detection],
    iou_threshold: float = 0.70,
    arbiter=None,
) -> list[Detection]:
    """Resolve tightly overlapping cross-class boxes, optionally arbitrated by CLIP."""
    if len(detections) <= 1:
        return list(detections)
    ordered = sorted(detections, key=lambda d: d.confidence if d.confidence is not None else -1.0, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        matched_idx = None
        for idx, prev in enumerate(kept):
            if (
                cand.category_id
                and prev.category_id
                and cand.category_id != prev.category_id
                and box_iou(cand.bbox_xyxy, prev.bbox_xyxy) >= iou_threshold
            ):
                matched_idx = idx
                break
        if matched_idx is None:
            kept.append(cand)
            continue
        prev = kept[matched_idx]
        if arbiter is not None and cand.category_id and prev.category_id:
            union_box = [
                min(prev.bbox_xyxy[0], cand.bbox_xyxy[0]),
                min(prev.bbox_xyxy[1], cand.bbox_xyxy[1]),
                max(prev.bbox_xyxy[2], cand.bbox_xyxy[2]),
                max(prev.bbox_xyxy[3], cand.bbox_xyxy[3]),
            ]
            winner = arbiter(union_box, [prev.category_id, cand.category_id])
            if winner == cand.category_id:
                kept[matched_idx] = cand
    return kept


class Detector(Protocol):
    mode: str
    model_version: str | None

    def predict(self, image: Image.Image, filename: str) -> list[Detection]: ...


class DemoDetector:
    mode = "demo"
    model_version = None
    supported_category_ids = list(LEGACY_CLASS_MAP.values())

    def predict(self, image: Image.Image, filename: str) -> list[Detection]:
        if filename != "wastewise-sample.png":
            return []
        sx, sy = image.width / 960, image.height / 560
        return [Detection(0, None, [93*sx, 110*sy, 298*sx, 450*sy], "illustration", "plastic"),
                Detection(1, None, [364*sx, 170*sy, 656*sx, 434*sy], "illustration", "paper"),
                Detection(2, None, [710*sx, 138*sy, 866*sx, 425*sy], "illustration", "metal")]


class ModelNotReady(RuntimeError):
    pass


def load_model_manifest(model_path: Path, manifest_path: Path | None = None, *, require_checkpoint_hash: bool = False) -> dict:
    path = manifest_path or model_path.with_name("model_manifest.json")
    if not path.is_file():
        if os.getenv("ALLOW_LEGACY_MODEL_MANIFEST", "false").strip().lower() not in {"1", "true", "yes"}:
            raise ValueError("Model manifest is required; set ALLOW_LEGACY_MODEL_MANIFEST=true only for an explicitly reviewed legacy checkpoint")
        # Explicit compatibility switch for the established baseline checkpoint.
        return {"schema_version": "1.0", "model_id": "legacy-swim3-3class", "model_version": model_path.name,
                "taxonomy_version": TAXONOMY["version"], "class_map": [
                    {"class_id": i, "name": category.title(), "category_id": category}
                    for i, (name, category) in enumerate(LEGACY_CLASS_MAP.items())]}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("taxonomy_version") != TAXONOMY["version"]:
        raise ValueError("Model manifest taxonomy_version does not match backend taxonomy")
    class_map = manifest.get("class_map")
    if not isinstance(class_map, list) or not class_map:
        raise ValueError("Model manifest class_map must be a non-empty list")
    ids = [row.get("class_id") for row in class_map]
    if sorted(ids) != list(range(len(ids))) or len(set(ids)) != len(ids):
        raise ValueError("Model manifest class IDs must be contiguous and unique from 0")
    for row in class_map:
        if row.get("category_id") not in TAXONOMY_ITEMS or not TAXONOMY_ITEMS[row["category_id"]]["detection_supported"]:
            raise ValueError(f"Model manifest contains unknown or unsupported category: {row.get('category_id')}")
    expected_sha = manifest.get("checkpoint_sha256")
    if require_checkpoint_hash and not expected_sha:
        raise ValueError("Model manifest must include checkpoint_sha256")
    if expected_sha:
        if not isinstance(expected_sha, str) or len(expected_sha) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected_sha):
            raise ValueError("Model manifest checkpoint_sha256 must be a 64-character hexadecimal SHA-256")
        actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual_sha.casefold() != expected_sha.casefold():
            raise ValueError("Checkpoint SHA-256 does not match model manifest")
    return manifest


class RealYOLODetector:
    mode = "real"

    def __init__(self, model_path: Path, confidence: float = 0.25, device: str = "cpu",
                 manifest_path: Path | None = None):
        if device != "cpu" and not device.isdigit():
            raise ValueError("INFERENCE_DEVICE must be cpu or a CUDA device index")
        self.model_path = model_path
        self.confidence = confidence
        self.device = device
        self.model_version = model_path.name if model_path.is_file() else None
        self.model = None
        self.class_map: dict[int, str] = {}
        self.supported_category_ids: list[str] = []
        self.model_error: str | None = None
        self._predict_lock = Lock()
        if model_path.is_file():
            try:
                self.manifest = load_model_manifest(model_path, manifest_path, require_checkpoint_hash=True)
                self.model_version = self.manifest.get("model_id") or model_path.stem
                self.class_map = {int(row["class_id"]): row["category_id"] for row in self.manifest["class_map"]}
                self.supported_category_ids = list(self.class_map.values())
                from ultralytics import YOLO
                model = YOLO(str(model_path))
                names = model.names
                names = {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
                if set(names) != set(self.class_map):
                    raise ValueError("Checkpoint class IDs do not match model manifest")
                for class_id, category_id in self.class_map.items():
                    expected = TAXONOMY_ITEMS[category_id].get("model_names", [])
                    if names[class_id].casefold() not in {value.casefold() for value in expected}:
                        raise ValueError(f"Checkpoint class name mismatch at ID {class_id}: {names[class_id]}")
                self.model = model
            except Exception as exc:
                self.model_error = str(exc)

    def predict(self, image: Image.Image, filename: str, conf_override: float | None = None) -> list[Detection]:
        if self.model is None:
            if self.model_error:
                raise ModelNotReady(f"Checkpoint hoặc model manifest không hợp lệ: {self.model_error}")
            raise ModelNotReady("Chưa có checkpoint rác. Hãy đặt MODEL_PATH sau khi train.")
        conf = self.confidence if conf_override is None else conf_override
        with self._predict_lock:
            result = self.model.predict(image, conf=conf, imgsz=640, device=self.device, verbose=False)[0]
        output = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            category_id = self.class_map.get(class_id)
            output.append(Detection(class_id, float(box.conf.item()), [float(v) for v in box.xyxy[0].tolist()],
                                    "ai", category_id, model_version=self.model_version,
                                    status="supported" if category_id else "unsupported"))
        return output

    def predict_with_recovery(
        self,
        image: Image.Image,
        filename: str,
        *,
        conf_primary: float = 0.35,
        conf_recovery: float = 0.15,
        max_recovery: int = 3,
    ) -> tuple[list[Detection], list[Detection]]:
        """Run YOLO once at min(primary, recovery) confidence and split primary vs recovery candidates."""
        all_dets = self.predict(image, filename, conf_override=min(conf_primary, conf_recovery))
        primary: list[Detection] = []
        recovery: list[Detection] = []
        for det in all_dets:
            if det.confidence is not None and det.confidence >= conf_primary:
                primary.append(det)
            elif det.confidence is not None and det.confidence >= conf_recovery:
                recovery.append(det)
        recovery.sort(key=lambda d: d.confidence if d.confidence is not None else -1.0, reverse=True)
        return primary, recovery[:max_recovery]


def summarize(detections: list[Detection], corrections: dict[str, str] | None = None) -> list[dict]:
    counts: dict[str, int] = {}
    for detection in detections:
        row = detection.as_dict()
        category_id = (corrections or {}).get(row["id"], row["category_id"])
        if category_id in TAXONOMY_ITEMS:
            counts[category_id] = counts.get(category_id, 0) + 1
    return [{"category_id": category_id, "material_id": TAXONOMY_ITEMS[category_id].get("material_id") or category_id,
             "advice_id": TAXONOMY_ITEMS[category_id].get("advice_id") or category_id,
             "name": TAXONOMY_ITEMS[category_id]["name_vi"], "estimated_count": count}
            for category_id, count in counts.items()]


def answer_chat(message: str, category_ids: list[str]) -> dict:
    query = message.strip().lower()
    if not query:
        return {"answer": "Chào bạn, mình rất sẵn lòng hỗ trợ. Bạn hãy cho mình biết món đồ đang cần xử lý và tình trạng của nó; mình sẽ cùng bạn tìm cách phân loại phù hợp, an toàn hơn.", "category_id": None}
    if any(word in query for word in ["đốt", "cháy", "burn"]):
        return {"answer": f"Cảm ơn bạn đã hỏi trước khi xử lý, vì đốt rác có thể ảnh hưởng đến sức khỏe và môi trường. {KNOWLEDGE['faq'][1]['answer']} Nếu bạn cho mình biết đó là loại rác nào, mình sẽ gợi ý cách xử lý cụ thể hơn.", "category_id": None}
    if any(word in query for word in ["tái chế", "recycle"]):
        return {"answer": f"Mình rất vui vì bạn đang cân nhắc tái chế món đồ này. {KNOWLEDGE['faq'][0]['answer']} Nếu bạn mô tả thêm chất liệu và tình trạng sạch hay bẩn, mình có thể giúp bạn xem bước tiếp theo phù hợp hơn.", "category_id": None}
    def sentence(value: str, *, mode: str = 'action') -> str:
        value = value.strip().rstrip(' .;')
        if not value:
            return ''
        if value.startswith('Không '):
            value = 'Bạn không nên ' + value[6].lower() + value[7:]
        elif mode == 'avoid' and value.startswith('Tránh '):
            value = 'Bạn nên tránh ' + value[6].lower() + value[7:]
        elif mode == 'action' and not value.startswith(('Bạn ', 'Nếu ', 'Khi ', 'Với ')):
            value = 'Bạn nên ' + value[0].lower() + value[1:]
        return value + '.'
    def material_reply(item: dict) -> dict:
        name = item['name'].lower()
        steps = sentence(next(iter(item.get('do', [])), ''))
        avoid = sentence(next(iter(item.get('avoid', [])), ''), mode='avoid')
        caution = sentence(item.get('caution', ''), mode='note')
        local = sentence(item.get('vn_tip', ''))
        answer = (
            f"Cảm ơn bạn đã hỏi về {name}. Với loại rác này, mình khuyên bạn xem tình trạng thực tế trước khi quyết định bỏ đi hay tái chế. "
            f"{steps} {avoid} {caution} {local} "
            "Nếu bạn cho mình biết món đồ cụ thể và nó có bị bẩn, vỡ hoặc dính chất lạ hay không, mình sẽ giúp bạn chọn cách xử lý sát hơn."
        )
        return {"answer": ' '.join(answer.split()), "category_id": item['id'], "material_id": item['id']}
    for item in KNOWLEDGE["materials"]:
        terms = [item["name"].lower(), item["id"], *item.get("examples", []), *item.get("synonyms", [])]
        if any(term in query for term in terms):
            return material_reply(item)
    if category_ids:
        item = MATERIALS.get(category_ids[0])
        if item:
            return material_reply(item)
    return {"answer": UNSUPPORTED_CHAT_ANSWER, "category_id": None, "material_id": None}
