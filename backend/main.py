"""WasteWise VN HTTP API."""
from io import BytesIO
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from .services import (KNOWLEDGE, MATERIALS, TAXONOMY, TAXONOMY_ITEMS, DemoDetector,
                       ModelNotReady, RealYOLODetector, answer_chat, summarize)

load_dotenv()

def localized_material(material: dict, lang: Literal["vi", "en"]) -> dict:
    localized = dict(material)
    if lang == "en":
        translation = material.get("translation", {})
        for field in ("name", "examples", "synonyms", "description", "do", "avoid", "caution"):
            if field in translation:
                localized[field] = translation[field]
        if "tip" in translation:
            localized["vn_tip"] = translation["tip"]
    return localized


def localized_category(category: dict, lang: Literal["vi", "en"]) -> dict:
    localized = dict(category)
    material = MATERIALS.get(category.get("advice_id") or category.get("material_id", ""))
    if material:
        name = localized_material(material, lang)["name"]
        localized["name"] = name
        localized["label"] = name
    return localized


def localized_faq(faq: list[dict], lang: Literal["vi", "en"]) -> list[dict]:
    if lang == "vi":
        return faq
    localized_items = []
    for item in faq:
        localized = dict(item)
        translation = item.get("translation", {})
        for field in ("question", "answer", "keywords"):
            if field in translation:
                localized[field] = translation[field]
        localized_items.append(localized)
    return localized_items


class DetectionResponse(BaseModel):
    id: str
    class_id: int
    category_id: str | None
    label: str
    material_id: str | None
    advice_id: str | None = None
    confidence: float | None
    bbox_xyxy: list[float]
    origin: str
    status: str
    model_version: str | None


class SummaryResponse(BaseModel):
    category_id: str
    material_id: str
    advice_id: str | None = None
    name: str
    estimated_count: int


class ScanResponse(BaseModel):
    mode: str
    model_version: str | None
    taxonomy_version: str
    supported_category_ids: list[str]
    image_width: int
    image_height: int
    detections: list[DetectionResponse]
    summary: list[SummaryResponse]
    advice: list[dict]
    warnings: list[str]


def build_app(mode: str | None = None, detector=None) -> FastAPI:
    selected_mode = mode or os.getenv("DETECTOR_MODE", "demo")
    if selected_mode not in {"demo", "real"}:
        raise ValueError("DETECTOR_MODE must be demo or real")
    provider = detector or (DemoDetector() if selected_mode == "demo" else RealYOLODetector(
        Path(os.getenv("MODEL_PATH", "weights/best.pt")), float(os.getenv("CONFIDENCE", "0.25")),
        os.getenv("INFERENCE_DEVICE", "cpu")))
    app = FastAPI(title="WasteWise VN", version="0.1.0")
    app.state.detector = provider
    app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/api/v1/health")
    def health():
        model_status = "ready" if provider.mode == "demo" else (
            "invalid_manifest" if getattr(provider, "model_error", None) else
            "ready" if getattr(provider, "model", None) is not None else "missing_checkpoint")
        return {"status": "ok", "mode": provider.mode,
                "model_status": model_status,
                "model_version": provider.model_version,
                "supported_category_ids": getattr(provider, "supported_category_ids",
                    [item["id"] for item in TAXONOMY["categories"] if item["detection_supported"]])}

    @app.get("/api/v1/waste-types")
    def waste_types(lang: Literal["vi", "en"] = "vi"):
        return {"materials": [localized_material(item, lang) for item in KNOWLEDGE["materials"]],
                "faq": localized_faq(KNOWLEDGE["faq"], lang),
                "updated_at": KNOWLEDGE["updated_at"], "sources": KNOWLEDGE["sources"],
                "taxonomy_version": TAXONOMY["version"],
                "categories": [localized_category(item, lang) for item in TAXONOMY["categories"]]}

    @app.get("/api/v1/waste-types/{material_id}")
    def waste_type(material_id: str, lang: Literal["vi", "en"] = "vi"):
        if material_id not in MATERIALS:
            raise HTTPException(404, detail="Không có mục tra cứu này")
        return localized_material(MATERIALS[material_id], lang)

    @app.get("/api/v1/quick-advice")
    def quick_advice(category_id: str, lang: Literal["vi", "en"] = "vi"):
        material = MATERIALS.get(category_id)
        if not material:
            category = TAXONOMY_ITEMS.get(category_id)
            material = MATERIALS.get(category.get("advice_id", "")) if category else None
        if not material:
            raise HTTPException(404, detail="Không có hướng dẫn cho nhóm này")
        return localized_material(material, lang)

    @app.post("/api/v1/scans", response_model=ScanResponse)
    async def scan(image: UploadFile = File(...), lang: Literal["vi", "en"] = "vi"):
        if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(415, detail="Chỉ hỗ trợ JPEG, PNG hoặc WebP")
        max_bytes = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
        data = await image.read(max_bytes + 1)
        if not data or len(data) > max_bytes:
            raise HTTPException(413, detail="Ảnh rỗng hoặc vượt quá giới hạn dung lượng")
        try:
            with Image.open(BytesIO(data)) as raw:
                raw.verify()
            with Image.open(BytesIO(data)) as raw:
                if raw.width * raw.height > 24_000_000:
                    raise HTTPException(413, detail="Ảnh vượt quá 24 megapixel")
                picture = ImageOps.exif_transpose(raw).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            raise HTTPException(422, detail="Không đọc được ảnh")
        try:
            detections = await run_in_threadpool(provider.predict, picture, image.filename or "")
        except ModelNotReady as exc:
            raise HTTPException(503, detail={"code": "MODEL_NOT_READY", "message": str(exc)})
        for detection in detections:
            box = detection.bbox_xyxy
            if (len(box) != 4 or any(not isinstance(value, (int, float)) for value in box)
                    or not (0 <= box[0] < box[2] <= picture.width and 0 <= box[1] < box[3] <= picture.height)):
                raise HTTPException(502, detail={"code": "INVALID_DETECTION", "message": "Detector returned an invalid bounding box"})
            if detection.confidence is not None and not 0 <= detection.confidence <= 1:
                raise HTTPException(502, detail={"code": "INVALID_DETECTION", "message": "Detector confidence must be between 0 and 1"})
        summary = summarize(detections)
        warnings_vi = (["MINH HỌA: đây không phải kết quả AI; chỉ ảnh mẫu có khung ví dụ."] if provider.mode == "demo"
                       else ["Không phát hiện được vật thể không có nghĩa là ảnh không chứa vật liệu đó."] if not detections else [])
        warnings = (["DEMO: this is not an AI result; the sample image only shows example boxes."]
                    if lang == "en" and provider.mode == "demo" else
                    ["No detections does not mean the image contains no waste."]
                    if lang == "en" and not detections else warnings_vi)
        localized_detections = []
        for detection in detections:
            row = detection.as_dict()
            material = MATERIALS.get(row.get("advice_id") or "")
            if material:
                row["label"] = localized_material(material, lang)["name"]
            localized_detections.append(row)
        localized_summary = []
        for row in summary:
            localized = dict(row)
            material = MATERIALS.get(row["advice_id"] or "")
            if material:
                localized["name"] = localized_material(material, lang)["name"]
            localized_summary.append(localized)
        return {"mode": provider.mode, "model_version": provider.model_version,
                "image_width": picture.width, "image_height": picture.height,
                "detections": localized_detections, "summary": localized_summary,
                "advice": [localized_material(MATERIALS[row["advice_id"]], lang)
                           for row in summary if row.get("advice_id") in MATERIALS],
                "taxonomy_version": TAXONOMY["version"],
                "supported_category_ids": getattr(provider, "supported_category_ids",
                                                   [item["id"] for item in TAXONOMY["categories"] if item["detection_supported"]]),
                "warnings": warnings}

    class ChatRequest(BaseModel):
        message: str = Field(max_length=500)
        material_ids: list[str] = Field(default_factory=list)
        category_ids: list[str] = Field(default_factory=list)

    @app.post("/api/v1/chat")
    def chat(request: ChatRequest, lang: Literal["vi", "en"] = "vi"):
        context = request.category_ids or request.material_ids
        return {**answer_chat(request.message, context, lang), "grounded_in": "WasteWise curated knowledge base"}

    return app


app = build_app()
