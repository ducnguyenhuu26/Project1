"""WasteWise VN HTTP API (2-Stage Coarse-to-Fine: YOLO26s + Local CLIP + Quick Advice)."""
from io import BytesIO
import math
import os
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from .services import (KNOWLEDGE, MATERIALS, TAXONOMY, TAXONOMY_ITEMS, DemoDetector,
                       ModelNotReady, RealYOLODetector, dedupe_cross_class_overlaps,
                       merge_organic_clusters, summarize)
from .recommendation_api import recommendation_router
from .environment_news import environment_news
from .chat import chat_status, grounded_chat
from .admission import RequestGuards, client_key
from .clip_classifier import LocalCLIPRefiner, YOLO_SIX_CLASSES
from .quick_advice import build_quick_card

load_dotenv()


class CandidateResponse(BaseModel):
    object_id: str
    name_vi: str
    category_id: str
    prob: float
    raw_similarity: float


class CrossClassHintResponse(BaseModel):
    object_id: str
    name_vi: str
    category_id: str
    raw_similarity: float
    is_hazardous: bool = False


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
    merged_count: int = 1
    yolo_category_id: str | None = None
    kb_object_id: str | None = None
    item_name_vi: str | None = None
    match_status: str | None = None
    stage2_override: bool = False
    override_note_vi: str | None = None
    clip_confidence: float | None = None
    raw_similarity: float | None = None
    cross_class_hint: CrossClassHintResponse | None = None
    top_candidates: list[CandidateResponse] = Field(default_factory=list)
    quick_card: dict | None = None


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
    inference_ms: float | None = None
    stage1_ms: float | None = None
    stage2_ms: float | None = None
    stage2_enabled: bool = False
    filtered_non_waste: int = 0
    detections: list[DetectionResponse]
    summary: list[SummaryResponse]
    advice: list[dict]
    warnings: list[str]


class QuickAdviceRequest(BaseModel):
    object_id: str | None = Field(default=None, max_length=100)
    category_id: str | None = Field(default=None, max_length=100)
    answers: dict[str, str] = Field(default_factory=dict)
    match_status: str = Field(default="matched", max_length=40)
    source: str = Field(default="detected", pattern="^(manual|detected|corrected)$")
    detected_category_id: str | None = Field(default=None, max_length=100)


def build_app(mode: str | None = None, detector=None, clip_refiner=None) -> FastAPI:
    selected_mode = mode or os.getenv("DETECTOR_MODE", "demo")
    if selected_mode not in {"demo", "real"}:
        raise ValueError("DETECTOR_MODE must be demo or real")
    provider = detector or (DemoDetector() if selected_mode == "demo" else RealYOLODetector(
        Path(os.getenv("MODEL_PATH", "weights/best.pt")), float(os.getenv("CONFIDENCE", "0.25")),
        os.getenv("INFERENCE_DEVICE", "cpu")))
    # In demo/unit tests without injected clip_refiner, avoid heavy HF loading unless DETECTOR_MODE == real or explicitly passed.
    if clip_refiner is not None:
        refiner = clip_refiner
    elif selected_mode == "real" and detector is None:
        refiner = LocalCLIPRefiner()
    else:
        refiner = LocalCLIPRefiner(enabled=False)

    app = FastAPI(title="WasteWise VN", version="0.2.0")
    app.state.detector = provider
    app.state.clip_refiner = refiner
    guards = RequestGuards(int(os.getenv("MAX_CONCURRENT_INFERENCES", "2")))
    app.include_router(recommendation_router)
    origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins,
                       allow_methods=["GET", "POST"], allow_headers=["*"], expose_headers=["Retry-After"])

    def throttle(scope: str, request: Request, limit: int, window_seconds: int) -> None:
        allowed, retry_after = guards.allow(scope, client_key(request), limit, window_seconds)
        if not allowed:
            raise HTTPException(429, detail={"code": "RATE_LIMITED", "message": "Yêu cầu quá nhanh; xin vui lòng thử lại sau."},
                                headers={"Retry-After": str(retry_after)})

    def acquire_inference() -> None:
        if not guards.inference.acquire(blocking=False):
            raise HTTPException(503, detail={"code": "INFERENCE_BUSY", "message": "Máy chủ đang xử lý đủ số ảnh; vui lòng thử lại sau."},
                                headers={"Retry-After": "2"})

    @app.get("/api/v1/health")
    def health():
        model_status = "ready" if provider.mode == "demo" else (
            "invalid_manifest" if getattr(provider, "model_error", None) else
            "ready" if getattr(provider, "model", None) is not None else "missing_checkpoint")
        return {"status": "ok", "mode": provider.mode,
                "model_status": model_status,
                "model_version": provider.model_version,
                "stage2_clip_ready": bool(getattr(refiner, "ready", False)),
                "stage2_mode": "unknown_gated_override_6cls",
                "stage2_features": [
                    "letterbox_dual_scale",
                    "batched_clip",
                    "hierarchical_stream",
                    "unknown_gated_override_6cls",
                    "ood_cross_class_hint",
                    "organic_cluster_merge",
                    "low_conf_recovery",
                ],
                "stage2_model": f"{refiner.model_name}/{refiner.pretrained}" if getattr(refiner, "ready", False) else None,
                "clip_catalog_count": len(getattr(refiner, "waste_items", [])),
                "supported_category_ids": getattr(provider, "supported_category_ids",
                    [item["id"] for item in TAXONOMY["categories"] if item["detection_supported"]])}

    @app.get("/api/v1/ready")
    def ready():
        if provider.mode != "real" or getattr(provider, "model", None) is None:
            raise HTTPException(503, detail={"code": "MODEL_NOT_READY", "message": "Real detector is not ready"})
        return {"status": "ready", "mode": "real", "model_version": provider.model_version,
                "stage2_clip_ready": bool(getattr(refiner, "ready", False))}

    @app.get("/api/v1/news/environment")
    async def environment_articles(request: Request, refresh: bool = False):
        if refresh:
            throttle("news-refresh", request, 1, 60)
        return await run_in_threadpool(environment_news.get_news, refresh)

    @app.get("/api/v1/waste-types")
    def waste_types():
        return {"materials": KNOWLEDGE["materials"], "faq": KNOWLEDGE["faq"],
                "updated_at": KNOWLEDGE["updated_at"], "sources": KNOWLEDGE["sources"],
                "taxonomy_version": TAXONOMY["version"], "categories": TAXONOMY["categories"]}

    @app.get("/api/v1/waste-types/{material_id}")
    def waste_type(material_id: str):
        if material_id not in MATERIALS:
            raise HTTPException(404, detail="Không có mục tra cứu này")
        return MATERIALS[material_id]

    @app.post("/api/v1/quick-advice")
    def quick_advice_endpoint(req: QuickAdviceRequest):
        try:
            return build_quick_card(
                object_id=req.object_id,
                category_id=req.category_id,
                answers=req.answers,
                match_status=req.match_status,
                source=req.source,
                detected_category_id=req.detected_category_id,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(422, detail=str(exc))

    async def read_picture(image: UploadFile) -> Image.Image:
        if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(415, detail="Chỉ hỗ trợ JPEG, PNG hoặc WebP")
        max_bytes = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
        data = await image.read(max_bytes + 1)
        if not data or len(data) > max_bytes:
            raise HTTPException(413, detail="Ảnh rỗng hoặc vượt quá giới hạn dung lượng cho phép")
        try:
            with Image.open(BytesIO(data)) as raw:
                raw.verify()
            with Image.open(BytesIO(data)) as raw:
                if raw.width * raw.height > 24_000_000:
                    raise HTTPException(413, detail="Ảnh vượt quá 24 megapixel")
                picture = ImageOps.exif_transpose(raw).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            raise HTTPException(422, detail="Không đọc được ảnh")
        return picture

    def validate_detections(detections, width: int, height: int) -> None:
        for detection in detections:
            box = detection.bbox_xyxy
            if (len(box) != 4 or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in box)
                    or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
                raise HTTPException(502, detail={"code": "INVALID_DETECTION", "message": "Detector returned an invalid bounding box"})
            if detection.confidence is not None and (not math.isfinite(detection.confidence) or not 0 <= detection.confidence <= 1):
                raise HTTPException(502, detail={"code": "INVALID_DETECTION", "message": "Detector confidence must be between 0 and 1"})

    def run_stage1(picture: Image.Image, filename: str):
        if isinstance(provider, RealYOLODetector):
            conf = float(os.getenv("STATIC_CONFIDENCE", "0.35"))
            return provider.predict(picture, filename, conf_override=conf)
        return provider.predict(picture, filename)

    def run_stage1_with_recovery(picture: Image.Image, filename: str):
        if hasattr(provider, "predict_with_recovery"):
            conf = float(os.getenv("STATIC_CONFIDENCE", "0.35"))
            recovery_conf = float(os.getenv("RECOVERY_CONFIDENCE", "0.15"))
            return provider.predict_with_recovery(picture, filename, conf_primary=conf, conf_recovery=recovery_conf)
        return run_stage1(picture, filename), []

    def _run_clip_for_detections(picture: Image.Image, dets) -> list[dict]:
        if not dets:
            return []
        if hasattr(refiner, "classify_crops_batch"):
            specs = [(det.bbox_xyxy, det.category_id, det.confidence) for det in dets]
            return refiner.classify_crops_batch(picture, specs)
        return [refiner.classify_crop(picture, det.bbox_xyxy, det.category_id, det.confidence) for det in dets]

    def refine_and_build_rows(picture: Image.Image, detections, *, apply_clip: bool):
        detections = merge_organic_clusters(detections)
        clip_ready = apply_clip and getattr(refiner, "ready", False)
        if len(detections) > 1:
            arbiter = (
                (lambda box, cats: refiner.arbitrate_classes(picture, box, cats))
                if (clip_ready and hasattr(refiner, "arbitrate_classes"))
                else None
            )
            detections = dedupe_cross_class_overlaps(detections, iou_threshold=0.70, arbiter=arbiter)

        kept_detections = []
        serialized_rows = []
        filtered_non_waste = 0
        stage2_total_ms = 0.0

        eligible_indices = [
            idx for idx, det in enumerate(detections)
            if clip_ready and det.origin in {"ai", "ai_recovery"}
        ]
        clip_results: dict[int, dict] = {}
        if eligible_indices:
            batch_outs = _run_clip_for_detections(picture, [detections[i] for i in eligible_indices])
            for idx, clip_out in zip(eligible_indices, batch_outs):
                clip_results[idx] = clip_out

        for idx, det in enumerate(detections):
            row = det.as_dict()
            yolo_cat = row["category_id"]
            row["yolo_category_id"] = yolo_cat
            row["merged_count"] = getattr(det, "merged_count", 1)

            if idx in clip_results:
                clip_out = clip_results[idx]
                stage2_total_ms += float(clip_out.get("stage2_ms", 0.0))

                # Support-Only by default; allow Stage 2 override only when verified inside YOLO's 6 classes.
                requested_override = bool(clip_out.get("stage2_override"))
                is_valid_override = (
                    requested_override
                    and clip_out.get("category_id") in YOLO_SIX_CLASSES
                    and clip_out.get("category_id") != yolo_cat
                )
                blocked_override = requested_override and not is_valid_override
                final_cat = (
                    clip_out["category_id"]
                    if is_valid_override
                    else (yolo_cat if yolo_cat is not None else clip_out.get("category_id"))
                )
                cat_info = TAXONOMY_ITEMS.get(final_cat or "")
                det.category_id = final_cat
                row["category_id"] = final_cat
                row["label"] = cat_info["name_vi"] if cat_info else row["label"]
                row["material_id"] = (cat_info.get("material_id") if cat_info else None) or final_cat
                row["advice_id"] = (cat_info.get("advice_id") if cat_info else None) or final_cat
                row["status"] = "supported" if cat_info else row["status"]
                if blocked_override:
                    short_cat = (cat_info["name_vi"] if cat_info else row["label"]).split("/")[0].strip()
                    row["kb_object_id"] = None
                    row["item_name_vi"] = f"Chưa xác định (nghi {short_cat})"
                    row["match_status"] = "unknown_object"
                    row["stage2_override"] = False
                    row["override_note_vi"] = "CLIP chưa khớp rõ món mẫu trong phạm vi hỗ trợ; giữ trạng thái chưa xác định để người dùng kiểm tra."
                else:
                    row["kb_object_id"] = clip_out.get("kb_object_id")
                    row["item_name_vi"] = clip_out.get("item_name_vi")
                    row["match_status"] = clip_out.get("match_status")
                    row["stage2_override"] = is_valid_override
                    row["override_note_vi"] = clip_out.get("override_note_vi")
                row["clip_confidence"] = clip_out.get("clip_confidence")
                row["raw_similarity"] = clip_out.get("raw_similarity")
                row["cross_class_hint"] = clip_out.get("cross_class_hint")
                row["top_candidates"] = [] if blocked_override else clip_out.get("top_candidates", [])
                row["quick_card"] = build_quick_card(
                    object_id=row["kb_object_id"],
                    category_id=final_cat,
                    match_status=row["match_status"] or "matched",
                    source="detected",
                    detected_category_id=yolo_cat,
                )
            else:
                row["kb_object_id"] = None
                row["item_name_vi"] = row["label"]
                row["match_status"] = "coarse_only"
                row["stage2_override"] = False
                row["override_note_vi"] = None
                row["clip_confidence"] = None
                row["raw_similarity"] = None
                row["cross_class_hint"] = None
                row["top_candidates"] = []
                row["quick_card"] = None if det.origin == "illustration" else build_quick_card(
                    object_id=None,
                    category_id=yolo_cat,
                    match_status="coarse_only",
                    source="detected",
                    detected_category_id=yolo_cat,
                )

            kept_detections.append(det)
            serialized_rows.append(row)

        if serialized_rows and any(r.get("quick_card") for r in serialized_rows):
            paired = sorted(
                zip(kept_detections, serialized_rows),
                key=lambda pair: (
                    pair[1]["quick_card"]["priority"] if pair[1].get("quick_card") else 99,
                    -(pair[1]["confidence"] or 0.0),
                ),
            )
            kept_detections = [p[0] for p in paired]
            serialized_rows = [p[1] for p in paired]

        return kept_detections, serialized_rows, filtered_non_waste, round(stage2_total_ms, 2)

    def scan_response(
        picture: Image.Image,
        detections,
        warnings: list[str],
        *,
        inference_ms: float | None = None,
        stage1_ms: float | None = None,
        stage2_ms: float | None = None,
        apply_clip: bool = False,
        serialized_override: list[dict] | None = None,
        filtered_non_waste: int = 0,
    ) -> dict:
        if serialized_override is None:
            detections, serialized_rows, filtered_non_waste, computed_s2 = refine_and_build_rows(
                picture, detections, apply_clip=apply_clip
            )
            stage2_ms = stage2_ms if stage2_ms is not None else computed_s2
        else:
            serialized_rows = serialized_override
        summary = summarize(detections)
        return {"mode": provider.mode, "model_version": provider.model_version,
                "inference_ms": inference_ms,
                "stage1_ms": stage1_ms,
                "stage2_ms": stage2_ms,
                "stage2_enabled": bool(apply_clip and getattr(refiner, "ready", False)),
                "filtered_non_waste": filtered_non_waste,
                "image_width": picture.width, "image_height": picture.height,
                "detections": serialized_rows, "summary": summary,
                "advice": [MATERIALS[row["advice_id"]] for row in summary if row.get("advice_id") in MATERIALS],
                "taxonomy_version": TAXONOMY["version"],
                "supported_category_ids": getattr(provider, "supported_category_ids",
                                                   [item["id"] for item in TAXONOMY["categories"] if item["detection_supported"]]),
                "warnings": warnings}

    @app.post("/api/v1/scans", response_model=ScanResponse)
    async def scan(request: Request, image: UploadFile = File(...)):
        acquire_inference()
        try:
            picture = await read_picture(image)
            try:
                started_at = time.perf_counter()
                detections, recovery_candidates = await run_in_threadpool(run_stage1_with_recovery, picture, image.filename or "")
                stage1_ms = round((time.perf_counter() - started_at) * 1000, 2)
            except ModelNotReady as exc:
                raise HTTPException(503, detail={"code": "MODEL_NOT_READY", "message": str(exc)})
            validate_detections(detections, picture.width, picture.height)
            validate_detections(recovery_candidates, picture.width, picture.height)

            apply_clip = provider.mode == "real" and getattr(refiner, "ready", False)
            recovered = False
            if not detections and recovery_candidates and apply_clip:
                def _recover():
                    outs = _run_clip_for_detections(picture, recovery_candidates)
                    promoted = []
                    for cand, clip_out in zip(recovery_candidates, outs):
                        raw_sim = float(clip_out.get("raw_similarity") or 0.0)
                        max_nw = clip_out.get("max_non_waste_similarity")
                        beats_nw = max_nw is None or raw_sim > float(max_nw)
                        if (
                            clip_out.get("match_status") == "matched"
                            and not clip_out.get("stage2_override")
                            and raw_sim >= 0.28
                            and beats_nw
                        ):
                            cand.origin = "ai_recovery"
                            promoted.append(cand)
                    return promoted

                detections = await run_in_threadpool(_recover)
                recovered = bool(detections)

            kept_detections, serialized_rows, filtered_non_waste, stage2_ms = await run_in_threadpool(
                refine_and_build_rows, picture, detections, apply_clip=apply_clip
            )
            total_ms = round(stage1_ms + (stage2_ms if apply_clip else 0.0), 2)

            if provider.mode == "demo":
                warnings = ["MINH HỌA: đây không phải kết quả do mô hình cung cấp. Ảnh mẫu chỉ có khung ví dụ"]
            elif not kept_detections and filtered_non_waste > 0:
                warnings = ["Bộ lọc Stage 2 đã loại bỏ khung nhiễu (khuôn mặt / quần áo đang mặc / nền / thùng rác). Hãy chọn ảnh chứa rác cần phân loại rồi thử lại."]
            elif not kept_detections:
                warnings = ["Không phát hiện được vật thể không có nghĩa là ảnh không chứa vật liệu đó, xin vui lòng khoanh vùng vật thể chưa được phát hiện. Nếu vẫn không được phát hiện, vui lòng tra cứu thủ công"]
            elif recovered:
                warnings = ["Phát hiện có độ tin cậy thấp đã được CLIP xác minh bổ sung — vui lòng kiểm tra lại nhãn trước khi xử lý."]
            else:
                warnings = []

            return scan_response(
                picture,
                kept_detections,
                warnings,
                inference_ms=total_ms,
                stage1_ms=stage1_ms,
                stage2_ms=stage2_ms if apply_clip else 0.0,
                apply_clip=apply_clip,
                serialized_override=serialized_rows,
                filtered_non_waste=filtered_non_waste,
            )
        finally:
            guards.inference.release()

    @app.post("/api/v1/scans/region", response_model=ScanResponse)
    async def scan_region(request: Request, image: UploadFile = File(...), x1: float = Form(...), y1: float = Form(...),
                          x2: float = Form(...), y2: float = Form(...)):
        """Run Stage 1 detector + Stage 2 CLIP on an explicit region; boxes return in full-image coordinates."""
        acquire_inference()
        try:
            picture = await read_picture(image)
            values = (x1, y1, x2, y2)
            if (not all(math.isfinite(value) for value in values)
                    or not (0 <= x1 < x2 <= picture.width and 0 <= y1 < y2 <= picture.height)):
                raise HTTPException(422, detail="Vùng khoanh nằm ngoài ảnh hoặc có tọa độ không hợp lệ")
            left, top, right, bottom = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
            if right - left < 16 or bottom - top < 16:
                raise HTTPException(422, detail="Vùng khoanh phải rộng và cao ít nhất 16 pixel")
            if provider.mode == "demo":
                return scan_response(picture, [], ["Chế độ demo không chạy YOLO lần hai; vùng khoanh cần được xác nhận thủ công trong KB."])
            crop = picture.crop((left, top, right, bottom))
            try:
                started_at = time.perf_counter()
                detections = await run_in_threadpool(provider.predict, crop, image.filename or "")
                stage1_ms = round((time.perf_counter() - started_at) * 1000, 2)
            except ModelNotReady as exc:
                raise HTTPException(503, detail={"code": "MODEL_NOT_READY", "message": str(exc)})
            validate_detections(detections, crop.width, crop.height)
            for detection in detections:
                detection.bbox_xyxy = [detection.bbox_xyxy[0] + left, detection.bbox_xyxy[1] + top,
                                       detection.bbox_xyxy[2] + left, detection.bbox_xyxy[3] + top]
            apply_clip = getattr(refiner, "ready", False)
            kept_detections, serialized_rows, clip_filtered, stage2_ms = await run_in_threadpool(
                refine_and_build_rows, picture, detections, apply_clip=apply_clip
            )
            return scan_response(
                picture,
                kept_detections,
                [] if kept_detections else ["Mô hình vẫn chưa thể nhận diện được vật thể. Vui lòng tra cứu trong danh sách đề mục để được hỗ trợ"],
                inference_ms=round(stage1_ms + stage2_ms, 2),
                stage1_ms=stage1_ms,
                stage2_ms=stage2_ms,
                apply_clip=apply_clip,
                serialized_override=serialized_rows,
                filtered_non_waste=clip_filtered,
            )
        finally:
            guards.inference.release()

    class ChatRequest(BaseModel):
        message: str = Field(max_length=500)
        lang: Literal["en", "vi"] = "vi"
        material_ids: list[str] = Field(default_factory=list)
        category_ids: list[str] = Field(default_factory=list)
        object_id: str | None = Field(default=None, max_length=100)
        answers: dict[str, str] = Field(default_factory=dict)
        history: list[dict] = Field(default_factory=list, max_length=8)

    @app.get("/api/v1/chat/status")
    def get_chat_status():
        return chat_status()

    @app.post("/api/v1/chat")
    async def chat(request: Request, body: ChatRequest):
        throttle("chat", request, 10, 60)
        context = body.category_ids or body.material_ids
        history = []
        for turn in body.history:
            role = turn.get('role')
            content = turn.get('content')
            if role not in {'user', 'assistant'} or not isinstance(content, str) or len(content) > 1000:
                raise HTTPException(422, detail='Lịch sử hội thoại không hợp lệ, vui lòng thử lại sau')
            history.append({'role': role, 'content': content})
        try:
            return await grounded_chat(body.message, context, history, body.object_id, body.answers, lang=body.lang)
        except (KeyError, ValueError) as exc:
            raise HTTPException(422, detail=str(exc))

    return app


app = build_app()
