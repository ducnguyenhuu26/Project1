from io import BytesIO
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from backend.main import build_app, localized_material
from backend.services import RealYOLODetector


def png(width=80, height=60):
    out = BytesIO()
    Image.new("RGB", (width, height), "#e4ece1").save(out, format="PNG")
    return out.getvalue()


def test_demo_sample_and_arbitrary_image():
    client = TestClient(build_app(mode="demo"))
    sample = client.post("/api/v1/scans", files={"image": ("wastewise-sample.png", png(960, 560), "image/png")})
    assert sample.status_code == 200
    result = sample.json()
    assert result["mode"] == "demo" and len(result["detections"]) == 3
    assert all(row["confidence"] is None and row["origin"] == "illustration" for row in result["detections"])
    arbitrary = client.post("/api/v1/scans", files={"image": ("photo.png", png(), "image/png")})
    assert arbitrary.status_code == 200 and arbitrary.json()["detections"] == []


def test_reject_bad_uploads_and_missing_model(monkeypatch):
    client = TestClient(build_app(mode="demo"))
    assert client.post("/api/v1/scans", files={"image": ("bad.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/api/v1/scans", files={"image": ("bad.png", b"not a png", "image/png")}).status_code == 422
    monkeypatch.setenv("MODEL_PATH", "no-such-checkpoint.pt")
    real = TestClient(build_app(mode="real"))
    assert real.get("/api/v1/health").json()["model_status"] == "missing_checkpoint"
    response = real.post("/api/v1/scans", files={"image": ("ok.png", png(), "image/png")})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "MODEL_NOT_READY"


def test_knowledge_and_grounded_chat():
    client = TestClient(build_app(mode="demo"))
    kb = client.get("/api/v1/waste-types").json()
    assert len([m for m in kb["materials"] if m["ai_class"] is not None]) == 3
    assert client.get("/api/v1/waste-types/battery").json()["ai_class"] is None
    answer = client.post("/api/v1/chat", json={"message": "Có nên đốt rác?"}).json()["answer"]
    assert "Không tự đốt" in answer
    assert "Không tự đốt" in client.post("/api/v1/chat", json={"message": "Có nên đốt nhựa không?"}).json()["answer"]
    unknown = client.post("/api/v1/chat", json={"message": "Cho tôi biết lượng khí thải carbon chính xác?"}).json()["answer"]
    assert "chưa có" in unknown


def test_assistant_replies_in_requested_language():
    client = TestClient(build_app(mode="demo"))
    vi = client.post("/api/v1/chat", json={"message": "Có nên đốt rác không?"}).json()["answer"]
    en = client.post("/api/v1/chat?lang=en", json={"message": "Should I burn waste?"}).json()["answer"]
    assert vi.startswith("Không tự đốt")
    assert en == "No. Do not burn household waste, plastic, or mixed waste. Sort it and use the appropriate local collection service."

    vi_battery = client.post(
        "/api/v1/chat",
        json={"message": "Pin cũ xử lý thế nào?", "category_ids": ["plastic"]},
    ).json()["answer"]
    en_battery = client.post(
        "/api/v1/chat?lang=en",
        json={"message": "How should old batteries be handled?", "category_ids": ["plastic"]},
    ).json()["answer"]
    assert vi_battery.startswith("Giữ pin cũ riêng")
    assert en_battery.startswith("Keep old batteries separate")

    advice = client.post(
        "/api/v1/chat?lang=en",
        json={"message": "How should I handle it?", "category_ids": ["plastic"]},
    ).json()["answer"]
    assert advice.startswith("For plastic in your scan:")
    assert "Empty and rinse" in advice

    faq = client.get("/api/v1/waste-types?lang=en").json()["faq"]
    assert faq[1]["question"] == "Should I burn waste?"
    assert faq[1]["answer"] == en


def test_knowledge_and_scan_localize_to_english():
    client = TestClient(build_app(mode="demo"))
    vi = client.get("/api/v1/waste-types").json()
    en = client.get("/api/v1/waste-types?lang=en").json()
    assert vi["materials"][0]["name"] == "Nhựa"
    assert en["materials"][0]["name"] == "Plastic"
    assert en["materials"][0]["do"][0] == "Empty and rinse if practical, then let dry."
    assert next(item for item in en["categories"] if item["id"] == "plastic")["label"] == "Plastic"

    quick_advice = client.get("/api/v1/quick-advice?category_id=plastic&lang=en")
    assert quick_advice.status_code == 200
    assert quick_advice.json()["do"][0] == "Empty and rinse if practical, then let dry."

    scan = client.post(
        "/api/v1/scans?lang=en",
        files={"image": ("wastewise-sample.png", png(960, 560), "image/png")},
    ).json()
    assert scan["detections"][0]["label"] == "Plastic"
    assert scan["summary"][0]["name"] == "Plastic"
    assert scan["advice"][0]["do"][0] == "Empty and rinse if practical, then let dry."


def test_english_localization_falls_back_to_vietnamese_when_missing():
    material = {
        "name": "Tên tiếng Việt",
        "examples": [],
        "description": "Mô tả tiếng Việt",
        "do": ["Hướng dẫn tiếng Việt"],
        "avoid": [],
        "caution": "Lưu ý tiếng Việt",
        "vn_tip": "Mẹo tiếng Việt",
    }

    localized = localized_material(material, "en")

    assert localized["name"] == "Tên tiếng Việt"
    assert localized["do"] == ["Hướng dẫn tiếng Việt"]
    assert localized["vn_tip"] == "Mẹo tiếng Việt"


def test_real_detector_uses_configured_device(monkeypatch):
    calls = []

    class FakeModel:
        def predict(self, image, **kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(boxes=[])]

    detector = RealYOLODetector(Path("missing.pt"), device="0")
    detector.model = FakeModel()
    assert detector.predict(Image.new("RGB", (16, 16)), "photo.png") == []
    assert calls[0]["device"] == "0"

    configured = []

    def fake_detector(path, confidence, device):
        configured.append((path, confidence, device))
        return detector

    monkeypatch.setattr("backend.main.RealYOLODetector", fake_detector)
    monkeypatch.setenv("INFERENCE_DEVICE", "0")
    build_app(mode="real")
    assert configured == [(Path("weights/best.pt"), 0.25, "0")]


def test_scan_rejects_invalid_detector_boxes():
    class InvalidDetector:
        mode = "real"
        model_version = "bad-fixture"

        def predict(self, image, filename):
            from backend.services import Detection
            return [Detection(0, .5, [-2, 1, image.width, image.height])]

    client = TestClient(build_app(detector=InvalidDetector()))
    response = client.post("/api/v1/scans", files={"image": ("photo.png", png(), "image/png")})
    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "INVALID_DETECTION"


def test_invalid_model_manifest_is_reported_as_not_ready(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"placeholder")
    (tmp_path / "model_manifest.json").write_text('{"taxonomy_version":"wrong","class_map":[]}')
    detector = RealYOLODetector(checkpoint)
    client = TestClient(build_app(detector=detector))
    assert client.get("/api/v1/health").json()["model_status"] == "invalid_manifest"
    response = client.post("/api/v1/scans", files={"image": ("ok.png", png(), "image/png")})
    assert response.status_code == 503
    assert "taxonomy_version" in response.json()["detail"]["message"]
