from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from src.detector import YoloDetector, detections_to_dict
from src.onnxruntime_detector import (
    OnnxRuntimeDetector,
    decode_image,
    detector_info,
    draw_detections,
    encode_jpeg,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ONNX_WEIGHTS = PROJECT_ROOT / "weights" / "best.onnx"


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


BACKEND = os.getenv("DETECTOR_BACKEND", "onnxruntime").lower()
WEIGHTS = resolve_project_path(os.getenv("YOLO_WEIGHTS", str(DEFAULT_ONNX_WEIGHTS)))
CONF = float(os.getenv("YOLO_CONF", "0.35"))
IOU = float(os.getenv("YOLO_IOU", "0.7"))
IMGSZ = int(os.getenv("YOLO_IMGSZ", "800"))
DEVICE = os.getenv("YOLO_DEVICE", "cpu")
ORT_PROVIDER = os.getenv("ORT_PROVIDER", "auto").lower()
NAMES = [name.strip() for name in os.getenv("YOLO_NAMES", "person,hat").split(",") if name.strip()]


def build_detector() -> OnnxRuntimeDetector | YoloDetector:
    if BACKEND in {"onnx", "onnxruntime"}:
        return OnnxRuntimeDetector(
            model_path=WEIGHTS,
            names=NAMES,
            conf=CONF,
            iou=IOU,
            imgsz=IMGSZ,
            provider=ORT_PROVIDER,
        )
    if BACKEND in {"torch", "ultralytics", "pt"}:
        return YoloDetector(weights=WEIGHTS, conf=CONF, imgsz=IMGSZ, device=DEVICE)
    raise ValueError(f"unsupported DETECTOR_BACKEND: {BACKEND}")


app = FastAPI(title="YOLO11 Safety Helmet Detection API")
detector = build_detector()


@app.get("/health")
def health() -> dict[str, object]:
    if isinstance(detector, OnnxRuntimeDetector):
        return {"status": "ok", **detector_info(detector)}
    return {
        "status": "ok",
        "backend": "ultralytics",
        "weights": str(WEIGHTS),
        "device": DEVICE,
        "imgsz": IMGSZ,
        "conf": CONF,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, object]:
    image_bytes = await file.read()
    start = time.perf_counter()

    if isinstance(detector, OnnxRuntimeDetector):
        try:
            image = decode_image(image_bytes)
            detections = detector.predict_image(image)
            image_shape = list(image.shape[:2])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        suffix = Path(file.filename or "image.jpg").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(image_bytes)
        try:
            detections = detector.predict(temp_path)
            image_shape = None
        finally:
            temp_path.unlink(missing_ok=True)

    infer_ms = (time.perf_counter() - start) * 1000
    return {
        "filename": file.filename,
        "backend": "onnxruntime" if isinstance(detector, OnnxRuntimeDetector) else "ultralytics",
        "provider": detector.active_provider if isinstance(detector, OnnxRuntimeDetector) else DEVICE,
        "image_shape": image_shape,
        "inference_ms": round(infer_ms, 3),
        "detections": detections_to_dict(detections),
    }


@app.post("/predict/visualize")
async def predict_visualize(file: UploadFile = File(...)) -> Response:
    if not isinstance(detector, OnnxRuntimeDetector):
        raise HTTPException(status_code=400, detail="visualization endpoint currently requires DETECTOR_BACKEND=onnxruntime")

    image_bytes = await file.read()
    try:
        image = decode_image(image_bytes)
        detections = detector.predict_image(image)
        visualized = draw_detections(image, detections)
        encoded = encode_jpeg(visualized)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=encoded,
        media_type="image/jpeg",
        headers={
            "X-Detection-Count": str(len(detections)),
            "X-Detector-Provider": detector.active_provider,
        },
    )
