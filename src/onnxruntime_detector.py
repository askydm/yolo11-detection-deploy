from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from src.detector import Detection


DEFAULT_NAMES = ("person", "hat")
COLORS = {
    "person": (255, 80, 40),
    "hat": (0, 220, 255),
}


class OnnxRuntimeDetector:
    def __init__(
        self,
        model_path: str | Path,
        names: list[str] | tuple[str, ...] = DEFAULT_NAMES,
        conf: float = 0.35,
        iou: float = 0.7,
        imgsz: int = 800,
        max_det: int = 300,
        provider: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.names = list(names)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_det = max_det
        self.provider = provider
        self.session = self._build_session()
        self.input_name = self.session.get_inputs()[0].name

    @property
    def active_provider(self) -> str:
        providers = self.session.get_providers()
        return providers[0] if providers else "unknown"

    def _build_session(self) -> ort.InferenceSession:
        if self.provider == "cpu":
            providers = ["CPUExecutionProvider"]
        elif self.provider == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            available = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]

        if self.provider in {"auto", "cuda"} and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        try:
            return ort.InferenceSession(str(self.model_path), providers=providers)
        except Exception:
            if self.provider == "cuda":
                raise
            return ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])

    def predict_path(self, image_path: str | Path) -> list[Detection]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"failed to read image: {image_path}")
        return self.predict_image(image)

    def predict_image(self, image: np.ndarray) -> list[Detection]:
        tensor, ratio, pad = preprocess(image, self.imgsz)
        output = self.session.run(None, {self.input_name: tensor})[0]
        return postprocess(
            output=output,
            ratio=ratio,
            pad=pad,
            original_shape=image.shape[:2],
            names=self.names,
            conf_thres=self.conf,
            iou_thres=self.iou,
            max_det=self.max_det,
        )


def decode_image(image_bytes: bytes) -> np.ndarray:
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("failed to decode uploaded image")
    return image


def encode_jpeg(image: np.ndarray, quality: int = 95) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("failed to encode image")
    return encoded.tobytes()


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_width = int(round(width * ratio))
    new_height = int(round(height * ratio))
    pad_w = (size - new_width) / 2
    pad_h = (size - new_height) / 2

    if (width, height) != (new_width, new_height):
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return image, ratio, (pad_w, pad_h)


def preprocess(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    padded, ratio, pad = letterbox(image, size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(tensor, axis=0), ratio, pad


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-7)


def nms_classwise(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_thres: float, max_det: int) -> list[int]:
    keep: list[int] = []
    for class_id in np.unique(class_ids):
        indexes = np.where(class_ids == class_id)[0]
        order = indexes[np.argsort(scores[indexes])[::-1]]
        while order.size > 0:
            current = int(order[0])
            keep.append(current)
            if len(keep) >= max_det or order.size == 1:
                break
            ious = box_iou(boxes[current], boxes[order[1:]])
            order = order[1:][ious <= iou_thres]

    keep.sort(key=lambda idx: float(scores[idx]), reverse=True)
    return keep[:max_det]


def postprocess(
    output: np.ndarray,
    ratio: float,
    pad: tuple[float, float],
    original_shape: tuple[int, int],
    names: list[str],
    conf_thres: float,
    iou_thres: float,
    max_det: int,
) -> list[Detection]:
    prediction = np.squeeze(output)
    if prediction.ndim != 2:
        raise ValueError(f"unexpected output shape: {output.shape}")
    if prediction.shape[0] < prediction.shape[1]:
        prediction = prediction.T

    boxes_xywh = prediction[:, :4]
    class_scores = prediction[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    mask = scores >= conf_thres

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]
    if boxes_xywh.size == 0:
        return []

    boxes = np.empty_like(boxes_xywh)
    boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

    pad_w, pad_h = pad
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / ratio

    original_h, original_w = original_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, original_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, original_h)

    keep = nms_classwise(boxes, scores, class_ids, iou_thres, max_det)
    detections: list[Detection] = []
    for idx in keep:
        class_id = int(class_ids[idx])
        class_name = names[class_id] if class_id < len(names) else str(class_id)
        detections.append(
            Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=round(float(scores[idx]), 6),
                bbox_xyxy=[round(float(value), 2) for value in boxes[idx].tolist()],
            )
        )
    return detections


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    output = image.copy()
    for item in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in item.bbox_xyxy]
        label = f"{item.class_name} {item.confidence:.2f}"
        color = COLORS.get(item.class_name, (80, 220, 80))
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_w, text_h = text_size
        y_text = max(0, y1 - text_h - baseline - 4)
        cv2.rectangle(output, (x1, y_text), (x1 + text_w + 4, y_text + text_h + baseline + 4), color, -1)
        cv2.putText(output, label, (x1 + 2, y_text + text_h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return output


def detector_info(detector: Any) -> dict[str, Any]:
    return {
        "backend": "onnxruntime",
        "model": str(detector.model_path),
        "provider": detector.active_provider,
        "imgsz": detector.imgsz,
        "conf": detector.conf,
        "iou": detector.iou,
        "names": detector.names,
    }
