from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultralytics import YOLO


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]


class YoloDetector:
    def __init__(self, weights: str | Path, conf: float = 0.25, imgsz: int = 640, device: str = "cpu") -> None:
        self.model = YOLO(str(weights))
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def predict(self, image_path: str | Path) -> list[Detection]:
        results = self.model.predict(
            source=str(image_path),
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        names: dict[int, str] = result.names
        detections: list[Detection] = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            bbox = [float(value) for value in box.xyxy[0].tolist()]
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=names.get(class_id, str(class_id)),
                    confidence=confidence,
                    bbox_xyxy=bbox,
                )
            )
        return detections


def detections_to_dict(detections: list[Detection]) -> list[dict[str, Any]]:
    return [
        {
            "class_id": item.class_id,
            "class_name": item.class_name,
            "confidence": item.confidence,
            "bbox_xyxy": item.bbox_xyxy,
        }
        for item in detections
    ]
