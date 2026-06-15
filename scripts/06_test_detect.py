from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO11 test detection and save visualized results.")
    parser.add_argument("--source", required=True, help="Image, image directory, video file, or webcam index.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Model weights path.")
    parser.add_argument("--output", default="runs/test_detect", help="Output directory.")
    parser.add_argument("--conf", default=0.35, type=float, help="Confidence threshold.")
    parser.add_argument("--iou", default=0.7, type=float, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", default=800, type=int, help="Input image size.")
    parser.add_argument("--device", default="0", help="Device: 0, cuda:0, or cpu.")
    parser.add_argument("--max-det", default=300, type=int, help="Maximum detections per image/frame.")
    parser.add_argument("--vid-stride", default=1, type=int, help="Video frame stride.")
    parser.add_argument("--save-txt", action="store_true", help="Also save YOLO txt predictions.")
    parser.add_argument("--save-conf", action="store_true", help="Save confidence values with txt predictions.")
    return parser.parse_args()


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def resolve_source(value: str) -> str:
    if value.isdigit():
        return value
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path)


def result_to_record(result: Any, frame_index: int) -> dict[str, Any]:
    names: dict[int, str] = result.names
    boxes = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        boxes.append(
            {
                "class_id": class_id,
                "class_name": names.get(class_id, str(class_id)),
                "confidence": round(float(box.conf.item()), 6),
                "bbox_xyxy": [round(float(value), 2) for value in box.xyxy[0].tolist()],
            }
        )

    return {
        "frame_index": frame_index,
        "source_path": str(result.path),
        "image_shape": list(result.orig_shape),
        "detections": boxes,
    }


def main() -> None:
    args = parse_args()
    weights = resolve_project_path(args.weights)
    output_dir = resolve_project_path(args.output)

    if not weights.exists():
        raise FileNotFoundError(f"weights not found: {weights}")

    model = YOLO(str(weights))
    records: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()

    results = model.predict(
        source=resolve_source(args.source),
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        max_det=args.max_det,
        vid_stride=args.vid_stride,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        stream=True,
        verbose=False,
    )

    for frame_index, result in enumerate(results):
        record = result_to_record(result, frame_index)
        records.append(record)
        for detection in record["detections"]:
            class_counts[detection["class_name"]] += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "detections.json"
    summary_path = output_dir / "summary.json"

    summary = {
        "weights": str(weights),
        "source": args.source,
        "output_dir": str(output_dir),
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "device": args.device,
        "frames_or_images": len(records),
        "total_detections": sum(class_counts.values()),
        "class_counts": dict(class_counts),
    }

    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"visualized results: {output_dir}")
    print(f"detection json: {json_path}")
    print(f"summary json: {summary_path}")


if __name__ == "__main__":
    main()
