from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "weights" / "best.onnx"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_NAMES = ("person", "hat")
COLORS = {
    "person": (255, 80, 40),
    "hat": (0, 220, 255),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO11 ONNX inference with pure ONNXRuntime.")
    parser.add_argument("--source", required=True, help="Image, directory, video file, or webcam index.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="ONNX model path.")
    parser.add_argument("--output", default="runs/onnxruntime_infer", help="Output directory.")
    parser.add_argument("--names", default=",".join(DEFAULT_NAMES), help="Comma-separated class names.")
    parser.add_argument("--imgsz", default=800, type=int, help="Input image size.")
    parser.add_argument("--conf", default=0.35, type=float, help="Confidence threshold.")
    parser.add_argument("--iou", default=0.7, type=float, help="NMS IoU threshold.")
    parser.add_argument("--max-det", default=300, type=int, help="Maximum detections per image/frame.")
    parser.add_argument("--provider", default="auto", choices=("auto", "cuda", "cpu"), help="ONNXRuntime provider.")
    parser.add_argument("--frame-stride", default=1, type=int, help="Process every Nth video frame.")
    parser.add_argument("--progress-interval", default=50, type=int, help="Print progress every N images/frames.")
    return parser.parse_args()


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def build_session(model_path: Path, provider: str) -> ort.InferenceSession:
    available = ort.get_available_providers()
    if provider == "cpu":
        providers = ["CPUExecutionProvider"]
    elif provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]

    if provider in {"auto", "cuda"} and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            print(f"WARNING: onnxruntime.preload_dlls() failed: {exc}", flush=True)

    try:
        return ort.InferenceSession(str(model_path), providers=providers)
    except Exception:
        if provider == "cuda":
            raise
        return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])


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
) -> list[dict[str, Any]]:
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
    detections = []
    for idx in keep:
        class_id = int(class_ids[idx])
        class_name = names[class_id] if class_id < len(names) else str(class_id)
        detections.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(float(scores[idx]), 6),
                "bbox_xyxy": [round(float(value), 2) for value in boxes[idx].tolist()],
            }
        )
    return detections


def draw_detections(image: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    output = image.copy()
    for item in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in item["bbox_xyxy"]]
        label = f"{item['class_name']} {item['confidence']:.2f}"
        color = COLORS.get(item["class_name"], (80, 220, 80))
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_w, text_h = text_size
        y_text = max(0, y1 - text_h - baseline - 4)
        cv2.rectangle(output, (x1, y_text), (x1 + text_w + 4, y_text + text_h + baseline + 4), color, -1)
        cv2.putText(output, label, (x1 + 2, y_text + text_h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return output


def infer_image(session: ort.InferenceSession, image: np.ndarray, names: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    input_name = session.get_inputs()[0].name
    tensor, ratio, pad = preprocess(image, args.imgsz)
    output = session.run(None, {input_name: tensor})[0]
    return postprocess(output, ratio, pad, image.shape[:2], names, args.conf, args.iou, args.max_det)


def image_sources(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTS:
        return [source]
    if source.is_dir():
        return sorted(path for path in source.iterdir() if path.suffix.lower() in IMAGE_EXTS)
    return []


def process_images(session: ort.InferenceSession, source: Path, output_dir: Path, names: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    records = []
    sources = image_sources(source)
    total = len(sources)
    print(f"image sources: {total}", flush=True)
    for index, image_path in enumerate(sources):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        start = time.perf_counter()
        detections = infer_image(session, image, names, args)
        infer_ms = (time.perf_counter() - start) * 1000
        visualized = draw_detections(image, detections)
        cv2.imwrite(str(output_dir / image_path.name), visualized)
        records.append(
            {
                "frame_index": index,
                "source_path": str(image_path),
                "image_shape": list(image.shape[:2]),
                "inference_ms": round(infer_ms, 3),
                "detections": detections,
            }
        )
        if (index + 1) % max(1, args.progress_interval) == 0 or index + 1 == total:
            print(f"processed images: {index + 1}/{total}", flush=True)
    return records


def process_video(session: ort.InferenceSession, source: str, output_dir: Path, names: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    capture_source: str | int = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_name = "webcam_output.mp4" if source.isdigit() else f"{Path(source).stem}_onnxruntime.mp4"
    writer = cv2.VideoWriter(str(output_dir / output_name), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    records = []
    frame_id = 0
    processed_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_id % max(1, args.frame_stride) != 0:
            frame_id += 1
            continue
        start = time.perf_counter()
        detections = infer_image(session, frame, names, args)
        infer_ms = (time.perf_counter() - start) * 1000
        writer.write(draw_detections(frame, detections))
        records.append(
            {
                "frame_index": frame_id,
                "processed_index": processed_id,
                "source_path": source,
                "image_shape": [height, width],
                "inference_ms": round(infer_ms, 3),
                "detections": detections,
            }
        )
        if processed_id % max(1, args.progress_interval) == 0:
            print(f"processed frames: {processed_id}", flush=True)
        frame_id += 1
        processed_id += 1

    cap.release()
    writer.release()
    return records


def main() -> None:
    args = parse_args()
    model_path = resolve_project_path(args.model)
    output_dir = resolve_project_path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    names = [name.strip() for name in args.names.split(",") if name.strip()]
    session = build_session(model_path, args.provider)
    providers = session.get_providers()
    active_provider = providers[0] if providers else "unknown"
    print(f"ONNXRuntime active provider: {active_provider}", flush=True)
    if args.provider == "cuda" and active_provider != "CUDAExecutionProvider":
        print(
            "WARNING: CUDAExecutionProvider was requested but is not active. "
            "The script is using CPU. Install CUDA/cuDNN dependencies or run with --provider cpu.",
            flush=True,
        )
    source_path = resolve_project_path(args.source) if not args.source.isdigit() else Path(args.source)

    if not args.source.isdigit() and source_path.exists() and (source_path.is_dir() or source_path.suffix.lower() in IMAGE_EXTS):
        records = process_images(session, source_path, output_dir, names, args)
    else:
        video_source = args.source if args.source.isdigit() else str(source_path)
        records = process_video(session, video_source, output_dir, names, args)

    class_counts: Counter[str] = Counter()
    total_ms = 0.0
    for record in records:
        total_ms += float(record["inference_ms"])
        for detection in record["detections"]:
            class_counts[detection["class_name"]] += 1

    summary = {
        "model": str(model_path),
        "source": args.source,
        "output_dir": str(output_dir),
        "provider": session.get_providers()[0],
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "frames_or_images": len(records),
        "avg_inference_ms": round(total_ms / len(records), 3) if records else 0.0,
        "total_detections": sum(class_counts.values()),
        "class_counts": dict(class_counts),
    }

    (output_dir / "detections.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"visualized results: {output_dir}")
    print(f"detection json: {output_dir / 'detections.json'}")
    print(f"summary json: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
