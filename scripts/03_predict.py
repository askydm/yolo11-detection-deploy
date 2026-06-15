from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO11 prediction.")
    parser.add_argument("--weights", required=True, help="Model weights path.")
    parser.add_argument("--source", required=True, help="Image, directory, video, or webcam source.")
    parser.add_argument("--output", default="runs/predict", help="Output directory.")
    parser.add_argument("--conf", default=0.25, type=float, help="Confidence threshold.")
    parser.add_argument("--imgsz", default=640, type=int, help="Input image size.")
    parser.add_argument("--device", default="cpu", help="Device: cpu, 0, cuda:0.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
    )
    print(f"saved predictions to: {output_dir}")


if __name__ == "__main__":
    main()
