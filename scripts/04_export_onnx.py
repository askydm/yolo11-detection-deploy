from __future__ import annotations

import argparse

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO11 weights to ONNX.")
    parser.add_argument("--weights", required=True, help="Model weights path.")
    parser.add_argument("--imgsz", default=640, type=int, help="Input image size.")
    parser.add_argument("--device", default="cpu", help="Device: cpu, 0, cuda:0.")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic input shapes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    output = model.export(
        format="onnx",
        imgsz=args.imgsz,
        device=args.device,
        dynamic=args.dynamic,
        simplify=True,
    )
    print(f"exported: {output}")


if __name__ == "__main__":
    main()
