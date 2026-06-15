from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO11 detector.")
    parser.add_argument("--data", default="configs/dataset.yaml", help="YOLO dataset yaml path.")
    parser.add_argument("--model", default="yolo11n.pt", help="Base model, e.g. yolo11n.pt.")
    parser.add_argument("--epochs", default=50, type=int, help="Training epochs.")
    parser.add_argument("--imgsz", default=640, type=int, help="Input image size.")
    parser.add_argument("--batch", default=8, type=int, help="Batch size.")
    parser.add_argument("--device", default="cpu", help="Device: cpu, 0, cuda:0.")
    parser.add_argument("--workers", default=0, type=int, help="DataLoader workers. Use 0 on Windows if needed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path

    model = YOLO(args.model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="train",
    )
    print(results)


if __name__ == "__main__":
    main()
