from __future__ import annotations

import importlib.util
import platform
import sys


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def main() -> None:
    print(f"python: {sys.version.split()[0]}")
    print(f"platform: {platform.platform()}")

    for name in ["ultralytics", "cv2", "PIL", "fastapi", "onnxruntime"]:
        print(f"{name}: {'OK' if has_module(name) else 'MISSING'}")

    if has_module("torch"):
        import torch

        print(f"torch: {torch.__version__}")
        print(f"cuda_available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda_device: {torch.cuda.get_device_name(0)}")
    else:
        print("torch: MISSING")

    if has_module("ultralytics"):
        from ultralytics import YOLO

        print("ultralytics.YOLO: OK")
        _ = YOLO("yolo11n.pt")
        print("model_load: yolo11n.pt OK")


if __name__ == "__main__":
    main()
