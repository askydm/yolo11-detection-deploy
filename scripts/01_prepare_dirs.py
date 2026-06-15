from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    folders = [
        "data/images/train",
        "data/images/val",
        "data/images/test",
        "data/labels/train",
        "data/labels/val",
        "data/labels/test",
        "runs",
        "weights",
    ]
    for folder in folders:
        path = PROJECT_ROOT / folder
        path.mkdir(parents=True, exist_ok=True)
        print(f"created: {path}")


if __name__ == "__main__":
    main()
