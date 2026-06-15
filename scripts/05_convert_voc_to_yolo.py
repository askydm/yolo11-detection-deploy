from __future__ import annotations

import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


DEFAULT_CLASSES = ("person", "hat")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Pascal VOC dataset to YOLO format.")
    parser.add_argument("--voc-root", default="VOC2028", help="VOC dataset root, e.g. VOC2028")
    parser.add_argument("--output", default="data", help="YOLO dataset output directory")
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASSES), help="Comma-separated class names")
    parser.add_argument("--skip-difficult", action="store_true", help="Skip VOC objects with difficult=1")
    parser.add_argument("--no-copy", action="store_true", help="Do not copy images, only write labels")
    return parser.parse_args()


def _text(pattern: str, source: str) -> str | None:
    match = re.search(pattern, source, flags=re.S)
    return match.group(1).strip() if match else None


def _int_text(pattern: str, source: str) -> int | None:
    value = _text(pattern, source)
    if value is None:
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def parse_voc_xml(xml_path: Path, skip_difficult: bool = False) -> tuple[int, int, list[dict], bool]:
    """Return width, height, objects, used_fallback_parser."""
    try:
        root = ET.parse(xml_path).getroot()
        width = int(float(root.findtext("size/width", "0")))
        height = int(float(root.findtext("size/height", "0")))
        objects: list[dict] = []
        for obj in root.findall("object"):
            difficult = obj.findtext("difficult", "0") == "1"
            if skip_difficult and difficult:
                continue
            name = (obj.findtext("name") or "").strip()
            box = obj.find("bndbox")
            if not name or box is None:
                continue
            objects.append(
                {
                    "name": name,
                    "xmin": int(float(box.findtext("xmin", "0"))),
                    "ymin": int(float(box.findtext("ymin", "0"))),
                    "xmax": int(float(box.findtext("xmax", "0"))),
                    "ymax": int(float(box.findtext("ymax", "0"))),
                }
            )
        return width, height, objects, False
    except Exception:
        raw = xml_path.read_text(encoding="utf-8", errors="ignore")
        width = _int_text(r"<width>\s*([0-9.]+)\s*</width>", raw) or 0
        height = _int_text(r"<height>\s*([0-9.]+)\s*</height>", raw) or 0
        objects = []
        for block in re.findall(r"<object>(.*?)</object>", raw, flags=re.S):
            difficult = _text(r"<difficult>\s*([^<]+)\s*</difficult>", block) == "1"
            if skip_difficult and difficult:
                continue
            name = _text(r"<name>\s*([^<]+)\s*</name>", block)
            xmin = _int_text(r"<xmin>\s*([0-9.]+)\s*</xmin>", block)
            ymin = _int_text(r"<ymin>\s*([0-9.]+)\s*</ymin>", block)
            xmax = _int_text(r"<xmax>\s*([0-9.]+)\s*</xmax>", block)
            ymax = _int_text(r"<ymax>\s*([0-9.]+)\s*</ymax>", block)
            if name and None not in (xmin, ymin, xmax, ymax):
                objects.append({"name": name, "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax})
        return width, height, objects, True


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def voc_box_to_yolo(box: dict, width: int, height: int) -> tuple[float, float, float, float] | None:
    xmin = max(0.0, min(float(box["xmin"]), float(width)))
    ymin = max(0.0, min(float(box["ymin"]), float(height)))
    xmax = max(0.0, min(float(box["xmax"]), float(width)))
    ymax = max(0.0, min(float(box["ymax"]), float(height)))
    if width <= 0 or height <= 0 or xmax <= xmin or ymax <= ymin:
        return None
    x_center = ((xmin + xmax) / 2.0) / width
    y_center = ((ymin + ymax) / 2.0) / height
    box_w = (xmax - xmin) / width
    box_h = (ymax - ymin) / height
    return x_center, y_center, box_w, box_h


def read_split(split_file: Path) -> list[str]:
    return [line.strip().split()[0] for line in split_file.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]


def convert_split(
    split: str,
    ids: list[str],
    voc_root: Path,
    output_root: Path,
    class_to_id: dict[str, int],
    skip_difficult: bool,
    copy_images: bool,
) -> dict:
    annotations_dir = voc_root / "Annotations"
    images_dir = voc_root / "JPEGImages"
    out_images_dir = output_root / "images" / split
    out_labels_dir = output_root / "labels" / split
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    class_counts: Counter[str] = Counter()
    summary = {
        "items": len(ids),
        "images": 0,
        "labels": 0,
        "objects": 0,
        "fallback_xml": 0,
        "missing_image": 0,
        "missing_xml": 0,
        "invalid_box": 0,
        "unknown_class": Counter(),
        "class_counts": class_counts,
    }

    for stem in ids:
        xml_path = annotations_dir / f"{stem}.xml"
        image_path = find_image(images_dir, stem)
        if image_path is None:
            summary["missing_image"] += 1
            continue
        if not xml_path.exists():
            summary["missing_xml"] += 1
            continue

        width, height, objects, used_fallback = parse_voc_xml(xml_path, skip_difficult=skip_difficult)
        if used_fallback:
            summary["fallback_xml"] += 1

        label_lines: list[str] = []
        for obj in objects:
            class_name = obj["name"]
            if class_name not in class_to_id:
                summary["unknown_class"][class_name] += 1
                continue
            yolo_box = voc_box_to_yolo(obj, width, height)
            if yolo_box is None:
                summary["invalid_box"] += 1
                continue
            class_id = class_to_id[class_name]
            label_lines.append(f"{class_id} " + " ".join(f"{value:.6f}" for value in yolo_box))
            class_counts[class_name] += 1

        if copy_images:
            shutil.copy2(image_path, out_images_dir / image_path.name)
        (out_labels_dir / f"{stem}.txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        summary["images"] += 1
        summary["labels"] += 1
        summary["objects"] += len(label_lines)

    summary["unknown_class"] = dict(summary["unknown_class"])
    summary["class_counts"] = dict(summary["class_counts"])
    return summary


def main() -> None:
    args = parse_args()
    voc_root = Path(args.voc_root).resolve()
    output_root = Path(args.output).resolve()
    classes = [name.strip() for name in args.classes.split(",") if name.strip()]
    class_to_id = {name: idx for idx, name in enumerate(classes)}

    if not voc_root.exists():
        raise FileNotFoundError(f"VOC root not found: {voc_root}")
    split_dir = voc_root / "ImageSets" / "Main"
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    split_files = {split: split_dir / f"{split}.txt" for split in ("train", "val", "test")}
    report = {
        "voc_root": str(voc_root),
        "output_root": str(output_root),
        "classes": class_to_id,
        "splits": {},
    }

    for split, split_file in split_files.items():
        if not split_file.exists():
            continue
        ids = read_split(split_file)
        report["splits"][split] = convert_split(
            split=split,
            ids=ids,
            voc_root=voc_root,
            output_root=output_root,
            class_to_id=class_to_id,
            skip_difficult=args.skip_difficult,
            copy_images=not args.no_copy,
        )

    report_path = Path("runs") / "voc_conversion_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved summary to: {report_path}")


if __name__ == "__main__":
    main()
