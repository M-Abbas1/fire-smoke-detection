"""Compare Ultralytics YOLO and RT-DETR validation labels on one dataset YAML."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.rtdetr.train import RTDETRDataset


def verify_loader_parity(
    data_yaml: Path,
    split: str = "val",
    imgsz: int = 640,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build both validation datasets and compare every image's class/box labels.

    This only loads dataset metadata and label arrays. It does not load model
    weights, run inference, or train.
    """
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be one of: train, val, test")

    data = check_det_dataset(data_yaml, autodownload=False)
    if split not in data or not data[split]:
        raise ValueError(f"Dataset YAML does not define a '{split}' split")

    dataset_options = {
        "img_path": data[split],
        "imgsz": imgsz,
        "batch_size": 1,
        "augment": False,
        "hyp": DEFAULT_CFG,
        "rect": False,
        "cache": False,
        "single_cls": False,
        "classes": None,
        "data": data,
        "fraction": 1.0,
    }
    yolo_dataset = YOLODataset(prefix="YOLO: ", **dataset_options)
    rtdetr_dataset = RTDETRDataset(prefix="RT-DETR: ", **dataset_options)

    issues: list[str] = []
    box_rows = 0
    empty_labels = 0
    class_counts = {int(class_id): 0 for class_id in data["names"]}
    prepared_root = Path(data["path"]).resolve()
    expected_image_dir = Path(data[split])
    split_under_prepared_root = expected_image_dir.is_relative_to(prepared_root)
    if not split_under_prepared_root:
        issues.append(
            f"Configured {split} path is outside the prepared root: {expected_image_dir}"
        )
    expected_image_count = sum(
        path.is_file() and path.suffix.lower() in {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
        for path in expected_image_dir.rglob("*")
    )
    if len(yolo_dataset.labels) != expected_image_count:
        issues.append(
            f"YOLO loaded {len(yolo_dataset.labels)} of {expected_image_count} image-label pairs"
        )
    if len(rtdetr_dataset.labels) != expected_image_count:
        issues.append(
            f"RT-DETR loaded {len(rtdetr_dataset.labels)} of {expected_image_count} image-label pairs"
        )
    for label in yolo_dataset.labels + rtdetr_dataset.labels:
        if not Path(label["im_file"]).is_relative_to(prepared_root):
            issues.append(
                f"Loader resolved an image outside the prepared root: {label['im_file']}"
            )
            break
    if len(yolo_dataset.labels) != len(rtdetr_dataset.labels):
        issues.append(
            f"Dataset lengths differ: YOLO={len(yolo_dataset.labels)}, "
            f"RT-DETR={len(rtdetr_dataset.labels)}"
        )

    for index, (yolo_label, rtdetr_label) in enumerate(
        zip(yolo_dataset.labels, rtdetr_dataset.labels)
    ):
        if yolo_label["im_file"] != rtdetr_label["im_file"]:
            issues.append(
                f"Image order differs at index {index}: "
                f"YOLO={yolo_label['im_file']}, RT-DETR={rtdetr_label['im_file']}"
            )
            continue
        yolo_classes = np.asarray(yolo_label["cls"])
        rtdetr_classes = np.asarray(rtdetr_label["cls"])
        yolo_boxes = np.asarray(yolo_label["bboxes"])
        rtdetr_boxes = np.asarray(rtdetr_label["bboxes"])
        if not np.array_equal(yolo_classes, rtdetr_classes):
            issues.append(f"Class labels differ for {yolo_label['im_file']}")
        if yolo_boxes.shape != rtdetr_boxes.shape or not np.allclose(
            yolo_boxes, rtdetr_boxes, rtol=0.0, atol=1e-7
        ):
            issues.append(f"Bounding boxes differ for {yolo_label['im_file']}")
        box_rows += int(len(yolo_classes))
        if len(yolo_classes) == 0:
            empty_labels += 1
        for class_id in yolo_classes.reshape(-1):
            class_counts[int(class_id)] += 1

    report: dict[str, Any] = {
        "data_yaml": str(data_yaml.resolve()),
        "prepared_root": str(prepared_root),
        "split": split,
        "imgsz": imgsz,
        "yolo_images": len(yolo_dataset.labels),
        "rtdetr_images": len(rtdetr_dataset.labels),
        "expected_images": expected_image_count,
        "split_under_prepared_root": split_under_prepared_root,
        "images_under_prepared_root": all(
            Path(label["im_file"]).is_relative_to(prepared_root)
            for label in yolo_dataset.labels + rtdetr_dataset.labels
        ),
        "box_rows": box_rows,
        "empty_labels": empty_labels,
        "box_rows_by_class": {
            str(data["names"][class_id]): count for class_id, count in class_counts.items()
        },
        "matching": not issues,
        "issue_count": len(issues),
        "issues": issues[:50],
        "issues_truncated": len(issues) > 50,
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report["report_path"] = str(output_path)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    """Run the YOLO/RT-DETR label-parity check from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("/kaggle/working/dfire-v1-prepared-v2/data.yaml")
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/kaggle/working/dfire-v1-prepared-v2/loader-parity-report.json"),
    )
    args = parser.parse_args()
    try:
        report = verify_loader_parity(args.data, args.split, args.imgsz, args.output)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Loader parity check could not start: {exc}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["matching"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
