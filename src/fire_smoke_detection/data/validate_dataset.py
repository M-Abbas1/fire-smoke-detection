"""Validate image-label pairing and normalized YOLO boxes for D-Fire."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MAX_ISSUES = 50
TOLERANCE = 1e-6


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load the dataset YAML and report configuration errors clearly."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {config_path}")
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")
    for key in ("dataset_root", "splits", "class_names"):
        if key not in config:
            raise ValueError(f"Missing required dataset config key: {key}")
    if not isinstance(config["splits"], dict) or not config["splits"]:
        raise ValueError("Dataset config 'splits' must be a non-empty mapping")
    if not isinstance(config["class_names"], dict) or not config["class_names"]:
        raise ValueError("Dataset config 'class_names' must be a non-empty mapping")
    return config


def _read_label_file(
    label_path: Path,
    num_classes: int,
    class_counts: Counter[int],
    add_issue: Any,
    add_warning: Any,
) -> int:
    """Validate YOLO detection rows in one label file and return row count."""
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        add_issue(f"Cannot read label file {label_path}: {exc}")
        return 0

    valid_rows = 0
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        values = line.split()
        if len(values) != 5:
            add_issue(
                f"{label_path}:{line_number}: expected 5 YOLO detection values, "
                f"found {len(values)}"
            )
            continue
        try:
            class_id = int(values[0])
        except ValueError:
            add_issue(f"{label_path}:{line_number}: class ID must be an integer")
            continue
        try:
            x_center, y_center, width, height = (float(value) for value in values[1:])
        except ValueError:
            add_issue(f"{label_path}:{line_number}: box coordinates must be numeric")
            continue
        box = (x_center, y_center, width, height)
        if not all(math.isfinite(value) for value in box):
            add_issue(f"{label_path}:{line_number}: box coordinates must be finite")
            continue
        if not 0 <= class_id < num_classes:
            add_issue(
                f"{label_path}:{line_number}: class ID {class_id} is outside "
                f"[0, {num_classes - 1}]"
            )
            continue
        if not all(0 <= value <= 1 for value in box):
            add_issue(f"{label_path}:{line_number}: normalized box values must be in [0, 1]")
            continue
        if width <= 0 or height <= 0:
            add_issue(f"{label_path}:{line_number}: box width and height must be positive")
            continue
        if (
            x_center - width / 2 < -TOLERANCE
            or y_center - height / 2 < -TOLERANCE
            or x_center + width / 2 > 1 + TOLERANCE
            or y_center + height / 2 > 1 + TOLERANCE
        ):
            add_warning(
                f"{label_path}:{line_number}: box edges extend outside the image; "
                "normalized YOLO values are in range and Ultralytics accepts this row"
            )
        class_counts[class_id] += 1
        valid_rows += 1
    return valid_rows


def validate_dataset(config_path: Path) -> dict[str, Any]:
    """Validate split folders, image-label pairs, and every YOLO label row.

    Empty label files are valid and represent negative images. Dataset files are
    only read; the report is written to the configured output path.
    """
    config = _load_config(config_path)
    root = Path(config["dataset_root"]).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset root not found: {root}. Run this command in Kaggle with "
            "the configured D-Fire input attached, or update dataset_root."
        )

    class_names = {int(class_id): str(name) for class_id, name in config["class_names"].items()}
    if sorted(class_names) != list(range(len(class_names))):
        raise ValueError("Class IDs in 'class_names' must be contiguous from 0")

    issues: list[str] = []
    warnings: list[str] = []
    total_issue_count = 0
    total_warning_count = 0

    def add_issue(message: str) -> None:
        nonlocal total_issue_count
        total_issue_count += 1
        if len(issues) < MAX_ISSUES:
            issues.append(message)

    def add_warning(message: str) -> None:
        nonlocal total_warning_count
        total_warning_count += 1
        if len(warnings) < MAX_ISSUES:
            warnings.append(message)

    expected_counts = config.get("yaml_declared_counts", {})
    split_reports: dict[str, Any] = {}
    for split_name, relative_images in config["splits"].items():
        image_dir = root / str(relative_images)
        if image_dir.name.lower() != "images":
            add_issue(f"Split '{split_name}' image path should end in an 'images' directory: {image_dir}")
            split_reports[str(split_name)] = {"images": 0, "labels": 0, "box_rows": 0}
            continue
        label_dir = image_dir.parent / "labels"
        if not image_dir.is_dir():
            add_issue(f"Split '{split_name}' image directory not found: {image_dir}")
            split_reports[str(split_name)] = {"images": 0, "labels": 0, "box_rows": 0}
            continue
        if not label_dir.is_dir():
            add_issue(f"Split '{split_name}' label directory not found: {label_dir}")
            split_reports[str(split_name)] = {"images": 0, "labels": 0, "box_rows": 0}
            continue

        image_paths = sorted(
            path for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        label_paths = sorted(path for path in label_dir.rglob("*.txt") if path.is_file())
        image_labels = {
            path.relative_to(image_dir).with_suffix(".txt"): path for path in image_paths
        }
        image_label_relpaths = set(image_labels)
        actual_label_relpaths = {path.relative_to(label_dir) for path in label_paths}
        missing_labels = sorted(image_label_relpaths - actual_label_relpaths)
        orphan_labels = sorted(actual_label_relpaths - image_label_relpaths)
        for relpath in missing_labels:
            add_issue(f"Split '{split_name}' has image without a label file: {image_labels[relpath]}")
        for relpath in orphan_labels:
            add_issue(f"Split '{split_name}' has label without an image: {label_dir / relpath}")

        class_counts: Counter[int] = Counter()
        box_rows = 0
        empty_labels = 0
        for relpath in sorted(image_label_relpaths & actual_label_relpaths):
            label_path = label_dir / relpath
            if label_path.stat().st_size == 0:
                empty_labels += 1
            box_rows += _read_label_file(
                label_path, len(class_names), class_counts, add_issue, add_warning
            )

        declared_count = expected_counts.get(split_name)
        count_matches = declared_count is None or int(declared_count) == len(image_paths)
        if not count_matches:
            add_issue(
                f"Split '{split_name}' contains {len(image_paths)} images, but data.yaml "
                f"declares {declared_count}"
            )
        split_reports[str(split_name)] = {
            "images": len(image_paths),
            "label_files": len(label_paths),
            "empty_label_files": empty_labels,
            "missing_label_files": len(missing_labels),
            "orphan_label_files": len(orphan_labels),
            "valid_box_rows": box_rows,
            "box_rows_by_class": {
                class_names[class_id]: class_counts[class_id] for class_id in class_names
            },
            "declared_image_count": declared_count,
            "declared_count_matches": count_matches,
        }

    report: dict[str, Any] = {
        "dataset_id": config.get("dataset_id", "D-Fire"),
        "dataset_version": config.get("dataset_version"),
        "dataset_root": str(root),
        "class_names": class_names,
        "valid": total_issue_count == 0,
        "error_count": total_issue_count,
        "issues_truncated": total_issue_count > len(issues),
        "issues": issues,
        "warning_count": total_warning_count,
        "warnings_truncated": total_warning_count > len(warnings),
        "warnings": warnings,
        "splits": split_reports,
    }
    report_path_value = config.get("validation_report_output")
    if report_path_value:
        report_path = Path(report_path_value).expanduser()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report["report_path"] = str(report_path)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    """Run the configured D-Fire validation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    args = parser.parse_args()
    try:
        report = validate_dataset(args.config)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Validation could not start: {exc}\n")

    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
