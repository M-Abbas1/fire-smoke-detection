"""Create a reproducible, non-destructive D-Fire training view in Kaggle."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _clip_box_to_image(
    class_id: int, x_center: float, y_center: float, width: float, height: float
) -> tuple[int, float, float, float, float]:
    """Clip an oversized normalized YOLO box to the image canvas."""
    x_min = max(0.0, x_center - width / 2)
    y_min = max(0.0, y_center - height / 2)
    x_max = min(1.0, x_center + width / 2)
    y_max = min(1.0, y_center + height / 2)
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("Oversized box does not overlap the image after clipping")
    return (
        class_id,
        (x_min + x_max) / 2,
        (y_min + y_max) / 2,
        x_max - x_min,
        y_max - y_min,
    )


def _format_row(values: tuple[int, float, float, float, float]) -> str:
    """Serialize one normalized detection row with stable precision."""
    return f"{values[0]} " + " ".join(f"{value:.12g}" for value in values[1:])


def _prepare_label_file(
    source: Path,
    destination: Path,
    relative_label: Path,
    split_name: str,
    num_classes: int,
) -> dict[str, Any]:
    """Copy one label file, dropping zero-area rows and clipping oversized boxes."""
    try:
        raw_lines = source.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Cannot read annotation file {source}: {exc}") from exc

    output_lines: list[str] = []
    changes: list[dict[str, Any]] = []
    input_rows = 0
    for line_number, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        input_rows += 1
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{source}:{line_number}: expected 5 values, found {len(values)}")
        try:
            class_id = int(values[0])
            x_center, y_center, width, height = (float(value) for value in values[1:])
        except ValueError as exc:
            raise ValueError(f"{source}:{line_number}: invalid class or box value") from exc
        coordinates = (x_center, y_center, width, height)
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"{source}:{line_number}: coordinates must be finite")
        if not 0 <= class_id < num_classes:
            raise ValueError(f"{source}:{line_number}: class ID {class_id} is out of range")
        if not 0 <= x_center <= 1 or not 0 <= y_center <= 1:
            raise ValueError(f"{source}:{line_number}: box center is outside [0, 1]")
        if width <= 0 or height <= 0:
            changes.append(
                {
                    "action": "dropped_zero_area_row",
                    "split": split_name,
                    "label_file": relative_label.as_posix(),
                    "line": line_number,
                    "original": line,
                }
            )
            continue
        if width > 1 or height > 1:
            clipped = _clip_box_to_image(class_id, x_center, y_center, width, height)
            output_lines.append(_format_row(clipped))
            changes.append(
                {
                    "action": "clipped_box_to_image",
                    "split": split_name,
                    "label_file": relative_label.as_posix(),
                    "line": line_number,
                    "original": line,
                    "prepared": _format_row(clipped),
                }
            )
            continue
        output_lines.append(raw_line)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(output_lines) + ("\n" if output_lines else ""), encoding="utf-8")
    return {
        "input_rows": input_rows,
        "prepared_rows": len(output_lines),
        "empty_after_preparation": not output_lines,
        "changes": changes,
    }


def prepare_dataset(config_path: Path, output_root: Path | None = None) -> dict[str, Any]:
    """Prepare labels and symlink source images into a fresh working directory.

    The Kaggle source remains read-only. The output directory must not exist;
    this prevents overwriting a previously prepared dataset version.
    """
    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")
    source_root = Path(config["dataset_root"]).expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {source_root}; run this in Kaggle with D-Fire attached")
    if output_root is None:
        output_value = config.get("prepared_dataset_root")
        if not output_value:
            raise ValueError("Set 'prepared_dataset_root' in the dataset config or pass --output-root")
        output_root = Path(output_value).expanduser()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(
            f"Prepared dataset directory already exists: {output_root}. Choose a new output root; "
            "existing prepared data will not be overwritten."
        )

    class_names = {int(class_id): str(name) for class_id, name in config["class_names"].items()}
    if sorted(class_names) != list(range(len(class_names))):
        raise ValueError("Class IDs must be contiguous from 0")
    splits = config.get("splits")
    if not isinstance(splits, dict) or not splits:
        raise ValueError("Dataset config 'splits' must be a non-empty mapping")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir()
    split_reports: dict[str, Any] = {}
    all_changes: list[dict[str, Any]] = []
    total_rows_before = 0
    total_rows_after = 0

    for split_name, relative_images in splits.items():
        source_images = source_root / str(relative_images)
        source_labels = source_images.parent / "labels"
        if not source_images.is_dir() or not source_labels.is_dir():
            raise FileNotFoundError(f"Missing image or label directory for split '{split_name}'")
        image_paths = sorted(
            path for path in source_images.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        source_label_paths = sorted(path for path in source_labels.rglob("*.txt") if path.is_file())
        expected_labels = {
            path.relative_to(source_images).with_suffix(".txt") for path in image_paths
        }
        actual_labels = {path.relative_to(source_labels) for path in source_label_paths}
        if expected_labels != actual_labels:
            missing = len(expected_labels - actual_labels)
            orphan = len(actual_labels - expected_labels)
            raise ValueError(
                f"Split '{split_name}' pairing changed: {missing} missing labels, {orphan} orphan labels"
            )

        output_images = output_root / str(relative_images)
        output_images.mkdir(parents=True, exist_ok=True)
        for image_path in image_paths:
            relative_image = image_path.relative_to(source_images)
            output_image = output_images / relative_image
            output_image.parent.mkdir(parents=True, exist_ok=True)
            # Keep the containing directory writable and under /kaggle/working.
            # Ultralytics derives label/cache paths from each image path; a
            # directory symlink resolves those paths back into read-only input.
            output_image.symlink_to(image_path.resolve())
        output_labels = output_images.parent / "labels"
        split_changes: list[dict[str, Any]] = []
        split_rows_before = 0
        split_rows_after = 0
        empty_after = 0
        for relative_label in sorted(expected_labels):
            result = _prepare_label_file(
                source_labels / relative_label,
                output_labels / relative_label,
                relative_label,
                str(split_name),
                len(class_names),
            )
            split_rows_before += result["input_rows"]
            split_rows_after += result["prepared_rows"]
            empty_after += int(result["empty_after_preparation"])
            split_changes.extend(result["changes"])
        total_rows_before += split_rows_before
        total_rows_after += split_rows_after
        all_changes.extend(split_changes)
        split_reports[str(split_name)] = {
            "images": len(image_paths),
            "label_files": len(expected_labels),
            "empty_label_files_after_preparation": empty_after,
            "input_rows": split_rows_before,
            "prepared_rows": split_rows_after,
            "dropped_rows": sum(item["action"] == "dropped_zero_area_row" for item in split_changes),
            "clipped_rows": sum(item["action"] == "clipped_box_to_image" for item in split_changes),
        }

    yaml_data: dict[str, Any] = {
        "path": str(output_root),
        "train": str(splits["train"]),
        "val": str(splits.get("validation", splits.get("val"))),
        "test": str(splits["test"]),
        "names": [class_names[index] for index in range(len(class_names))],
        "nc": len(class_names),
    }
    (output_root / "data.yaml").write_text(
        yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8"
    )

    validation_config = dict(config)
    validation_config["dataset_root"] = str(output_root)
    validation_config["dataset_yaml"] = "data.yaml"
    validation_config["validation_report_output"] = str(output_root / "validation-report.json")
    validation_config["prepared_dataset_root"] = str(output_root)
    (output_root / "validation-config.yaml").write_text(
        yaml.safe_dump(validation_config, sort_keys=False), encoding="utf-8"
    )

    manifest = {
        "dataset_id": config.get("dataset_id", "D-Fire"),
        "source_dataset_version": config.get("dataset_version"),
        "prepared_view_id": "D-Fire-v1-prepared-annotations-v2",
        "source_root": str(source_root),
        "prepared_root": str(output_root),
        "source_data_modified": False,
        "policy": {
            "zero_or_negative_area_rows": "drop_annotation_row_and_keep_image",
            "width_or_height_above_one": "clip_box_corners_to_normalized_image_bounds",
            "edge_crossing_with_components_in_range": "preserve_source_row",
        },
        "input_box_rows": total_rows_before,
        "prepared_box_rows": total_rows_after,
        "dropped_rows": sum(item["action"] == "dropped_zero_area_row" for item in all_changes),
        "clipped_rows": sum(item["action"] == "clipped_box_to_image" for item in all_changes),
        "splits": split_reports,
        "changes": all_changes,
        "data_yaml": str(output_root / "data.yaml"),
        "validation_config": str(output_root / "validation-config.yaml"),
    }
    (output_root / "preparation-manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> int:
    """Run D-Fire working-view preparation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    try:
        manifest = prepare_dataset(args.config, args.output_root)
    except (FileNotFoundError, FileExistsError, ValueError, KeyError) as exc:
        parser.exit(2, f"Preparation failed: {exc}\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
