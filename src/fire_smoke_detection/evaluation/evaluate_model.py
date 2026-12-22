"""Evaluate one trained checkpoint on the D-Fire validation split."""

from __future__ import annotations

import argparse
import json
import platform
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import RTDETR, YOLO


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping and report file-specific errors."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _resolve_family(model_id: str, models: dict[str, Any]) -> str:
    """Return the configured implementation family for a model identifier."""
    for variants in models.get("yolo", {}).get("model_checkpoints", {}).values():
        if isinstance(variants, list) and any(
            model_id in {checkpoint, Path(checkpoint).stem} for checkpoint in variants
        ):
            return "yolo"
    if model_id in {"yolov6", "v6/yolov6.yaml"}:
        return "yolo"
    if any(
        model_id in {checkpoint, Path(checkpoint).stem}
        for checkpoint in models.get("detr_family", {}).get("variants", [])
    ):
        return "rtdetr"
    raise ValueError(f"Model '{model_id}' is not present in configs/models.yaml")


def evaluate_checkpoint(
    model_id: str,
    checkpoint: Path,
    evaluation_config_path: Path,
    models_config_path: Path,
    dataset_config_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Measure validation metrics, per-class AP, inference speed, and GPU memory.

    The test split is intentionally unavailable from this evaluator.
    """
    import ultralytics

    evaluation = _load_yaml(evaluation_config_path)
    models = _load_yaml(models_config_path)
    dataset = _load_yaml(dataset_config_path)
    if ultralytics.__version__ != str(models.get("ultralytics_version")):
        raise ValueError(
            f"Ultralytics {ultralytics.__version__} is installed; "
            f"configs/models.yaml requires {models.get('ultralytics_version')}"
        )
    if evaluation.get("split") != "val":
        raise ValueError("This evaluator is validation-only; set split: val")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the benchmark evaluation")
    try:
        device_index = torch.cuda.current_device()
        gpu = torch.cuda.get_device_properties(device_index)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(
            "CUDA is reported available, but PyTorch could not initialize the current device "
            f"(device_count={torch.cuda.device_count()}): {exc}"
        ) from exc
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint}")
    data_yaml = Path(evaluation["data"]).expanduser()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Prepared dataset YAML not found: {data_yaml}")
    family = _resolve_family(model_id, models)

    run_dir = checkpoint.parent.parent
    output_path = output_path or run_dir / "validation-metrics.json"
    output_path = output_path.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation report: {output_path}")

    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", run_dir.name).strip("-")
    validation_project = run_dir.parent.parent / "validation"
    validation_run = validation_project / f"{stem}-val"
    if validation_run.exists():
        raise FileExistsError(f"Refusing to overwrite existing Ultralytics output: {validation_run}")

    model = RTDETR(str(checkpoint)) if family == "rtdetr" else YOLO(str(checkpoint))
    torch.cuda.reset_peak_memory_stats(device_index)
    metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=int(evaluation.get("imgsz", 640)),
        batch=int(evaluation.get("batch", 16)),
        workers=int(evaluation.get("workers", 4)),
        conf=float(evaluation.get("confidence_threshold", 0.001)),
        iou=float(evaluation.get("iou_threshold", 0.7)),
        plots=bool(evaluation.get("plots", False)),
        project=str(validation_project),
        name=f"{stem}-val",
        exist_ok=False,
        device=str(device_index),
        verbose=False,
    )
    torch.cuda.synchronize(device_index)
    per_class = metrics.summary(decimals=6)
    report = {
        "model": model_id,
        "checkpoint": str(checkpoint),
        "dataset_id": dataset.get("dataset_id", "D-Fire"),
        "dataset_version": dataset.get("dataset_version"),
        "prepared_view": "D-Fire-v1-prepared-annotations-v2",
        "split": "validation",
        "evaluation_config": str(evaluation_config_path),
        "data_yaml": str(data_yaml),
        "ultralytics_version": ultralytics.__version__,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": gpu.name,
        "gpu_memory_gib": gpu.total_memory / 1024**3,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated(device_index) / 1024**2,
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "metrics": metrics.results_dict,
        "per_class_metrics": per_class,
        "speed_ms_per_image": metrics.speed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ultralytics_output": str(validation_run),
        "report_path": str(output_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


def main() -> int:
    """Run validation for one trained checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Configured model ID, e.g. yolov8n or rtdetr-l")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the trained best.pt")
    parser.add_argument("--evaluation-config", type=Path, default=Path("configs/evaluation.yaml"))
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        report = evaluate_checkpoint(
            args.model,
            args.checkpoint,
            args.evaluation_config,
            args.models_config,
            args.dataset_config,
            args.output,
        )
    except RuntimeError as exc:
        parser.exit(
            2,
            f"Evaluation failed: {exc}\nFull traceback:\n{traceback.format_exc()}",
        )
    except (FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"Evaluation could not start: {exc}\n")
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
