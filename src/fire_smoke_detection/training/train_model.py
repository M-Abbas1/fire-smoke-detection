"""Run one configured YOLO or RT-DETR detection experiment."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import RTDETR, YOLO

REGISTRY_FIELDS = [
    "experiment_id",
    "model",
    "dataset_version",
    "config_path",
    "seed",
    "python_version",
    "pytorch_version",
    "ultralytics_version",
    "hardware",
    "started_at",
    "status",
    "output_dir",
    "best_checkpoint",
    "notes",
]


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping with a path-specific error message."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _resolve_model(model_id: str, models: dict[str, Any]) -> tuple[str, str]:
    """Return model family and configured checkpoint/config for a model ID."""
    for family, entries in models.get("yolo", {}).get("model_checkpoints", {}).items():
        if family == "yolov6" and model_id in {"yolov6", "v6/yolov6.yaml"}:
            return "yolo", str(entries["model_config"])
        if isinstance(entries, list):
            for checkpoint in entries:
                if model_id in {checkpoint, Path(checkpoint).stem}:
                    return "yolo", str(checkpoint)
    for checkpoint in models.get("detr_family", {}).get("variants", []):
        if model_id in {checkpoint, Path(checkpoint).stem}:
            return "rtdetr", str(checkpoint)
    valid = [
        Path(checkpoint).stem
        for variants in models.get("yolo", {}).get("model_checkpoints", {}).values()
        if isinstance(variants, list)
        for checkpoint in variants
    ]
    valid.extend(Path(item).stem for item in models.get("detr_family", {}).get("variants", []))
    valid.append("yolov6")
    raise ValueError(f"Unknown model '{model_id}'. Configured model IDs include: {', '.join(valid)}")


def _upsert_registry(registry_path: Path, row: dict[str, Any]) -> None:
    """Atomically append or update one experiment registry row."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if registry_path.is_file():
        with registry_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames and reader.fieldnames != REGISTRY_FIELDS:
                raise ValueError(
                    f"Registry columns in {registry_path} do not match the expected schema"
                )
            rows = list(reader)
    replaced = False
    for index, existing in enumerate(rows):
        if existing.get("experiment_id") == row["experiment_id"]:
            rows[index] = {key: str(row.get(key, "")) for key in REGISTRY_FIELDS}
            replaced = True
            break
    if not replaced:
        rows.append({key: str(row.get(key, "")) for key in REGISTRY_FIELDS})
    temp_path = registry_path.with_suffix(registry_path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REGISTRY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(registry_path)


def _find_registry_row(registry_path: Path, experiment_id: str) -> dict[str, str] | None:
    """Return an existing experiment row, validating the registry schema."""
    if not registry_path.is_file():
        return None
    with registry_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames and reader.fieldnames != REGISTRY_FIELDS:
            raise ValueError(
                f"Registry columns in {registry_path} do not match the expected schema"
            )
        return next(
            (row for row in reader if row.get("experiment_id") == experiment_id),
            None,
        )


def _serializable_metrics(metrics: Any) -> dict[str, Any]:
    """Convert Ultralytics metrics into JSON-safe scalar values."""
    if hasattr(metrics, "results_dict"):
        metrics = metrics.results_dict
    if not isinstance(metrics, dict):
        return {}
    result: dict[str, Any] = {}
    for key, value in metrics.items():
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, (int, float, str, bool)):
            result[str(key)] = value
        else:
            result[str(key)] = str(value)
    return result


def run_experiment(
    model_id: str,
    training_config_path: Path,
    models_config_path: Path,
    dataset_config_path: Path,
    batch_override: int | None = None,
    epochs_override: int | None = None,
    resume_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Train a fresh model or resume an interrupted run from its last.pt."""
    training = _read_yaml(training_config_path)
    models = _read_yaml(models_config_path)
    dataset = _read_yaml(dataset_config_path)
    import ultralytics

    expected_ultralytics = str(models.get("ultralytics_version", ""))
    if expected_ultralytics and ultralytics.__version__ != expected_ultralytics:
        raise ValueError(
            f"Ultralytics {ultralytics.__version__} is installed; "
            f"the model config requires {expected_ultralytics}"
        )
    data_yaml = Path(training["data"]).expanduser()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Prepared dataset YAML not found: {data_yaml}")
    if training.get("require_cuda", True) and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark, but no GPU is available")

    family, checkpoint = _resolve_model(model_id, models)
    if checkpoint.endswith(".yaml"):
        from ultralytics import __file__ as ultralytics_init

        checkpoint = str(Path(ultralytics_init).parent / "cfg" / "models" / checkpoint)
    if not Path(checkpoint).is_file() and checkpoint.endswith(".yaml"):
        raise FileNotFoundError(f"Configured model YAML not found: {checkpoint}")

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_memory_gib = (
        torch.cuda.get_device_properties(0).total_memory / 1024**3
        if torch.cuda.is_available()
        else 0.0
    )
    seed = int(training.get("seed", 42))
    batch = int(batch_override if batch_override is not None else training.get("batch", 16))
    epochs = int(epochs_override if epochs_override is not None else training.get("epochs", 100))
    if batch <= 0 or epochs <= 0:
        raise ValueError("batch and epochs must be positive")
    if resume_checkpoint is not None and (
        batch_override is not None or epochs_override is not None
    ):
        raise ValueError(
            "Do not pass --batch or --epochs when resuming; saved run settings are restored"
        )

    project = Path(training["project"]).expanduser()
    registry_path = Path(
        training.get("registry_path", project.parent / "experiment_registry.csv")
    ).expanduser()
    hardware = f"{device_name} ({gpu_memory_gib:.2f} GiB)"
    original_notes = ""
    if resume_checkpoint is not None:
        resume_checkpoint = resume_checkpoint.expanduser().resolve()
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint}")
        if (
            resume_checkpoint.name.lower() != "last.pt"
            or resume_checkpoint.parent.name != "weights"
        ):
            raise ValueError(
                "Resume from the interrupted run's weights/last.pt checkpoint; "
                "best.pt is for evaluation or inference"
            )
        output_dir = resume_checkpoint.parent.parent
        experiment_id = output_dir.name
        existing_row = _find_registry_row(registry_path, experiment_id)
        completed_metadata = output_dir / "run_metadata.json"
        if completed_metadata.is_file() or (
            existing_row and existing_row.get("status") == "completed"
        ):
            raise ValueError(
                f"Experiment '{experiment_id}' is already completed; start a new experiment instead"
            )
        if existing_row and existing_row.get("model") != model_id:
            raise ValueError(
                f"Resume checkpoint belongs to model '{existing_row.get('model')}', "
                f"not requested model '{model_id}'"
            )
        registry_row = existing_row or {
            "experiment_id": experiment_id,
            "model": model_id,
            "dataset_version": (
                f"{dataset.get('dataset_id', 'D-Fire')}-v{dataset.get('dataset_version')} prepared-v2"
            ),
            "config_path": str(training_config_path),
            "seed": str(seed),
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
            "hardware": hardware,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "output_dir": str(output_dir),
            "best_checkpoint": str(output_dir / "weights" / "best.pt"),
            "notes": "registry row reconstructed while resuming an interrupted run",
        }
        original_notes = registry_row.get("notes", "")
        registry_row["status"] = "running"
        registry_row["notes"] = f"{original_notes}; resuming from {resume_checkpoint}"
    else:
        run_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", model_id).strip("-")
        started = datetime.now(timezone.utc)
        experiment_id = f"dfire-v1-{run_name}-seed{seed}-{started.strftime('%Y%m%dT%H%M%SZ')}"
        output_dir = project / experiment_id
        if output_dir.exists():
            raise FileExistsError(
                f"Experiment output already exists; refusing to overwrite: {output_dir}"
            )
        registry_row = {
            "experiment_id": experiment_id,
            "model": model_id,
            "dataset_version": f"{dataset.get('dataset_id', 'D-Fire')}-v{dataset.get('dataset_version')} prepared-v2",
            "config_path": str(training_config_path),
            "seed": seed,
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
            "hardware": hardware,
            "started_at": started.isoformat(),
            "status": "running",
            "output_dir": str(output_dir),
            "best_checkpoint": "",
            "notes": f"checkpoint={checkpoint}; batch={batch}; epochs={epochs}",
        }
    _upsert_registry(registry_path, registry_row)

    if resume_checkpoint is not None:
        train_args = {"resume": True, "data": str(data_yaml)}
    else:
        train_args = {
            "data": str(data_yaml),
            "project": str(project),
            "name": experiment_id,
            "exist_ok": False,
            "imgsz": int(training.get("imgsz", 640)),
            "epochs": epochs,
            "batch": batch,
            "patience": int(training.get("patience", 20)),
            "workers": int(training.get("workers", 4)),
            "optimizer": str(training.get("optimizer", "AdamW")),
            "seed": seed,
            "deterministic": bool(training.get("deterministic", True)),
            "amp": bool(training.get("amp", True)),
            "save": bool(training.get("save", True)),
            "plots": bool(training.get("plots", True)),
            "val": bool(training.get("val", True)),
            "device": 0 if torch.cuda.is_available() else "cpu",
        }
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
    start_time = time.perf_counter()
    try:
        model_path = str(resume_checkpoint) if resume_checkpoint is not None else checkpoint
        model = YOLO(model_path) if family == "yolo" else RTDETR(model_path)
        model.train(**train_args)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        duration_seconds = time.perf_counter() - start_time
        trainer = model.trainer
        metrics = _serializable_metrics(getattr(trainer, "metrics", {}))
        best_checkpoint = str(getattr(trainer, "best", ""))
        peak_memory_mib = (
            torch.cuda.max_memory_allocated(0) / 1024**2 if torch.cuda.is_available() else 0.0
        )
        completion_note = (
            f"resume_duration_seconds={duration_seconds:.2f}; "
            f"resume_peak_gpu_memory_mib={peak_memory_mib:.1f}"
            if resume_checkpoint is not None
            else f"duration_seconds={duration_seconds:.2f}; "
            f"peak_gpu_memory_mib={peak_memory_mib:.1f}; batch={batch}; epochs={epochs}"
        )
        if resume_checkpoint is not None:
            completion_note = f"resumed_from={resume_checkpoint}; {completion_note}"
        registry_row.update(
            {
                "status": "completed",
                "best_checkpoint": best_checkpoint,
                "notes": (
                    f"{original_notes}; {completion_note}"
                    if resume_checkpoint
                    else completion_note
                ),
            }
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        run_metadata = {
            **registry_row,
            "checkpoint": checkpoint,
            "dataset_yaml": str(data_yaml),
            "models_config": str(models_config_path),
            "dataset_config": str(dataset_config_path),
            "cuda_version": torch.version.cuda,
            "train_args": train_args,
            "metrics": metrics,
            "duration_seconds": duration_seconds,
            "peak_gpu_memory_mib": peak_memory_mib,
            "resumed_from_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
        }
        (output_dir / "run_metadata.json").write_text(
            json.dumps(run_metadata, indent=2), encoding="utf-8"
        )
        _upsert_registry(registry_path, registry_row)
        return run_metadata
    except Exception as exc:
        registry_row["status"] = "failed"
        failure_note = f"{type(exc).__name__}: {exc}"
        registry_row["notes"] = (
            f"{original_notes}; resume failed from {resume_checkpoint}; {failure_note}"
            if resume_checkpoint
            else f"{failure_note}; batch={batch}; epochs={epochs}"
        )
        _upsert_registry(registry_path, registry_row)
        raise


def main() -> int:
    """Run one model experiment from the configured benchmark matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Configured model ID, e.g. yolov8n or rtdetr-l")
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--batch", type=int, default=None, help="Optional recorded batch-size override")
    parser.add_argument("--epochs", type=int, default=None, help="Optional recorded epoch override")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume an interrupted experiment from its weights/last.pt checkpoint",
    )
    args = parser.parse_args()
    try:
        result = run_experiment(
            args.model,
            args.training_config,
            args.models_config,
            args.dataset_config,
            args.batch,
            args.epochs,
            args.resume,
        )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Training could not start: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
