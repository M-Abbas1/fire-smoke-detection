"""Display fire/smoke detections from a webcam or video file."""

from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import yaml
from ultralytics import RTDETR, YOLO

from fire_smoke_detection.notifications.alerting import CooldownGate, NotificationWorker
from fire_smoke_detection.notifications.telegram import TelegramNotifier

LOGGER = logging.getLogger(__name__)


def _load_config(path: Path) -> dict[str, Any]:
    """Read application YAML and validate that it contains a mapping."""
    if not path.is_file():
        raise FileNotFoundError(f"Application config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected an application config mapping in {path}")
    return config


def _parse_source(value: Any) -> int | str:
    """Convert an integer-like source to a camera index; keep other sources as paths."""
    if isinstance(value, int):
        return value
    source = str(value).strip()
    if source.isdecimal():
        return int(source)
    if not source:
        raise ValueError("Video source cannot be empty")
    return source


def _best_confidence_by_class(result: Any) -> dict[str, float]:
    """Return the strongest detection confidence for each class in a frame."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return {}
    class_ids = boxes.cls.int().cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    names = result.names
    strongest: dict[str, float] = {}
    for class_id, confidence in zip(class_ids, confidences):
        name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
        strongest[name] = max(strongest.get(name, 0.0), float(confidence))
    return strongest


def _encode_snapshot(frame: Any) -> bytes:
    """Create a reasonably sized JPEG snapshot for a Telegram photo alert."""
    height, width = frame.shape[:2]
    scale = min(1.0, 1280 / max(height, width))
    if scale < 1.0:
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
    success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not success:
        raise RuntimeError("Could not encode an alert snapshot as JPEG")
    return encoded.tobytes()


def run_app(config: dict[str, Any]) -> None:
    """Run live annotated inference until the user presses Q or Escape."""
    checkpoint_value = config.get("checkpoint")
    if not checkpoint_value:
        raise ValueError("Set checkpoint in configs/application.yaml or pass --checkpoint")
    checkpoint = Path(str(checkpoint_value)).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")

    model_family = str(config.get("model_family", "yolo")).lower()
    if model_family not in {"yolo", "rtdetr"}:
        raise ValueError("model_family must be either 'yolo' or 'rtdetr'")
    confidence = float(config.get("confidence_threshold", 0.25))
    iou = float(config.get("iou_threshold", 0.45))
    image_size = int(config.get("imgsz", 640))
    if not 0 <= confidence <= 1:
        raise ValueError("confidence_threshold must be in [0, 1]")
    if not 0 <= iou <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    if image_size <= 0:
        raise ValueError("imgsz must be positive")

    alerts = config.get("alerts", {})
    if not isinstance(alerts, dict):
        raise ValueError("alerts must be a mapping in the application config")
    alert_threshold = float(alerts.get("confidence_threshold", 0.60))
    cooldown_seconds = float(alerts.get("cooldown_seconds", 60))
    if not 0 <= alert_threshold <= 1:
        raise ValueError("alerts.confidence_threshold must be in [0, 1]")
    cooldown_gate = CooldownGate(cooldown_seconds)
    telegram_settings = alerts.get("telegram", {})
    if not isinstance(telegram_settings, dict):
        raise ValueError("alerts.telegram must be a mapping")
    notifier: TelegramNotifier | None = None
    if telegram_settings.get("enabled", False):
        token_env = str(telegram_settings.get("bot_token_env", "TELEGRAM_BOT_TOKEN"))
        chat_env = str(telegram_settings.get("chat_id_env", "TELEGRAM_CHAT_ID"))
        token = os.getenv(token_env)
        chat_id = os.getenv(chat_env)
        if not token or not chat_id:
            raise ValueError(
                f"Telegram is enabled but {token_env} and/or {chat_env} is not set"
            )
        notifier = TelegramNotifier(
            token,
            chat_id,
            timeout_seconds=float(telegram_settings.get("timeout_seconds", 10)),
            retries=int(telegram_settings.get("retries", 2)),
        )

    source = _parse_source(config.get("source", 0))
    if isinstance(source, str) and not Path(source).is_file():
        raise FileNotFoundError(f"Video file not found: {source}")
    model = RTDETR(str(checkpoint)) if model_family == "rtdetr" else YOLO(str(checkpoint))
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video source: {source}")
    notification_worker = (
        NotificationWorker(notifier.send_alert) if notifier is not None else None
    )

    title = str(config.get("window_name", "Fire and Smoke Detection"))
    fps = capture.get(cv2.CAP_PROP_FPS)
    is_camera = isinstance(source, int)
    frame_delay = 1 if is_camera or fps <= 0 else max(1, round(1000 / fps))
    predict_options: dict[str, Any] = {
        "conf": confidence,
        "iou": iou,
        "imgsz": image_size,
        "verbose": False,
    }
    if config.get("device") is not None:
        predict_options["device"] = str(config["device"])

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            predictions = model.predict(frame, **predict_options)
            result = predictions[0]
            annotated = result.plot()
            if notification_worker is not None:
                source_id = str(source)
                for class_name, score in _best_confidence_by_class(result).items():
                    event_key = f"{source_id}:{class_name}"
                    if score < alert_threshold or not cooldown_gate.claim(event_key):
                        continue
                    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                    alert_text = (
                        f"Fire and smoke detection alert: {class_name}\n"
                        f"Confidence: {score:.1%}\n"
                        f"Source: {source_id}\n"
                        f"Time: {timestamp}"
                    )
                    photo = None
                    if telegram_settings.get("send_snapshot", True):
                        try:
                            photo = _encode_snapshot(annotated)
                        except RuntimeError:
                            LOGGER.exception("Could not encode Telegram alert snapshot")
                    notification_worker.submit(alert_text, photo)
            cv2.imshow(title, annotated)
            key = cv2.waitKey(frame_delay) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        if notification_worker is not None:
            notification_worker.close()
        capture.release()
        cv2.destroyAllWindows()


def main() -> int:
    """Load the app config, apply command-line overrides, and run inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/application.yaml"))
    parser.add_argument("--checkpoint", type=Path, help="Trained YOLO or RT-DETR checkpoint")
    parser.add_argument("--model-family", choices=("yolo", "rtdetr"))
    parser.add_argument("--source", help="Camera index (such as 0) or video file path")
    parser.add_argument("--device", help='Inference device, for example "0" or "cpu"')
    args = parser.parse_args()

    try:
        config = _load_config(args.config)
        if args.checkpoint is not None:
            config["checkpoint"] = str(args.checkpoint)
        if args.model_family is not None:
            config["model_family"] = args.model_family
        if args.source is not None:
            config["source"] = args.source
        if args.device is not None:
            config["device"] = args.device
        run_app(config)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Application could not start: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
