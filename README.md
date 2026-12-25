# General-Purpose Fire and Smoke Detection

Research project benchmarking trainable YOLO object-detection checkpoint variants and RT-DETR-L/X on D-Fire, then using the selected model in a real-time fire/smoke detection and alerting application. The project plan is in [`docs/project_plan.md`](docs/project_plan.md).

## Project status

Phases 1–3 are complete. Phase 4 (model experiments) is in progress. D-Fire Kaggle version 1 remains the read-only source; training uses the validated prepared view under `/kaggle/working/`. Dataset facts and license conditions are recorded with their source and verification status.

## Repository contents

- `configs/`: local/Kaggle path, training, evaluation, and model templates.
- `docs/`: project plan, D-Fire source record, experiment protocol, and progress log.
- `src/`: future reusable Python modules, organized by project task.
- `notebooks/`: focused notebooks for later inspection and experiments.
- `experiments/`: registries and result table templates; no results are recorded yet.
- `reports/`: future figures, tables, and evaluation reports.
- `deployment/`: final real-time application entry point and setup guide.
- External-dataset evaluation is outside the current study scope.

Images, annotations, checkpoints, and other large artifacts should remain outside GitHub. Use Kaggle Datasets for input data and `/kaggle/working/` for Kaggle outputs, as described in the project plan.

Flare Guard is a reference for video/webcam inference and Telegram/WhatsApp alerting. Its README describes a separate Roboflow dataset, so its reported metrics are not directly comparable to our D-Fire benchmark.

## Local setup

Python 3.10 or newer is the initial project target. Create and activate a virtual environment, then install the declared project dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependencies are starter declarations and should be pinned and validated when the first executable stage is implemented. No dataset or model is downloaded by these setup steps.

## Configuration

Review the YAML files in `configs/` before using future scripts. Replace local path placeholders with paths appropriate to the current machine or Kaggle session. Keep Kaggle mount paths in configuration rather than source code. Training and evaluation templates are not yet validated for a specific dataset or GPU.

## D-Fire compatibility check

With this repository available in Kaggle and the D-Fire input attached, prepare the derived training view and validate it from the repository root:

```bash
python -m pip install -e . --no-deps
python -m fire_smoke_detection.data.prepare_dataset --config configs/dataset.yaml
python -m fire_smoke_detection.data.validate_dataset --config /kaggle/working/dfire-v1-prepared-v2/validation-config.yaml
python -m fire_smoke_detection.data.verify_loader_parity --data /kaggle/working/dfire-v1-prepared-v2/data.yaml --split val
```

Preparation creates per-image symlinks under `/kaggle/working/dfire-v1-prepared-v2` so Ultralytics keeps image, label, and cache paths on writable storage. It writes derived labels and a standard Ultralytics `data.yaml`, and records every annotation change in `preparation-manifest.json`. It drops only zero-area annotation rows and clips positive boxes that exceed normalized width/height 1.0. It keeps every image and empty label file and leaves the mounted dataset unchanged. Validation checks all prepared image/label paths, class IDs, normalized boxes, and declared split image counts. It writes `validation-report.json`; edge-crossing boxes with normalized values in range remain warnings. Run YOLO and RT-DETR loader checks against the generated `data.yaml` before training.

The parity command builds Ultralytics' YOLO and RT-DETR validation datasets from the same YAML and compares the image order, classes, and boxes on the selected split. It writes `loader-parity-report.json` and does not download weights or train.

## Phase 4: run one model

After the prepared dataset and loader parity checks pass, run one configured model per Kaggle command. For example:

```bash
python -m fire_smoke_detection.training.train_model --model yolov8n
```

The model ID can be a configured checkpoint stem such as `yolov8n`, `yolo11s`, or `rtdetr-l`; use `yolov6` for the scratch-initialized YOLOv6 config. Each run requires CUDA, creates a unique directory under `/kaggle/working/fire-smoke-experiments/runs/`, and records status, environment, metrics, and the best checkpoint in the working-directory registry. Optional `--batch` or `--epochs` overrides are recorded with the run.

If Kaggle interrupts a run, resume it from that run's `weights/last.pt`:

```bash
python -m fire_smoke_detection.training.train_model \
  --model yolo26n \
  --resume /kaggle/working/fire-smoke-experiments/runs/<run-id>/weights/last.pt
```

Resume the same experiment in the same working directory, or restore the complete run folder and registry first. The runner uses the saved training settings and optimizer state and continues toward the original epoch target. Resume requires `last.pt`; do not pass `--batch` or `--epochs`. Use `best.pt` for evaluation and inference.

Evaluate a trained checkpoint on validation only to get per-class metrics and inference timing:

```bash
python -m fire_smoke_detection.evaluation.evaluate_model \
  --model yolov8n \
  --checkpoint /kaggle/working/fire-smoke-experiments/runs/dfire-v1-yolov8n-seed42-20261221T182812Z/weights/best.pt
```

The evaluator rejects any split other than validation and writes a detailed JSON report beside the run artifacts. Do not use validation results as final test results.

## Local video and webcam application

The first application stage runs a trained YOLO or RT-DETR checkpoint on a webcam or video file and displays annotated frames. Configure `configs/application.yaml`, or pass the checkpoint and source directly. Install the project after pulling the application files with `python -m pip install -e .`.

Webcam on the default camera:

```powershell
python -m fire_smoke_detection.inference.run_app --checkpoint "fire-smoke-experiments/runs/<run-id>/weights/best.pt" --source 0
```

Video file:

```powershell
python -m fire_smoke_detection.inference.run_app --checkpoint "fire-smoke-experiments/runs/<run-id>/weights/best.pt" --source "D:/Videos/fire-test.mp4"
```

For an RT-DETR checkpoint, add `--model-family rtdetr`. The preview exits when Q or Escape is pressed.

### Telegram alerts

Telegram notifications are disabled by default. To enable them:

1. Create a bot with Telegram's `@BotFather` and store its token in the `TELEGRAM_BOT_TOKEN` environment variable. Keep the token out of YAML and Git.
2. Open the bot chat from the recipient account and press **Start**. Telegram bots cannot initiate a private conversation.
3. Set `TELEGRAM_CHAT_ID`. To look up the ID after setting the token, run this in PowerShell:

   ```powershell
   $updates = Invoke-RestMethod -Uri "https://api.telegram.org/bot$($env:TELEGRAM_BOT_TOKEN)/getUpdates"
   $updates.result | ForEach-Object { $_.message.chat.id }
   ```

4. Set `alerts.telegram.enabled: true` in `configs/application.yaml`. The app sends an annotated JPEG and alert text when a detection meets `alerts.confidence_threshold`; `alerts.cooldown_seconds` limits repeat alerts per source and class. Sending uses a bounded background queue and retries temporary network/server errors so Telegram delays do not stop video inference.

The recipient must start the bot before alerts can be delivered. Test with a non-emergency clip and verify the chat ID before relying on notifications. Telegram delivery depends on internet access and is not a guaranteed emergency-response channel.

## GitHub preparation

The local repository is initialized. Set the GitHub remote after creating the intended repository:

```powershell
git remote add origin <github-repository-url>
git status
```

The repository is connected to its GitHub remote. No GitHub credentials are stored in this repository. Project-owned code and documentation are licensed under MIT as stated in `LICENSE`; dataset, third-party, and model licenses remain separate.

## Validation status

Phase 1 and 2 checks are recorded in `docs/progress_log.md`. Phase 3 requires running the annotation and loader checks in Kaggle; this cannot be completed from the local environment because the dataset is not downloaded here.
