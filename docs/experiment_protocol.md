# Experiment Protocol

No experiments have been run. This protocol covers the configured read-only Kaggle D-Fire input, every checkpoint variant in `configs/models.yaml`, the scratch-initialized YOLOv6 config, and RT-DETR-L/X.

## Before training

- Record the attached Kaggle dataset version. Split directories exist, and non-empty label samples from train/val/test contain only declared IDs 0 and 1; visual class-to-ID verification remains a limitation unless sample images are reviewed.
- Generate a runtime data YAML with the mounted Kaggle root; do not modify the read-only source `data.yaml`.
- Confirm Ultralytics accepts the generated YAML. This check passed in the user's Kaggle session; it validates configuration and path resolution, not every annotation row.
- Run `python -m fire_smoke_detection.data.prepare_dataset --config configs/dataset.yaml` in Kaggle to write a derived view under `/kaggle/working/dfire-v1-prepared-v2`. It creates per-image symlinks under writable storage so Ultralytics does not resolve image, label, or cache paths into the read-only input. Preserve all images and source labels. The preparation drops only zero-area rows and clips boxes whose width/height exceed 1.0, with every change recorded in `preparation-manifest.json`.
- Run `python -m fire_smoke_detection.data.validate_dataset --config /kaggle/working/dfire-v1-prepared-v2/validation-config.yaml`. It validates image/label pairing, empty negative labels, class IDs, normalized box coordinates, positive box sizes, and declared split image counts. Preserve `validation-report.json`. Boxes whose normalized values are in range but whose derived edges cross image boundaries remain unchanged and are warnings consistent with Ultralytics' loader behavior.
- Run `python -m fire_smoke_detection.data.verify_loader_parity --data /kaggle/working/dfire-v1-prepared-v2/data.yaml --split val`. This passed in Kaggle: both loaders read 3,099 images and 3,931 boxes, reported matching labels, and had zero corrupt samples. It writes `loader-parity-report.json`.
- Use Ultralytics 8.4.251 for YOLO and RT-DETR, matching the reported Kaggle runtime. The 46 configured checkpoint names match the local 8.4.251 asset registry, and the YOLOv6 config exists; confirm Kaggle can retrieve the assets before training. Record Kaggle GPU/runtime details for each experiment.
- Treat YOLOv6 separately in interpretation because the installed package has no packaged pretrained checkpoint and this run starts from scratch.
- Freeze the model roster, data adapters, image size, seed policy, training budget, validation/checkpoint rule, and evaluation thresholds.
- Record Python, PyTorch, Ultralytics/DETR implementation, CUDA, driver, GPU, and dependency versions.

## Fair comparison

- Every model uses the same source images, split membership, and underlying bounding boxes. Any input conversion must be deterministic, validated, and recorded.
- Keep model-specific training changes explicit. Apply common budgets where feasible and report any deviations.
- Run `python -m fire_smoke_detection.training.train_model --model <configured-model-id>` once per matrix entry. The runner requires CUDA, enforces the pinned Ultralytics version, and writes a unique run directory and registry record. Any `--batch`/`--epochs` override must be recorded and justified.
- If a run is interrupted, continue it with `python -m fire_smoke_detection.training.train_model --model <configured-model-id> --resume <run-dir>/weights/last.pt`. Keep the original run folder and registry available, and restore the prepared dataset under the configured path in a fresh Kaggle session. Ultralytics resumes the saved optimizer and epoch state; use the same original run settings and do not pass batch/epoch overrides.
- Evaluate the trained best checkpoint on `val` with `python -m fire_smoke_detection.evaluation.evaluate_model --model <configured-model-id> --checkpoint <best.pt>`. The evaluator is validation-only and records per-class P/R/AP, overall metrics, per-image inference speed, environment, and GPU memory. Keep the test split untouched until model selection is complete.
- Screen each candidate with a predeclared seed. Repeat shortlisted candidates with at least three seeds when compute allows; preserve all runs and report the screening policy.
- Keep test data untouched through model selection. Evaluate the shortlist on the test split only after the selection rule is fixed.

## Required results

Report precision, recall, F1, mAP@0.5, mAP@0.5:0.95, fire/smoke class metrics, false-positive examples, model size, inference latency/FPS, and peak GPU memory. Record hardware, batch size, input size, and timing method. Do not select the application model by mAP alone.

## Application verification

Measure model-only and end-to-end video/webcam latency separately. Test detection display, alert thresholds, notification cooldowns, duplicate suppression, disabled/missing credentials, and provider failure/recovery. Use test recipients and keep secrets outside Git.
