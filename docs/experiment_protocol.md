# Experiment Protocol

No experiments have been run. This protocol covers the configured read-only Kaggle D-Fire input, every checkpoint variant in `configs/models.yaml`, the scratch-initialized YOLOv6 config, and RT-DETR-L/X.

## Before training

- Record the attached Kaggle dataset version. Split directories exist, and non-empty label samples from train/val/test contain only declared IDs 0 and 1; visual class-to-ID verification remains a limitation unless sample images are reviewed.
- Generate a runtime data YAML with the mounted Kaggle root; do not modify the read-only source `data.yaml`.
- Use Ultralytics 8.4.216 for YOLO and RT-DETR. Record any Kaggle package-version difference before training.
- Treat YOLOv6 separately in interpretation because the installed package has no packaged pretrained checkpoint and this run starts from scratch.
- Freeze the model roster, data adapters, image size, seed policy, training budget, validation/checkpoint rule, and evaluation thresholds.
- Record Python, PyTorch, Ultralytics/DETR implementation, CUDA, driver, GPU, and dependency versions.

## Fair comparison

- Every model uses the same source images, split membership, and underlying bounding boxes. Any input conversion must be deterministic, validated, and recorded.
- Keep model-specific training changes explicit. Apply common budgets where feasible and report any deviations.
- Screen each candidate with a predeclared seed. Repeat shortlisted candidates with at least three seeds when compute allows; preserve all runs and report the screening policy.
- Keep test data untouched through model selection. Evaluate the shortlist on the test split only after the selection rule is fixed.

## Required results

Report precision, recall, F1, mAP@0.5, mAP@0.5:0.95, fire/smoke class metrics, false-positive examples, model size, inference latency/FPS, and peak GPU memory. Record hardware, batch size, input size, and timing method. Do not select the application model by mAP alone.

## Application verification

Measure model-only and end-to-end video/webcam latency separately. Test detection display, alert thresholds, notification cooldowns, duplicate suppression, disabled/missing credentials, and provider failure/recovery. Use test recipients and keep secrets outside Git.
