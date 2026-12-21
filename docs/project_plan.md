# General-Purpose Fire and Smoke Detection: Revised Project Plan

## 1. Project goal

Build and evaluate a fire and smoke detection system using the D-Fire dataset. The work has two outcomes:

1. Compare every trainable YOLO object-detection checkpoint variant in the locked Ultralytics environment, plus RT-DETR-L and RT-DETR-X, on the same D-Fire splits.
2. Use the selected benchmark model in a real-time application that accepts video/webcam input, displays detections, and can send Telegram and WhatsApp alerts.

The aim is to develop a reproducible system and comparison. Do not describe it as novel or safer than existing systems without a literature and system comparison.

## 2. Reference system

[Flare Guard](https://github.com/sayedgamal99/Real-Time-Smoke-Fire-Detection-YOLO11) is a functional reference for real-time video/webcam inference and Telegram/WhatsApp alerts. Its README describes a YOLO11 model and a 10,463-image Roboflow dataset with its own train/validation/test split. That dataset and its reported results are separate from this project's D-Fire benchmark; do not use its metrics as a direct baseline.

The project will extend the reference idea by benchmarking multiple YOLO generations and RT-DETR variants on D-Fire before selecting the model used in the application. The reference does not establish the date, novelty, or comparative performance of this project.

## 3. Scope

### Included

- D-Fire as the single benchmark dataset.
- The supplied D-Fire splits, after a minimal compatibility and split check.
- YOLO object-detection families and all documented detection sizes that can be trained in the pinned framework version.
- RT-DETR-L and RT-DETR-X as DETR-family object-detection baselines, using the same Ultralytics implementation.
- Common evaluation metrics, per-class results, compute and inference-speed measurements.
- A real-time video/webcam application with configurable thresholds and Telegram/WhatsApp notifications.
- Reproducible experiment records, model selection rationale, application usage notes, and final research documentation.

### Out of scope

- Combining D-Fire with other datasets or collecting new images.
- Building a new annotation dataset, per-image scenario taxonomy, or large dataset inventory.
- Deep dataset exploration that does not affect model compatibility or experiment validity.
- External-dataset benchmarking in this project version.
- Training a separate model for each deployment feature.

Retain only the checks required to load D-Fire correctly, confirm its class mapping and official split structure, and ensure the compared models see the same examples and labels. Keep the source archive unchanged.

## 4. Dataset and provenance

Use one exact Kaggle D-Fire dataset version for all model runs. The selected input is `sayedgamal99/smoke-fire-detection-yolo`, linked by the D-Fire project repository. Record its Kaggle version, source URL, citation, and split names. Keep the Kaggle input read-only; store any required deterministic conversion under `/kaggle/working/` and record its configuration.

The D-Fire repository reports normalized YOLO labels. Confirm the class mapping and label files for the chosen archive. Convert labels deterministically for DETR if required; both frameworks must receive the same images and underlying boxes.

The upstream repository's license file applies CC0 to the collection but also warns that some images retain their original provider terms. Preserve this unresolved rights caveat in reports and check applicable terms before redistributing images or a derived dataset. See [`docs/dataset_sources.md`](dataset_sources.md).

Do not create a large dataset inventory. A compact manifest of the archive version, official split membership, class names, and any conversion is enough for this study.

## 5. Model comparison

### 5.1 Model roster

Benchmark object-detection variants, not segmentation, pose, classification, or other tasks. The initial family roster is:

- YOLOv3
- YOLOv5
- YOLOv6
- YOLOv8
- YOLOv9
- YOLOv10
- YOLO11
- YOLO12
- YOLO26
- RT-DETR-L and RT-DETR-X

For each YOLO family, include every documented detection size that supports training and validation in the pinned environment. Exclude a model-size combination when the selected implementation cannot train/evaluate it reproducibly; record the reason. YOLOv7 is excluded from this Ultralytics training matrix if it remains inference-only in the chosen release. Check current official support and available weights before freezing the roster in `configs/models.yaml`.

The configured roster covers YOLOv3, v5, v6, v8, v9, v10, YOLO11, YOLO12, YOLO26, and RT-DETR-L/X. All 46 checkpoint names match the Ultralytics 8.4.251 asset registry in the local `fire_detection` environment, and the YOLOv6 config exists. The same version is reported by Kaggle. YOLOv6 has no packaged pretrained checkpoint and is a separate scratch-initialized run. YOLO27 is excluded because Ultralytics documents its weights and package support as unavailable. See the [Ultralytics model catalog](https://docs.ultralytics.com/models).

### 5.2 Controlled training

- Use the same frozen D-Fire archive and official split for every run.
- Use the same input resolution, seed policy, epoch or compute budget, validation rule, and evaluation thresholds where the implementations permit.
- Use pretrained initializations only when documented; record exact checkpoint source and hash/version where available.
- Record framework/package versions, GPU, memory, training duration, full configuration, and checkpoint-selection rule.
- Document model-specific differences such as optimizer support, preprocessing, augmentation, batch size, or native loss setup. Do not claim identical training where it was not identical.
- Save every experiment to a unique directory. Never overwrite a previous run.
- Screen each model-size configuration with a declared seed. Repeat shortlisted candidates with at least three seeds when compute permits; report all screening results and the reason for shortlisting.

### 5.3 Evaluation and selection

Report at least:

- Precision, recall, F1, mAP@0.5, and mAP@0.5:0.95.
- AP/precision/recall for fire and smoke separately.
- Parameter count, checkpoint size, inference latency, FPS, and peak GPU memory using a stated hardware and batch-size protocol.
- False-positive examples and error analysis on held-out D-Fire test data.

Select the application model using validation results and the project's accuracy/speed/resource priorities. Keep the test split untouched until the shortlist and selection rule are fixed; evaluate shortlisted/final models on the test split once under the declared protocol. Do not select by mAP alone.

## 6. Real-time application

Build the application after model benchmarking and selection. Keep inference and notification code modular so model choice and notification providers are configurable.

### Core behavior

1. Accept a video file or webcam source; allow a network stream only if it can be supported and tested in the target environment.
2. Run the selected model and display fire/smoke labels, confidence scores, and bounding boxes.
3. Let the operator configure confidence thresholds and alert cooldowns.
4. On a qualifying detection, send a Telegram notification and a WhatsApp notification through supported provider APIs. Include timestamp, source identifier, class, confidence, and an image/frame when supported.
5. Prevent alert storms with per-source/class cooldowns and duplicate-event suppression. Keep video inference running if a notification provider is temporarily unavailable; log delivery failures and apply bounded retries.
6. Store tokens and recipient identifiers in environment variables or an ignored local secrets file. Never commit credentials or real recipient data.

Confirm the current WhatsApp provider, account setup, API limitations, costs, and message rules before implementing that integration. Use mocked/test recipients for development. Do not promise delivery latency until it is measured.

### Validation

Test image/video/webcam paths with recorded sample clips, then measure model-only latency and end-to-end frame/alert behavior separately. Test no-detection, repeated-detection cooldown, provider failure, missing credentials, and recovery behavior. Keep detection operational when alerts are disabled or unavailable.

## 7. Phases and completion gates

| Phase | Work | Completion gate |
| --- | --- | --- |
| 1. Repository foundation | GitHub setup, environment, configs, core docs | Completed and validated |
| 2. Scope and source lock | Confirm exact D-Fire archive, terms, split, benchmark roster, and Flare Guard reference | Source/version and model matrix recorded; rights caveat documented |
| 3. Benchmark preparation | Verify only loader compatibility, class IDs, labels, and official splits; pin software and evaluation protocol | Both YOLO and DETR data adapters produce consistent boxes on the same samples |
| 4. Model experiments | Train every supported YOLO detection family/size and the DETR baseline; maintain experiment registry | Runs are reproducible, non-overwriting, and have validation metrics |
| 5. Model selection and test | Shortlist by validation criteria, then evaluate selected models on the held-out test split | Per-class, aggregate, speed, memory, and error results recorded |
| 6. Real-time system | Implement video/webcam detection and Telegram/WhatsApp notifications with safe configuration | Functional tests pass for inference, cooldowns, failures, and secret handling |
| 7. Final report | Document benchmark, application design, limitations, and instructions | Reproducible report and user-facing setup guide complete |

Do not start the next phase until the current phase's gate is met. Dataset archive acquisition is Phase 2 work, not part of repository initialization.

## 8. Repository and documentation scope

Keep the repository focused on:

- `configs/`: dataset path, model matrix, training, evaluation, and app settings.
- `src/fire_smoke_detection/data/`: minimal D-Fire preparation, adapter, and validation utilities.
- `src/fire_smoke_detection/training/`: model-specific training entry points and shared run recording.
- `src/fire_smoke_detection/evaluation/`: common metrics and speed/resource benchmark.
- `src/fire_smoke_detection/inference/`: selected-model video/webcam inference.
- `src/fire_smoke_detection/notifications/`: Telegram and WhatsApp provider adapters, with credentials external to Git.
- `notebooks/`: focused benchmark and evaluation notebooks that call shared Python modules.
- `experiments/`: run registry and result tables.
- `deployment/`: final application entry point and setup documentation.
- `docs/`: project plan, D-Fire provenance/source note, experiment protocol, and progress log.

Remove the old dataset specification and annotation-guideline documents because this project uses the source dataset as provided and is not creating a new annotation standard. Keep dataset-source provenance because it supports citation and rights review. Do not commit datasets, weights, credentials, or generated video.

## 9. Research and engineering integrity

- Treat upstream dataset counts, model claims, and reference-system metrics as source-reported until independently verified.
- Never use Flare Guard's reported metrics as a direct D-Fire comparison.
- Never invent results or claim generalization from one dataset.
- Record failed and incomplete runs.
- Review licenses for the source data, model implementations, checkpoints, and notification SDKs before redistribution.
- Keep secrets, recipient details, and private camera streams out of GitHub.

## 10. Current status and immediate next work

Phases 1 and 2 are complete. The Kaggle dataset slug, user-confirmed version 1, mounted path, declared split paths, and model matrix are recorded in configuration. The user confirmed all image/label split directories exist, sampled declared class IDs across train/val/test, and verified that Ultralytics accepts the generated runtime YAML. Kaggle reports Ultralytics 8.4.251 and a Tesla T4; all 46 configured checkpoint names match the local 8.4.251 asset registry and the YOLOv6 config exists. The prepared v1 view retains all 21,527 images, removes 18 degenerate annotation rows, clips 8 oversized boxes, and passes annotation/path validation with 371 documented edge warnings. Its first YOLO/RT-DETR parity attempt skipped 5 images due a directory-symlink/read-only path issue and is not accepted. Phase 3 remains active pending the corrected v2 preparation and loader-parity check. Phase 4 preparation has started at the user's request; model training starts after all 3,099 validation images load through both adapters with matching boxes. No local dataset download or training has occurred.
