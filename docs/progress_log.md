# Project Progress Log

## Phase 1 — Project initialization

**Status:** Complete.

**Completed in this task:**

- Added repository overview, setup notes, configuration templates, and Git ignore rules.
- Added draft dataset, annotation, source provenance, and experiment protocol documents.
- Added empty experiment registry templates and the planned source-code directory layout.
- Initialized a local Git repository.
- Confirmed the MIT license is present and the GitHub `origin` remote tracks `main`.
- Confirmed data and training output examples are ignored by Git.
- Inspected the dataset, training, evaluation, and model YAML templates; dataset paths and evaluation thresholds remain explicit placeholders.
- Validated the `fire_detection` Conda environment: Python 3.10.22; PyYAML 6.0.5, Pillow 12.3.0, and Ultralytics 8.4.216 import successfully; `pip check` reported no broken requirements.
- Parsed all four configuration YAML files with PyYAML and ran `git diff --check` successfully.
- Kept dataset acquisition and model training out of Phase 1.

**Validation results:**

- The expected repository directories and starter files are present.
- `git status` reports `main` tracking `origin/main`; the repository owner differs from this execution account, so Git checks used a command-scoped `safe.directory` setting without changing global Git configuration.
- `git check-ignore` confirmed that `data/` and `runs/` outputs are excluded.
- The Python environment and declared starter dependencies are available and internally consistent in the local Conda environment.
- No dataset facts, training results, or GPU/CUDA compatibility have been verified in this phase.

Phase 1 completion criteria are satisfied. Phase 2 has not started.

## Phase 2 — Existing dataset investigation

**Status:** In progress; D-Fire repository documentation reviewed, dataset not downloaded.

- Recorded repository-reported D-Fire composition, YOLO annotation claim, access links, requested citation, and rights caveat in `docs/dataset_sources.md`.
- Flagged that repository-reported source-prefix counts (17,218) and category counts (21,527) do not reconcile.
- The repository's CC0 collection statement is qualified by its README's warning that third-party images retain original provider terms. Per-image/source rights remain unresolved.
- Next investigation items: verify original provider terms and archive version/provenance; inspect split methodology only after its documentation is found.

## Scope revision — benchmark and real-time system

- The user revised scope to benchmark YOLO detection families/sizes and a DETR baseline on D-Fire, then build a real-time video/webcam detection application with Telegram and WhatsApp alerts.
- Flare Guard is recorded as a functional reference. Its README describes a separate Roboflow dataset; its reported results are not treated as D-Fire comparison results.
- The master plan, README, experiment protocol, and model configuration template now reflect this scope.
- Updated the local `fire_detection` Conda environment from Ultralytics 8.4.216 to 8.4.251. Against the 8.4.251 package asset registry, all 46 configured YOLO and RT-DETR checkpoint names are present; the YOLOv6 config also exists. This checks package support, not Kaggle's ability to download checkpoint files. RT-DETR-L/X are selected instead of original DETR because those variants are available in Ultralytics; original DETR would require another implementation/dependency.
- Removed dataset specification and annotation-guideline documents because the project will use D-Fire's annotations as provided. Source provenance remains documented. Minimal label/split compatibility checks remain part of experiment setup.
- D-Fire selection does not resolve the dataset's third-party image terms; rights and provenance questions remain open.
- Removed unrelated linked image examples from the master plan's scenario section.

## Benchmark input lock

- Selected the D-Fire repository-linked Kaggle dataset `sayedgamal99/smoke-fire-detection-yolo` as the read-only benchmark input. The user supplied its mount and `data.yaml` contents and confirmed attached dataset version 1.
- The user reports the dataset is opened in Kaggle; no local copy is planned.
- The user confirmed Kaggle dataset version 1. A third-party Kaggle metadata mirror reports version 1 and CC0, but the official Kaggle page did not expose readable metadata in this review; treat the mirror's license field as provisional. The upstream D-Fire per-image rights caveat remains unresolved.
- The supplied YAML declares `data/train/images`, `data/val/images`, and `data/test/images`, classes `0: smoke` and `1: fire`, and counts 14,122/3,099/4,306. The user confirmed all image/label split directories exist. Non-empty samples contained IDs 0 and 1 in train, ID 0 in validation (`AoF03796.txt`), and ID 0 in test (`AoF06978.txt`). Configs target a generated runtime YAML under `/kaggle/working/` to override the stale declared root `/kaggle/working/D Fire Dataset`. Semantic visual verification remains pending.
- The user confirmed the generated runtime YAML is accepted by Ultralytics and resolves to the expected train/val/test image paths and classes. The user also ran full validator version 1 in Kaggle; no training was run.
- The user confirmed the attached Kaggle dataset version is 1. Phase 2 is complete with the upstream per-image rights caveat retained. Phase 3 started: added a focused read-only validator for image/label pairing, negative-image empty labels, every YOLO annotation row, and declared split image counts. It will write `/kaggle/working/dfire-validation-v1.json`; execution against the dataset is pending because the Kaggle mount is not available in the local environment. YOLO and Ultralytics RT-DETR are planned to consume the same native YOLO labels without a conversion step, pending loader confirmation in Kaggle.
- Fixed a `.gitignore` rule that was excluding the source package's `data/` subdirectory, which explained why the editable Kaggle installation could see the package root but not `fire_smoke_detection.data`. The validator files are now visible to Git and must be included in the next repository push before rerunning the Kaggle command.
- The first Kaggle validator report counted 397 rows as errors because it rejected derived box edges outside `[0, 1]`. Review of Ultralytics 8.4.251's `verify_image_label` showed that it checks normalized YOLO components and does not reject derived edge crossing. Updated the checker to report edge crossing as warnings; the second report has 371 such warnings.
- The second Kaggle report confirms train/validation/test image counts of 14,122/3,099/4,306, one label file per image, zero missing/orphan labels, and 6,458/1,375/2,005 empty labels. Each split matches its declared image count. It reports 26 errors: 18 zero/non-positive-size rows (13 train, 1 validation, 4 test) and 8 test rows outside strict normalized `[0, 1]` bounds. It reports 26,531 accepted boxes; adding the flagged 26 rows gives 26,557 total, matching the upstream README's reported fire+smoke box total. Raw values/images for the 26 flagged rows remain to be reviewed. Phase 3 remains open pending that review and the YOLO/RT-DETR loader compatibility check.
- The user supplied the 26 raw label rows. All 18 zero-size rows are degenerate. Of the 8 out-of-range test rows, 4 have a size component above Ultralytics 8.4.251's 1.01 tolerance and would be rejected by its loader; the other 4 are within that loader tolerance but violate the strict YOLO `[0, 1]` range. Preserve the source labels; no repair or filtering has been applied. Decide handling only after targeted visual review of the affected images and boxes.
- In response to the request to start Phase 4 and handle the 26 rows, added a deterministic working-view preparer. It symlinks all source images, drops the 18 zero-area annotation rows while retaining their images, clips all 8 boxes with width/height above 1.0, and records each operation. The source mount stays read-only. Training/evaluation configs now point to the prepared YAML. Phase 4 training itself must wait for the user to run preparation, validate its output, and confirm YOLO and RT-DETR both accept the same YAML in Kaggle.
- The user supplied the preparation manifest: 21,527 images retained, 18 rows dropped, 8 rows clipped, 26,539 prepared boxes, source unchanged. The prepared-view validation report is `valid: true` with 0 errors and 371 retained edge-crossing warnings; split counts and image-label pairing remain intact. Added a YOLO/RT-DETR dataset-label parity utility for the final Phase 3 gate. Training has not started; Kaggle must run the parity utility and confirm `matching: true` before model experiments.
- The first parity run reported `matching: true` for 3,094 images, but both loaders logged the same 5 validation images as corrupt because the directory-level image symlink resolved back into `/kaggle/input`; Ultralytics also could not write its temporary repair/cache files there. Updated preparation to create per-image symlinks under writable `/kaggle/working/dfire-v1-prepared-v2` and strengthened parity checks to require all 3,099 images and paths under the prepared root. The prior loader report was not accepted as Phase 3 completion.
- The corrected Kaggle parity report passes: YOLO and RT-DETR each loaded all 3,099 validation images, parsed 3,931 boxes (1,755 smoke and 2,176 fire), used paths under the prepared root, and reported `matching: true` with zero issues. A YOLO slow-read warning was observed, but no samples were skipped. Phase 3 is complete; Phase 4 is active.
- Added `train_model.py` as a one-model-per-run Phase 4 entry point. It resolves configured checkpoint IDs, requires CUDA and the pinned Ultralytics version, creates unique output directories, records environment/metrics/checkpoints, and updates a Kaggle working-directory experiment registry. Local CLI/syntax/config checks passed.
- The user supplied the completed YOLOv8n baseline run from Kaggle. It completed 100 epochs, seed 42, 640 image size, batch 16, AdamW, on a Tesla T4. Best epoch was 100; the runner's final validation of `best.pt` reported precision 0.760897, recall 0.670361, F1 0.712766 (calculated), mAP50 0.743233, and mAP50-95 0.433174. The final row of `results.csv` has slightly different epoch metrics; the registry uses the trainer's final validation metrics for the selected checkpoint. Duration was 11,559.85 seconds; peak GPU memory was 1,878.9 MiB. The best checkpoint is 6,489,706 bytes in the downloaded run folder. Per-class AP and inference speed have not yet been measured. The test split remains unevaluated. The run is recorded in the tracked experiment CSVs, and the downloaded artifacts folder is ignored by Git.
- Added a validation-only checkpoint evaluator that records per-class metrics and inference speed without exposing the test split. It is ready to measure the YOLOv8n best checkpoint and later model runs in Kaggle; no evaluation beyond the training-time validation has been run yet.
- On 2026-12-22, the validation evaluator completed on `best.pt` using the prepared D-Fire v1 annotation view, validation split, Ultralytics 8.4.251, and a Tesla T4. It reported precision 0.762835, recall 0.670076, calculated F1 0.713453, mAP50 0.744686, and mAP50-95 0.433497. Per-class mAP50 was 0.803124 for smoke and 0.686247 for fire; per-class mAP50-95 was 0.498363 for smoke and 0.368630 for fire. Model inference time was 2.513 ms/image; preprocess plus inference plus postprocess totals 3.613 ms/image. Evaluation peak GPU memory was 549.2 MiB, distinct from the 1,878.9 MiB training peak. The run's `validation-metrics.json` holds environment and detailed metrics; comparison CSVs now reflect this evaluator result. Validation only was evaluated; the test split remains untouched.
- On the user's request, began the model-agnostic application foundation in parallel with Phase 4 experiments. Added a configurable local webcam/video preview for YOLO and RT-DETR checkpoints, with confidence/IoU thresholds, image size, and device settings. Notification providers and final selected-checkpoint integration remain pending; the application prototype has not yet been run against a local camera or video.
- The user reports that the YOLOv8n checkpoint ran successfully on a downloaded video in the local preview. This is a qualitative application smoke test only; the clip source, settings, detections, and alert behavior were not recorded, and it is not a benchmark result.
- Added optional Telegram alerts to the local video/webcam loop. Alerts use a separate confidence threshold, a per-source/per-class cooldown, annotated JPEG snapshots, a bounded background queue, and bounded retries. The bot token and chat ID are read from environment variables; Telegram remains disabled by default. Integration is implemented but not yet verified with the user's Telegram bot, chat, or network.
- Updated the training runner with `--resume <run-dir>/weights/last.pt` for interrupted experiments. It loads the checkpoint's saved optimizer and epoch state, continues in the original output directory, and updates the same registry row. Resume requires the original run folder/checkpoint and matching prepared dataset path; it rejects `best.pt` and batch/epoch overrides. The pinned Ultralytics 8.4.251 source in the local environment confirms its resume behavior. A Kaggle interruption/resume run has not yet been executed.
- Locked 46 packaged detection checkpoints across the audited YOLO and RT-DETR families, plus the YOLOv6 model YAML as a scratch-only run. RT-DETR-L and RT-DETR-X are included as DETR-family baselines.
- Local environment after update: Ultralytics 8.4.251, PyTorch 2.14.1+cpu, torchvision 0.29.2+cpu. Kaggle environment reported by user: Ultralytics 8.4.251, PyTorch 2.11.0+cu130, Tesla T4 with 14.56 GiB. All 46 model names match the local 8.4.251 asset registry; Kaggle retrieval remains unverified. No local dataset download or model training was performed.
