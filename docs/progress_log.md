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

- Selected the D-Fire repository-linked Kaggle dataset `sayedgamal99/smoke-fire-detection-yolo` as the read-only benchmark input. The user supplied its mount and `data.yaml` contents; the attached Kaggle dataset version remains pending confirmation.
- The user reports the dataset is opened in Kaggle; no local copy is planned.
- The user confirmed Kaggle dataset version 1. A third-party Kaggle metadata mirror reports version 1 and CC0, but the official Kaggle page did not expose readable metadata in this review; treat the mirror's license field as provisional. The upstream D-Fire per-image rights caveat remains unresolved.
- The supplied YAML declares `data/train/images`, `data/val/images`, and `data/test/images`, classes `0: smoke` and `1: fire`, and counts 14,122/3,099/4,306. The user confirmed all image/label split directories exist. Non-empty samples contained IDs 0 and 1 in train, ID 0 in validation (`AoF03796.txt`), and ID 0 in test (`AoF06978.txt`). Configs target a generated runtime YAML under `/kaggle/working/` to override the stale declared root `/kaggle/working/D Fire Dataset`. The Kaggle dataset version and semantic visual verification remain pending.
- The user confirmed the generated runtime YAML is accepted by Ultralytics and resolves to the expected train/val/test image paths and classes. No training was run.
- The user confirmed the attached Kaggle dataset version is 1. Phase 2 is complete with the upstream per-image rights caveat retained. Phase 3 started: added a focused read-only validator for image/label pairing, negative-image empty labels, every YOLO annotation row, and declared split image counts. It will write `/kaggle/working/dfire-validation-v1.json`; execution against the dataset is pending because the Kaggle mount is not available in the local environment. YOLO and Ultralytics RT-DETR are planned to consume the same native YOLO labels without a conversion step, pending loader confirmation in Kaggle.
- Fixed a `.gitignore` rule that was excluding the source package's `data/` subdirectory, which explained why the editable Kaggle installation could see the package root but not `fire_smoke_detection.data`. The validator files are now visible to Git and must be included in the next repository push before rerunning the Kaggle command.
- The first Kaggle validator report counted 397 rows as errors, mostly because the checker rejected derived box edges outside `[0, 1]`. Review of Ultralytics 8.4.251's `verify_image_label` showed that it checks normalized YOLO components and does not reject derived edge crossing. Updated the checker to report such rows as warnings while preserving them; non-positive box sizes remain errors. Rerun the checker after syncing this fix to get final error and warning counts.
- The same user-provided report confirms train/validation/test image counts of 14,122/3,099/4,306, one label file per image, zero missing/orphan labels, and 6,458/1,375/2,005 empty labels. Each split matches its declared image count. These pairing/count checks passed independently of the box-boundary rule.
- Locked 46 packaged detection checkpoints across the audited YOLO and RT-DETR families, plus the YOLOv6 model YAML as a scratch-only run. RT-DETR-L and RT-DETR-X are included as DETR-family baselines.
- Local environment after update: Ultralytics 8.4.251, PyTorch 2.14.1+cpu, torchvision 0.29.2+cpu. Kaggle environment reported by user: Ultralytics 8.4.251, PyTorch 2.11.0+cu130, Tesla T4 with 14.56 GiB. All 46 model names match the local 8.4.251 asset registry; Kaggle retrieval remains unverified. No local dataset download or model training was performed.
