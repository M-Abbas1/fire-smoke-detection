# **Project Master Plan**

Project specification

# **General-Purpose Fire and Smoke Detection**

**Research and development project**

**Primary objective:** Develop a robust fire and smoke object detection dataset and conduct a controlled comparative evaluation of YOLO architectures.

**Development environment:** Windows + VS Code + GitHub

**Training environment:** Kaggle Notebooks + Kaggle GPU

**Dataset storage:** Kaggle Datasets

**Framework:** Python + PyTorch + Ultralytics (where compatible)

**Detection classes:** Fire, Smoke

**Final deliverables:** Curated dataset, benchmark results, trained models, research documentation and deployment-ready inference application.

## **1. Project objectives**

We will pursue six main objectives.

1. **Dataset investigation:** Examine existing fire and smoke datasets and identify their limitations.
2. **Dataset construction:** Combine suitable public datasets with additional images to create a diverse, quality-controlled dataset.
3. **Dataset quality assurance:** Perform deduplication, annotation verification, class analysis and source-disjoint splitting.
4. **YOLO benchmarking:** Train and compare selected YOLO architectures using identical data and experimental conditions.
5. **Generalization evaluation:** Evaluate the models on independent datasets and challenging environmental conditions.
6. **Deployment:** Develop an inference application using the selected model.

### **Research questions**

Our experiments should answer:

- RQ1: Which YOLO architecture provides the best fire and smoke detection performance?
- RQ2: How does detection performance vary between fire and smoke?
- RQ3: How well do different YOLO models generalize across indoor, outdoor, forest and industrial environments?
- RQ4: How effectively can models distinguish smoke and fire from visually similar phenomena?
- RQ5: What is the trade-off between detection accuracy, inference speed and computational requirements?

## **2. Overall project development phases**

1. **Phase 1 — Project initialization**

   Set up the local repository, GitHub integration, project documentation and development environment.

   Foundation
2. **Phase 2 — Existing dataset investigation**

   Download and investigate D-Fire, FASDD, FireAndSmoke, FLAME and other relevant datasets.
3. **Phase 3 — Dataset analysis**

   Inspect image quality, annotations, class distributions, duplicates and source metadata.
4. **Phase 4 — Dataset construction**

   Merge selected datasets, standardize annotations and add new images where necessary.
5. **Phase 5 — Dataset quality assurance**

   Verify bounding boxes, remove duplicates, inspect hard negatives and create leakage-resistant splits.
6. **Phase 6 — Baseline model training**

   Train an initial YOLO model on the baseline D-Fire dataset.
7. **Phase 7 — YOLO comparative experiments**

   Train selected YOLO architectures using the same curated dataset and fixed experimental configuration.
8. **Phase 8 — Model evaluation**

   Compare detection metrics, class-specific performance, scenario-wise performance and computational efficiency.
9. **Phase 9 — External validation**

   Evaluate the best models on independent datasets and unseen environmental conditions.
10. **Phase 10 — Final model and application**

    Select the best model, develop inference functionality and prepare the final research results.
11. **Phase 11 — Research documentation**

    Prepare experimental tables, visualizations, methodology and research paper.

# **3. Project architecture and repository structure**

We will maintain one central GitHub repository.

I recommend the following structure:

```

fire-smoke-detection/
│
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── pyproject.toml
│
├── configs/
│   ├── dataset.yaml
│   ├── training.yaml
│   ├── evaluation.yaml
│   └── models.yaml
│
├── docs/
│   ├── project_plan.md
│   ├── dataset_specification.md
│   ├── annotation_guidelines.md
│   ├── dataset_sources.md
│   ├── experiment_protocol.md
│   └── progress_log.md
│
├── src/
│   ├── data/
│   │   ├── inspect_dataset.py
│   │   ├── analyze_annotations.py
│   │   ├── detect_duplicates.py
│   │   ├── merge_datasets.py
│   │   ├── convert_annotations.py
│   │   ├── validate_annotations.py
│   │   └── create_splits.py
│   │
│   ├── training/
│   │   ├── train.py
│   │   ├── train_all.py
│   │   └── train_utils.py
│   │
│   ├── evaluation/
│   │   ├── evaluate.py
│   │   ├── class_metrics.py
│   │   ├── scenario_metrics.py
│   │   ├── error_analysis.py
│   │   └── benchmark_speed.py
│   │
│   ├── inference/
│   │   ├── predict.py
│   │   ├── predict_image.py
│   │   ├── predict_video.py
│   │   └── predict_webcam.py
│   │
│   └── utils/
│       ├── paths.py
│       ├── logging.py
│       ├── reproducibility.py
│       └── visualization.py
│
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_annotation_analysis.ipynb
│   ├── 03_duplicate_detection.ipynb
│   ├── 04_dataset_visualization.ipynb
│   ├── 05_dataset_quality_analysis.ipynb
│   ├── 06_baseline_training.ipynb
│   ├── 07_yolo_benchmarking.ipynb
│   ├── 08_model_evaluation.ipynb
│   └── 09_external_validation.ipynb
│
├── experiments/
│   ├── experiment_registry.csv
│   ├── benchmark_results.csv
│   └── model_comparison.csv
│
├── reports/
│   ├── figures/
│   ├── tables/
│   └── evaluation/
│
└── deployment/
    ├── app.py
    └── README.md

```

### **Important storage decision**

We will not store datasets, trained weights or large experiment outputs in GitHub.

| Resource               | Storage                                  |
| ---------------------- | ---------------------------------------- |
| Python source code     | GitHub                                   |
| Notebooks              | GitHub                                   |
| Configuration files    | GitHub                                   |
| Dataset images         | Kaggle Datasets                          |
| YOLO annotations       | Kaggle Datasets                          |
| Training checkpoints   | Kaggle working/output storage            |
| Experiment metrics     | GitHub and Kaggle outputs                |
| Final selected weights | GitHub Release or suitable model storage |
| Research figures       | GitHub                                   |

The repository should contain code and documentation, not the actual image collections.

# **4. Development environment and workflow**

Our development workflow will have three main environments.

**Environment 1: Local Windows machine**

VS Code · Python · Git · GitHub

- Write and modify code.
- Manage repository.
- Inspect documentation.
- Perform lightweight dataset analysis.
- Commit and push changes.

**Environment 2: GitHub**

Central source-code repository

- Version control.
- Track changes.
- Maintain project history.
- Store experiment configurations.
- Collaborate with Codex.

**Environment 3: Kaggle**

GPU training and experimentation

- Clone GitHub repository.
- Attach Kaggle datasets.
- Train YOLO models.
- Evaluate models.
- Save model checkpoints and results.

### **Workflow**

<img src="mermaid-diagram.png">

**Rules for this workflow:**

- GitHub is the source of truth for code.
- Kaggle is the execution environment.
- Kaggle datasets are mounted as read-only inputs.
- Training outputs should be saved to `/kaggle/working/`.
- Do not hardcode machine-specific absolute paths.
- Use configuration files and environment-aware path handling.
- Do not push Kaggle credentials, API tokens or secrets to GitHub.

# **5. Dataset development plan**

This is the most important component of the project.

## **Phase 2: Existing dataset collection**

We will initially investigate these datasets.

| Dataset         | Role                                | Priority |
| --------------- | ----------------------------------- | -------- |
| D-Fire          | Initial baseline                    | Highest  |
| FASDD           | Large-scale diversity               | High     |
| FireAndSmoke    | Environmental diversity             | High     |
| FLAME           | Aerial wildfire scenarios           | High     |
| BoWFire         | Difficult fire-like examples        | Medium   |
| ForestFireSmoke | Forest-specific scenarios           | Medium   |
| DBA-Fire        | Additional fire and smoke samples   | Medium   |
| MIVIA           | Video-based research and evaluation | Medium   |

Each dataset will be independently downloaded and investigated before merging.

### **Required dataset metadata**

Create a CSV file named `dataset_inventory.csv`.

It should contain:

| Field             | Description                                    |
| ----------------- | ---------------------------------------------- |
| dataset_id        | Unique dataset identifier                      |
| image_id          | Unique image identifier                        |
| original_filename | Original image filename                        |
| source_dataset    | Dataset of origin                              |
| source_url        | Original source                                |
| license           | Usage and redistribution license               |
| width             | Image width                                    |
| height            | Image height                                   |
| fire_boxes        | Number of fire annotations                     |
| smoke_boxes       | Number of smoke annotations                    |
| image_group       | Fire / Smoke / Both / Neither                  |
| scenario          | Indoor / Outdoor / Forest / Industrial / Other |
| source_group      | Video / Incident / Camera / Site identifier    |
| split             | Train / Validation / Test                      |

Unknown metadata must remain explicitly unknown rather than being guessed.

## **Phase 3: Dataset inspection**

We will develop automated analysis scripts for:

1. Total number of images.
2. Image resolution distribution.
3. Image format distribution.
4. Number of annotation files.
5. Fire bounding-box count.
6. Smoke bounding-box count.
7. Number of images containing both classes.
8. Number of negative images.
9. Missing or corrupted images.
10. Invalid bounding boxes.
11. Exact duplicates.
12. Near duplicates.

### **Duplicate detection**

We should implement multiple levels:

- SHA-256: Exact duplicate detection.
- Perceptual hash: Visually similar images.
- Image embeddings: Potential semantic duplicates, if needed.

Near-duplicate detection should produce candidate groups for review rather than automatically deleting every visually similar image. Different frames may show meaningful changes in fire or smoke.

## **Phase 4: Annotation standardization**

All detection annotations will use YOLO format.

```

class_id x_center y_center width height

```

All coordinates must be normalized between 0 and 1.

Our class definitions:

| Class ID | Class | Definition                  |
| -------- | ----- | --------------------------- |
| 0        | Fire  | Visible flame regions       |
| 1        | Smoke | Visible smoke plume regions |

### **Annotation rules**

- Each distinct fire or smoke object should receive an appropriate box.
- Both classes can appear in the same image.
- Multiple fire and smoke objects are allowed.
- Negative images must have empty annotation files.
- Ambiguous images should be flagged for manual review.
- Truncated objects should be annotated according to documented rules.
- Boxes should not include excessive background.
- Annotation corrections must be logged.

We should establish an annotation quality-control process before creating the final dataset.

## **Phase 5: Scenario diversity**

Every image should have scenario metadata where it can be reliably determined.

[Пожежа в Ужгороді: горіла квартира будинку  | Mukachevo.net](https://images.openai.com/static-rsc-4/lOYBO7dYphTdgJrMXy52whC-AmD5MsEZS6kExs3lDBQytyw5yFN-Y2XAHY7h-ovdW-nxdg5UeS_KjjHajawfP8TD2l9voHPiNIWmNQiKPPIVP27gO2ByZ-cj5BupAoRhhZQP0CL8huJ51H88cjpOrOeeo6ANL7wbpR_LxXOSKnI?purpose=inline)

**Indoor**

[Nhiều người khi thấy 'giặc lửa' còn cầm điện thoại livestream mà không báo tin](https://images.openai.com/static-rsc-4/_vPvCPuLg_1_IceflulHvFzEwQcciVm54HOB85qgtjxqcuFueGFRJmU_S1s3aWKvnetj29GV3QLDeNluw2Q5hwKC4nwzZMNeqmHA6Z5RN6CjJzZ7AMfnQ4h6-TbTpbTTcOV3ttLBBkzF0wRwv1iDDCnYY1SDLRqJ5C2doEFr_Fc?purpose=inline)

**Outdoor**

[Les feux de forêt canadiens semblent là pour durer](https://images.openai.com/static-rsc-4/r6IDe2w3BID1BQsy5G6ayHNKM_7kbK0CTySvXrEVA1oI7Nqrh2OUbquYUlzcX8SJuA-1RTmN-CEOF9XWff9NhUWbOdDkMWVwasIGoq89zdZO4tvIzh70pObDGqks5dBlkWkj9qcom2kna-RULBu8gtL70rbVPYol6bBHi5s7H1s?purpose=inline)

**Forest**

[Blaze erupts at Gyeonggi factory with three injured, 17 evacuated](https://images.openai.com/static-rsc-4/XQjYQVDAy_pfLkUgJYTevAeWq6UdhYp5T9qe54F9UDWgdxySqdCcCV9pOkGCub5HYQ4fwZKOiA6EGY9I0L6dN1V8_gMF7ZyEYLQGROMe0AJyW6WZvFn9eRjlYk-4BN0x8ApVbRD894z9wWEFalamkzoKCSNrY-RUJ68_jY0Uoxk?purpose=inline)

**Industrial**

[Ποια εταιρεία ανακαλεί 100.000 αυτοκίνητα για πιθανή φωτιά | Top Gear Greece](https://images.openai.com/static-rsc-4/shmUGuvXDEcHSs7XCZ4d26WmZhvVtRJQlZ1677OzO1Bg9wpcDCpPmMhYywmLV6tQLaTEB-sBET3J6Kl8WkY1jm8Nw4LWWKVX_FXQYYV_gBsQrXqR-gAvSjxXTQyqWb8xme7iow2PfoVsrnuF4a2mDCZxG8UJjatXuTklyJ767Tc?purpose=inline)

**Vehicle**

[El ingenioso sistema que evita incendios como el de Canarias: detecta y analiza el fuego en tiempo real](https://images.openai.com/static-rsc-4/60bfcsIvX5vHzUHx1swvmHG__DL8WanfDga5FQB7hPCxXALjqGUdVahMexhUeo5ZapJyYIpkAy-A_1lsVQLK0PZqieW_pODOK3WBtAx0z9Ovtz3jJPVqF8ybKgbSDGaYyyyFyNDGbRQIjdXQnO4ll5FxqFY8-D2stsjLbbI3KIU?purpose=inline)

**Distant events**

We should also account for:

- Day and night.
- Different weather conditions.
- Different camera viewpoints.
- Different object sizes.
- Dense and light smoke.
- Early-stage fires.
- Occluded objects.
- Low-quality and compressed images.

### **Difficult negative samples**

This is a particularly important part of the project.

[Blue sky with white clouds.On a clear day](https://images.openai.com/static-rsc-4/KBnRY-WaUZp3BsYpyMyD-kiqp77BlWDYu2yLN46XbTL3INuOxtpsxvmPM5GWyfVTGBSH556utyzVFZ534PL_2IfgvmHRELeRim2M7bjvjmPuPzYchp1b4N74uEUl6L1g1OnHV2Xbhu-u73p_oruOpXLO8hcfnKPoJDXgsHdpX9v7ZC7H2qvv1oudQs7tFsfV?purpose=inline)

Clouds

[Mist blankets a forest of tall evergreen trees. photo – Free Nature background Image on Unsplash](https://images.openai.com/static-rsc-4/bSx7y71jmI1CANWiCMg14YEUE5PGPPRZY0tePFGWpmzU3nY3GANoA-nAM3I96HaTb3CVjd2RYayCdddP1Y9AVLnQE0SgHlJxjvrdzJOpeLD87zUKMw4_raLzx-n2-FT5gTbRAlNYkyYHY2tLxTyr_fej_n2iBpmrIHvQSs4zUIc?purpose=inline)

Fog

[Industrial chimney, thermal power plant, pollution in the air, steam cooling tower in Graz, Styria region, Austria.](https://images.openai.com/static-rsc-4/kwermjb99y5Obk2Oasvsm7yVASI3Z5cEeQMv9RRwKNBr46b2HxykmRC7jWHC5RvnbUBz4Mr9PNfFS1AZ9vgQYHB9E0QCttZXyTBLCHKq7ePgYK8FPDovp7n6-ZAjUVJepYB8ZeyhWYc3zbDtibPgCu1mLjT5hKfOUlHwEs8E9XY9LmqkEzFNfwPHNoLbaa_c?purpose=inline)

Steam

[Когда город задыхается от строительной пыли: кто ответит за загубленное здоровье жителей Ташкента? - Новости Mail](https://images.openai.com/static-rsc-4/5GI5ZyLRztNSwblNUMCALsZk7qMCJSzTiEWXvgi5qF3vK_mcBHDoWlf6i1T1Z5pBMr9AysRGnMUrFQyRHXQVJfzWjrde8GuFqFGXTnhv420UPqdtI4wMo2RN-BRFsMkLqZmTucrGdBu-XLEn92dSp4U5dUI1Qtfj48J9_6bMNeI?purpose=inline)

Dust

[Sunset beautiful clouds sky](https://images.openai.com/static-rsc-4/uG_r2vHCickw9OFcMamvfpEOHKn3wzLvGQ7dQSEWFzUpFJ0kIqCO6U92-hNIsYi-9RaNBmZIarmelYW_PyJHf0l0aETsbOkg9BLcosNkIvxov0tRxLBrx4r_oXwzBQ3q4nwqB3JZNYqfuse1Dzh3uKBba8_L6WqlN6kFYI0GDawggcMPJ0po-Wx9jzgE3_Li?purpose=inline)

Sunlight

[Um carro dirigindo através de uma estrada nebulosa à noite foto – Imagem grátis sobre Carro na Unsplash](https://images.openai.com/static-rsc-4/uktAFluJwED_LPEP9sonLXGypG5OX3ii1hgVPx2u-SZcGIIJgqs-OcTjG1nVLqiXdxxqfUehnUNPERiLy6NwVstdiSYn9gpSdVpDiQDK4ZWIlHA0EFCC_X0qSfFRdEwZAsAP1rMKpBXv5Lyy7kxecJWUsZEseY6QjvCZReYDUdA?purpose=inline)

Light effects

These should be genuinely negative examples, without actual fire or smoke objects. If smoke is present, even in a visually confusing scene, it should be annotated as smoke.

## **Phase 6: Final dataset splitting**

We should use source-disjoint splits rather than ordinary random splitting.

Initial proposed distribution:

| Split            | Percentage |
| ---------------- | ---------- |
| Training         | 70%        |
| Validation       | 15%        |
| Internal testing | 15%        |

The split process must group related images using available video, incident, camera and site information. Where source information is unavailable, we should use conservative duplicate grouping and document the limitation.

External datasets should remain independent of the training and internal testing partitions.

### **Final dataset structure**

```

FireSmokeDataset/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
├── metadata/
│   ├── dataset_inventory.csv
│   ├── image_metadata.csv
│   ├── source_groups.csv
│   ├── duplicate_groups.csv
│   └── split_manifest.csv
│
├── dataset.yaml
└── README.md

```

We will publish a dataset version only after all quality checks pass.

# **6. YOLO model benchmarking plan**

## **Phase 7: Model selection**

We will benchmark five representative YOLO families, subject to verified release and training support in the implementation environment.

| Model family | Variants | Purpose                            |
| ------------ | -------- | ---------------------------------- |
| YOLOv8       | n, s     | Established baseline               |
| YOLOv10      | n, s     | Alternative detection architecture |
| YOLO11       | n, s     | Modern baseline                    |
| YOLO12       | n, s     | Attention-based architecture       |
| YOLO26       | n, s     | Newer-generation architecture      |

We will verify the exact package versions, checkpoint provenance and training support before implementing each experiment.

If a model cannot be trained under a comparable setup, we will document that limitation rather than silently changing its experimental conditions.

## **Phase 8: Controlled training**

Every model must use the same:

- Training dataset.
- Validation dataset.
- Image resolution.
- Batch size, where feasible.
- Number of epochs.
- Data augmentation policy.
- Optimizer and learning-rate policy, where supported.
- Early-stopping policy.
- Hardware environment.
- Evaluation thresholds.

Some architectures have different native training mechanisms. We should document unavoidable differences rather than pretending the implementations are identical.

### **Initial training configuration**

```

# configs/training.yaml

task: detect

data: /kaggle/input/fire-smoke-dataset/dataset.yaml

imgsz: 640
epochs: 100
batch: 16

patience: 20
workers: 4

optimizer: AdamW
seed: 42

deterministic: true
amp: true

save: true
plots: true
val: true

```

These are initial experimental settings, not final hyperparameters. We will adjust batch size to available GPU memory and establish a consistent policy before the final comparison.

### **Experimental repetitions**

For a more reliable benchmark, I recommend:

- Initial screening: One fixed seed per configuration.
- Final comparison: At least three random seeds for shortlisted models.
- Report mean and standard deviation.
- Keep the final test set untouched during model selection.

This avoids choosing a winner based on one potentially lucky training run.

## **Phase 9: Evaluation**

We will evaluate each model at three levels.

**A. Detection performance**

| Metric        | Purpose                        |
| ------------- | ------------------------------ |
| Precision     | Detection correctness          |
| Recall        | Object coverage                |
| F1-score      | Precision-recall balance       |
| mAP\@0.5      | Standard detection performance |
| mAP\@0.5:0.95 | Localization quality           |
| AP-Fire       | Fire detection performance     |
| AP-Smoke      | Smoke detection performance    |

**B. Environmental performance**

| Scenario            | Evaluation            |
| ------------------- | --------------------- |
| Indoor              | Precision, recall, AP |
| Outdoor             | Precision, recall, AP |
| Forest              | Precision, recall, AP |
| Industrial          | Precision, recall, AP |
| Vehicle             | Precision, recall, AP |
| Nighttime           | Precision, recall, AP |
| Difficult negatives | False positives       |

**C. Computational performance**

- Model parameters.
- FLOPs.
- Weight-file size.
- GPU inference latency.
- CPU inference latency.
- FPS.
- Peak GPU memory.
- Inference batch size.

We should distinguish model-only inference latency from end-to-end video processing speed, which also includes frame capture and preprocessing.

### **Final comparison table**

```

Model       mAP50   mAP50-95   Precision   Recall   F1
YOLOv8n      --        --          --        --      --
YOLOv8s      --        --          --        --      --
YOLOv10n     --        --          --        --      --
YOLOv10s     --        --          --        --      --
YOLO11n      --        --          --        --      --
YOLO11s      --        --          --        --      --
YOLO12n      --        --          --        --      --
YOLO12s      --        --          --        --      --
YOLO26n      --        --          --        --      --
YOLO26s      --        --          --        --      --

```

We will create a separate computational-efficiency comparison table.

# **7. External evaluation and generalization**

This phase is essential because a model can achieve excellent internal results without performing well on unfamiliar images.

We will use independent datasets, provided their licensing and annotations permit evaluation.

| External dataset | Main purpose                             |
| ---------------- | ---------------------------------------- |
| FLAME            | Aerial wildfire scenes                   |
| FASDD            | Different image sources and environments |
| FireAndSmoke     | Environmental variation                  |
| BoWFire          | Challenging fire imagery                 |

The external evaluation process:

1. Identify compatible labels.
2. Map annotations to our two detection classes.
3. Preserve the original external images.
4. Do not train on the external test samples.
5. Evaluate all shortlisted models.
6. Report class-specific results and false positives.

We should also evaluate performance under different object sizes and image conditions.

**Important:** A dataset used for training must not later be presented as an independent external test dataset.

# **8. Final model development and deployment**

After benchmarking, we will select the best model according to the research objectives.

The final inference system should support:

- Image detection.
- Video detection.
- Webcam detection.
- Confidence threshold adjustment.
- Bounding-box visualization.
- Fire and smoke class labels.
- Detection statistics.
- Optional frame-level alerts.

Proposed application architecture:

<img src="proposed-application-architecture.png">

We can initially implement this as a Python application and later create a Streamlit interface.

# **9. GitHub and Kaggle execution standards**

This section is particularly important for working with Codex.

### **Local development**

Use a local Python environment for code development and lightweight tests.

Example commands:

```
# Create project directory
mkdir fire-smoke-detection
cd fire-smoke-detection

# Initialize Git
git init

# Create GitHub connection
git remote add origin YOUR_GITHUB_REPOSITORY_URL

# Push changes
git add .
git commit -m "Initialize project structure"
git push -u origin main
```

### **Kaggle execution**

Clone the repository inside a Kaggle notebook:

```
!git clone YOUR_GITHUB_REPOSITORY_URL%cd fire-smoke-detection
```

Install dependencies:

```
!pip install -r requirements.txt
```

Check GPU availability:

```
import torchprint("CUDA available:", torch.cuda.is_available())if torch.cuda.is_available():    print("GPU:", torch.cuda.get_device_name(0))
```

Inspect mounted datasets:

```
import osfor item in os.listdir("/kaggle/input"):    print(item)
```

Run project scripts:

```
!python src/data/inspect_dataset.py
```

Training results should be saved under:

```
/kaggle/working/
```

We should not assume Kaggle output directories persist automatically. Important artifacts must be saved as notebook outputs or versioned Kaggle Datasets before the session ends.

### **Experiment tracking**

Every training run must record:

- Experiment ID.
- Model architecture and variant.
- Dataset version.
- Training configuration.
- Random seed.
- Package versions.
- GPU type.
- Best checkpoint.
- Validation metrics.
- Training duration.

We should use a CSV experiment registry initially. We can add MLflow or another experiment-tracking platform later if necessary.

# **10. Project milestones and completion criteria**

| Milestone | Deliverable        | Completion condition                      |
| --------- | ------------------ | ----------------------------------------- |
| M1        | GitHub repository  | Structure and environment ready           |
| M2        | Dataset inventory  | Existing sources documented               |
| M3        | Dataset inspection | Image and annotation reports              |
| M4        | Baseline dataset   | D-Fire standardized                       |
| M5        | Curated dataset    | Cleaning and merging complete             |
| M6        | Dataset QA         | Quality checks and source-disjoint splits |
| M7        | Baseline model     | Initial YOLO experiment complete          |
| M8        | YOLO benchmark     | Selected models trained                   |
| M9        | Model evaluation   | Full comparison tables                    |
| M10       | External testing   | Generalization results                    |
| M11       | Final application  | Image/video/webcam inference              |
| M12       | Research report    | Reproducible methodology and results      |

# **11. Instructions for Codex**

The following is the operating protocol I want Codex to follow throughout development.

# Codex Development Instructions

You are the development assistant for the General-Purpose Fire and Smoke Detection project.

## Development approach

1. Follow the master project plan and repository structure.
2. Work phase by phase and task by task.
3. Do not implement the entire project in one step.
4. Before writing code for a phase, explain the objective and proposed implementation.
5. Implement only the current requested task.
6. Write clean, modular, reusable and documented Python code.
7. Prefer simple implementations over unnecessary abstractions.
8. Keep all project code compatible with the local Windows environment and Kaggle notebooks.
9. Use configuration files for paths, model settings, training parameters and experiment settings.
10. Never hardcode Kaggle-specific paths throughout the codebase.

## Dataset requirements

1. Do not modify original source datasets.
2. Maintain original dataset provenance.
3. Preserve source URLs and licensing information.
4. Validate all bounding-box annotations.
5. Use normalized YOLO annotation format.
6. Detect exact and near duplicates.
7. Do not automatically remove potentially useful images without reviewing duplicate groups.
8. Keep empty annotation files for valid negative images.
9. Create source-disjoint train, validation and test splits wherever source information permits.
10. Maintain a dataset version and split manifest.
11. Never include external test images in training.

## Training requirements

1. Train YOLO architectures using the same frozen dataset version.
2. Use reproducible random seeds.
3. Record all training configurations.
4. Save training metrics, checkpoints and plots.
5. Record hardware and software versions.
6. Do not overwrite previous experiment results.
7. Maintain an experiment registry.
8. Report class-specific detection metrics.
9. Use the same evaluation protocol for all models.
10. Do not select the final model using mAP alone.

## Kaggle requirements

1. GitHub is the source-code repository.
2. Kaggle is the GPU execution environment.
3. Kaggle Datasets store input images and annotations.
4. Store training outputs under /kaggle/working/.
5. Avoid committing datasets, checkpoints and large output files to GitHub.
6. Use Kaggle-compatible paths and configuration.
7. Check GPU availability and memory before training.
8. Make notebooks reproducible and executable from a clean Kaggle session.

## Coding standards

- Use pathlib for file paths.
- Use type hints where useful.
- Add docstrings to important functions.
- Include useful error messages.
- Avoid unnecessary dependencies.
- Add basic tests for important data-processing functions.
- Keep notebooks focused on individual experimental stages.
- Do not duplicate implementation logic between notebooks and Python modules.
- Update documentation when changing project specifications.

## Working protocol

For every task:

1. Explain what we are implementing.
2. Identify the files that need to be created or modified.
3. Implement the requested functionality.
4. Explain how to run it locally or on Kaggle.
5. Provide expected outputs.
6. Provide validation and testing instructions.
7. Report any limitations or unresolved issues.
8. Update the project progress documentation.

Do not proceed to the next phase until the current phase has been tested and its completion criteria have been satisfied.

## Research integrity

- Never fabricate experimental results.
- Never claim that a dataset is novel without a literature comparison.
- Never invent dataset counts, licenses or annotation specifications.
- Clearly distinguish verified information from assumptions.
- Report unsuccessful experiments and limitations.
- Preserve the final test set until model selection is complete.

The immediate task is Phase 1: initialize the local project structure, create the required documentation and configuration templates, and prepare the repository for GitHub.

Do not download datasets or begin model training during Phase 1.

# **12. Immediate execution roadmap**

We will not start everything simultaneously. I recommend the following order:

**Project progress tracker**

0/5 completed

**Phase 1 — Local project initialization**

Create repository, folders, documentation templates, Git configuration and Python environment.

**Phase 2 — Dataset source investigation**

Verify D-Fire, FASDD, FireAndSmoke and FLAME specifications, access and licenses.

**Phase 3 — D-Fire baseline inspection**

Build the first inspection notebook and generate image, annotation and duplicate reports.

**Phase 4 — Dataset curation**

Standardize annotations, merge sources, validate labels and establish the frozen dataset.

**Phase 5 onward — Training and research**

Train, benchmark, evaluate and deploy the selected YOLO architectures.

## **My final recommendations**

There are four decisions I want us to maintain throughout this project:

1. **Do not rush dataset size.** Dataset quality, diversity and reliable annotations matter more than reaching 35,000 images.
2. **Do not mix external testing with training.** We need independent evaluation to establish generalization.
3. **Do not change training conditions between YOLO models without documenting the changes.** Fair comparisons are essential.
4. **Do not build the deployment application before completing model evaluation.** First establish which model is worth deploying.

**Our immediate starting point is Phase 1: create the local project repository and prepare it for GitHub.** Once that is pushed, we will move to Kaggle integration and then dataset investigation.

This structure will let you work with Codex incrementally while keeping the research, code, data and experiments organized throughout the project.