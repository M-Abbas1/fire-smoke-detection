# General-Purpose Fire and Smoke Detection

Research project for building a quality-controlled fire and smoke detection dataset and comparing selected YOLO models. The project plan is in [`docs/project_plan.md`](docs/project_plan.md).

## Project status

The repository is in Phase 1 (project initialization). Dataset collection, annotation processing, training, and evaluation have not started. Dataset facts and licenses will be recorded only after they are verified from their original sources.

## Repository contents

- `configs/`: local/Kaggle path, training, evaluation, and model templates.
- `docs/`: project plan, dataset and annotation specifications, source records, experiment protocol, and progress log.
- `src/`: future reusable Python modules, organized by project task.
- `notebooks/`: focused notebooks for later inspection and experiments.
- `experiments/`: registries and result table templates; no results are recorded yet.
- `reports/`: future figures, tables, and evaluation reports.
- `deployment/`: reserved for the final inference application.

Images, annotations, checkpoints, and other large artifacts should remain outside GitHub. Use Kaggle Datasets for input data and `/kaggle/working/` for Kaggle outputs, as described in the project plan.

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

## GitHub preparation

The local repository is initialized. Set the GitHub remote after creating the intended repository:

```powershell
git remote add origin <github-repository-url>
git status
```

The repository is connected to its GitHub remote. No GitHub credentials are stored in this repository. Project-owned code and documentation are licensed under MIT as stated in `LICENSE`; dataset, third-party, and model licenses remain separate.

## Phase 1 validation

Phase 1 repository checks are recorded in `docs/progress_log.md`. The local Python environment still needs to be installed and checked before executable project work begins. When implementation begins, add and run focused tests for the relevant data-processing functions.
