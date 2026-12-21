# Experiment Protocol (Draft)

## Current status

No experiments have been run. The following is a protocol template derived from the project plan; it is not a validated training recipe.

## Controls to record

- Frozen dataset version and split manifest.
- Model family, variant, package version, and initialization weights.
- Full training/evaluation configuration and random seed.
- Python, PyTorch, Ultralytics, CUDA, and driver versions where available.
- Hardware, GPU memory, run duration, and output locations.
- Checkpoint selection rule and all validation metrics.

## Comparison requirements

- Use the same frozen dataset and evaluation protocol for all compared models.
- Document unavoidable differences in model training mechanisms.
- Report precision, recall, F1, mAP@0.5, mAP@0.5:0.95, and class-specific metrics.
- Consider inference speed and computational requirements alongside detection quality.
- Do not select a final model using mAP alone.
- Keep the final test split untouched during model selection.
- Preserve each run in a unique output directory and add it to the experiment registry.

Threshold selection, repetitions, and exact checkpoint-selection rules must be finalized before baseline training.
