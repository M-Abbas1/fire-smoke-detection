# Dataset Specification (Draft)

## Status

This document is a schema and policy template. No source dataset has been downloaded or inspected, and no image counts, annotation formats, or licenses are asserted.

## Target classes

| Class ID | Name | Working definition |
| --- | --- | --- |
| 0 | Fire | Visible flame regions |
| 1 | Smoke | Visible smoke plume regions |

## Dataset record fields

The future `dataset_inventory.csv` should include at least:

`dataset_id,image_id,original_filename,source_dataset,source_url,license,width,height,fire_boxes,smoke_boxes,image_group,scenario,source_group,split`

Use an explicit unknown marker for unavailable information. Do not infer licenses, provenance, or source groups. Preserve original source datasets unchanged and record transformations in derived dataset metadata.

## Annotation and split requirements

- Standardized detection labels use normalized YOLO rows: `class_id x_center y_center width height`.
- Validate class IDs, numeric values, and normalized box bounds before accepting a derived label.
- Keep an empty label file for a reviewed valid negative image.
- Review near-duplicate candidate groups before excluding any images.
- Freeze a dataset version and record its split manifest before training.
- Keep source groups disjoint between train, validation, and test when source metadata permits.
- Never use external test images for training.

Exact source-specific annotation mappings and license conditions remain pending Phase 2 investigation.
