# Annotation Guidelines (Draft)

These initial rules are based on the project plan and require refinement during dataset investigation and pilot review.

1. Annotate visible flame regions as class `0` (`fire`) and visible smoke plumes as class `1` (`smoke`).
2. An image may contain both classes and multiple objects of either class.
3. Store derived labels in normalized YOLO format: `class_id x_center y_center width height`.
4. Coordinates and dimensions must be finite and normalized to `[0, 1]`; width and height must be positive, and boxes must remain within the image.
5. Preserve an empty annotation file for a reviewed negative image.
6. Flag ambiguous or partially obscured cases for review; do not silently guess.
7. Do not alter original source annotations. Record any mapping or correction in derived data provenance.
8. Review proposed near-duplicate exclusions manually; visually similar frames may contain meaningful changes.

Before annotation work begins, document object boundary conventions, truncation handling, smoke segmentation/box policy, and reviewer disagreement resolution using representative examples. These decisions are not yet established.
