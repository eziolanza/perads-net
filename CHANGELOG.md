# Changelog

## v0.4.0 (2026-12-26)

Changed
- Arterial level and structure assignment is now based on explicit anatomical
  rules (`artery_levels.py`), replacing the skan branch tree:
  - all arterial components are used, not only the largest one, and nearby
    fragments are reconnected;
  - embolus voxels touching the arteries are treated as part of the vessel, so
    an occluding thrombus no longer cuts the tree;
  - main arteries end at the first upper-lobe branch (PE-RADS v2026), segmental
    arteries at their first true division.
- `result.json` and the CSV report `pipeline_version`.
- `networkx` and `skan` are no longer required.

Unchanged
- Embolus segmentation model (use the v0.3.0 model bundle), volume and overlap
  thresholds, RV/LV method.

Known limitations
- Subsegmental emboli are often graded as segmental.
- If TotalSegmentator misses the central arteries, the grade is unreliable:
  always check `structure_labelmap.nii.gz`.

## v0.3.0

Version used in the accompanying publication. Available at tag `v0.3.0`.
