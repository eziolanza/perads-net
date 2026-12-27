# Changelog

## v1.0.0 (2026-12-27)

Frozen version, developed internally as v0.5.0.

Added
- Candidate verifier (`verifier.py`, `candidates.py`, `verifier_model.py`): each
  embolus proposed by the segmentation network is judged by a frozen ensemble
  (five 3D networks and five gradient-boosting models).
- `pe_score` (0-1, one per examination), `pe_positive` (threshold 0.541, chosen
  on development data only) and the list of `candidates` in `result.json`;
  `pe_score` and `pe_positive` also in the CSV.
- `scikit-learn` is required; the verifier weights are a separate download.

Changed
- The PE-RADS grade uses verified emboli only. The 70 mm3 minimum volume is gone.

Unchanged
- Embolus segmentation model (v0.3.0 model bundle), arterial levels (v0.4.0),
  150 mm3 floor for grade 4, RV/LV method.

Held-out results, v0.4.0 -> v1.0.0 (models and threshold frozen beforehand)

| | RSNA (161 PE, 1354 no PE) | Institutional (414 PE, 190 no PE) |
|---|---|---|
| AUC | 0.842 -> 0.867 | 0.965 -> 0.977 |
| AUC difference (95% CI) | +0.025 (0.013, 0.036) | +0.012 (0.005, 0.020) |
| Sensitivity | 64.0% -> 71.4% | 93.2% -> 94.9% |
| Specificity | 89.4% -> 91.0% | 88.9% -> 91.1% |

Known limitations
- Small emboli are often missed: among PE examinations with a predicted embolus
  volume below 70 mm3 (including none), 14 of 58 (RSNA) and 10 of 28
  (institutional) were called positive. A negative result does not exclude PE.
- Agreement of the exact PE-RADS grade with radiologist consensus did not
  improve (75 of 105, versus 76 of 105 with v0.4.0).
- `pe_score` ranks examinations by suspicion; it is not a calibrated probability.
- Both test sets come from the same sources as the development data; there is no
  independent external validation.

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
