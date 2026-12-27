# PERADS.net

End-to-end PE-RADS classification pipeline for one contrast-enhanced chest
CT NIfTI, **raw and uncropped**. It segments the pulmonary arterial tree,
heart chambers and lung lobes with TotalSegmentator; crops and runs an
artery-prior-conditioned nnU-Net ensemble for embolus segmentation;
classifies PE-RADS with a named-artery anatomical-level method (main pulmonary
trunk / right or left PA / lobar / segmental / subsegmental, per lung
lobe); computes the RV/LV ratio with a four-chamber method; and writes one
CSV row per case.

**Versions.** The paper on the initial evaluation of the pipeline used
[`v0.3.0`](https://github.com/eziolanza/perads-net/tree/v0.3.0). The later
study on clinical outcomes used
[`v1.0.0`](https://github.com/eziolanza/perads-net/tree/v1.0.0), the current
version, which adds a verifier of candidate emboli and an examination score,
on top of the arterial levels introduced in v0.4.0; see
[CHANGELOG.md](CHANGELOG.md). To reproduce a paper, check out its version,
for example `git checkout v0.3.0`.

## Method summary

1. **TotalSegmentator x2 or x3, all on the same raw CT** (`lung_vessels`,
   `total -rs <5 lobe names>`, and — unless `--skip-rvlv` is passed —
   `heartchambers_highres`, which requires a free TotalSegmentator license;
   see [RV/LV ratio (optional)](#rvlv-ratio-optional) below). Running every
   task on the *same* uncropped input means the arteries, heart-chamber and
   lobe masks are all natively co-registered with each other and the CT —
   no resampling step between them.
2. **Crop once**, only for the nnU-Net input (CT + dilated artery prior),
   over the union of the lung airway/artery/vein masks.
3. **5-fold nnU-Net inference** on the small crop.
4. **Align** the small embolus prediction back into the full-resolution
   arteries grid (pure-translation offset recovered from the NIfTI
   affines).
5. **Verifier** (`verifier.py`, new in v1.0.0): every candidate embolus is
   judged by a frozen ensemble. It gives an examination score (`pe_score`,
   0-1; positive from 0.541) and keeps only the verified emboli for grading.
   The score is not a calibrated probability.
6. **Named-artery classification** (`artery_levels.py`, since v0.4.0): a
   centreline tree over all arterial components, then anatomical rules: main
   arteries end at the first upper-lobe branch (PE-RADS v2026), interlobar and
   lobar arteries, segmental arteries up to their first true division,
   subsegmental beyond. Grading uses verified emboli only, with no minimum
   volume; 150 mm³ floor for grade 4 (not applied when the only verified
   emboli are central), most proximal class holding ≥1%
   of the embolus volume. No TotalSegmentator license is needed up to here.
7. **RV/LV ratio** (optional, skipped with `--skip-rvlv`), four-chamber
   method, on the full-resolution CT and heart-chamber masks.
8. Per case: `result.json`, `structure_labelmap.nii.gz`, and one row
   appended to a CSV (`case_id, pe_score, pe_positive, perads_grade, anatomic_level,
   most_proximal_structures, embolic_voxels, bcv_mm3,
   classification_reason, rv_lv_ratio, rv_diameter_mm, lv_diameter_mm,
   num_branches, duration_sec,
   pipeline_version`). With `--skip-rvlv`, the three `rv_lv_*`
   fields are empty.

## Installation

```bash
git clone git@github.com:eziolanza/perads-net.git
cd perads-net
pip install -r requirements.txt
```

An NVIDIA GPU with CUDA is required, together with `TotalSegmentator` and
`nnUNetv2_predict_from_modelfolder` available on the system.

Download the trained model bundle from this repository's GitHub Releases
page (v1.0.0 uses the same segmentation model as v0.3.0), and the verifier
weights, to be extracted in the repository root:

```bash
wget https://github.com/eziolanza/perads-net/releases/download/v0.3.0/PERADS.net-model-v0.3.0.tar.zst
tar --use-compress-program=unzstd -xf PERADS.net-model-v0.3.0.tar.zst
wget https://github.com/eziolanza/perads-net/releases/download/v1.0.0/PERADS.net-verifier-v1.0.0.tar.gz
tar -xzf PERADS.net-verifier-v1.0.0.tar.gz
```

The first archive extracts an `nnUNetTrainer__nnUNetPlans__3d_fullres/` folder
(`dataset.json`, `plans.json`, `fold_0` .. `fold_4`). Point the pipeline
at it with `--model /path/to/that/folder` or:

```bash
export PERADS_NET_MODEL=/path/to/nnUNetTrainer__nnUNetPlans__3d_fullres
```

## RV/LV ratio (optional)

The RV/LV step needs TotalSegmentator's `heartchambers_highres` task, which
is **not** covered by TotalSegmentator's default license-free tasks — it
requires requesting a free license from the TotalSegmentator authors
(see licensing instructions in the
[TotalSegmentator repository](https://github.com/wasserth/TotalSegmentator)).
Without that license, `heartchambers_highres` will fail.

**PE-RADS grading does not need it.** If you only want the PE-RADS grade
and anatomic site (no RV/LV ratio), pass `--skip-rvlv`: this skips
`heartchambers_highres` entirely, so no TotalSegmentator license is
required at all.

```bash
# PE-RADS grade only, no TotalSegmentator license needed
python3 perads_net_pipeline.py \
  --input /absolute/path/to/raw_ct.nii.gz \
  --output /absolute/path/to/output_case \
  --device cuda --skip-rvlv
```

## Usage

Single case, full pipeline (PE-RADS grade + RV/LV ratio; requires the
`heartchambers_highres` license above):

```bash
python3 perads_net_pipeline.py \
  --input /absolute/path/to/raw_ct.nii.gz \
  --output /absolute/path/to/output_case \
  --device cuda
```

Single case, PE-RADS grade only (no RV/LV, no TotalSegmentator license
needed — see [RV/LV ratio (optional)](#rvlv-ratio-optional)):

```bash
python3 perads_net_pipeline.py \
  --input /absolute/path/to/raw_ct.nii.gz \
  --output /absolute/path/to/output_case \
  --device cuda --skip-rvlv
```

Batch (manifest CSV with a `ct_path` column, or a directory to scan);
add `--skip-rvlv` here too for grade-only batch runs:

```bash
python3 batch_perads_net_pipeline.py \
  --manifest cases.csv \
  --output-root /absolute/path/to/batch_output \
  --workers 4 --device cuda
```

Both re-use per-case TotalSegmentator/nnU-Net outputs already on disk
(idempotent), so a re-run after a crash or an `--overwrite` pass only
resumes the missing steps.

## Disclaimer

This is a research pipeline. It has not been validated for clinical use
and requires expert visual review of every case. Small emboli are often
missed: a negative result does not exclude pulmonary embolism. Do not use it to guide
patient management.

## License

CC BY-NC 4.0 — see [LICENSE](LICENSE). Non-commercial use with
attribution.

## Citation

If you use this pipeline, please cite the accompanying publication
(citation to be added on acceptance).
