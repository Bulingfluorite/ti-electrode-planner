# Example: official-aligned GA comparison

This is the single runnable example shipped with `ti-electrode-planner`. It
compares the official-style GA arm with the `ti-planner` GA arm under a shared
objective on six AAL3v1 targets.

## Files

- `targets.json`: target ROI definitions for `M1_L`, `DLPFC_L`, `SMA_L`,
  `rHC_deep`, `lHC_deep` and `rAmyg_deep`. Add, remove or replace targets here.
- `protocol.json`: example protocol fixing 30 public head-model subject IDs,
  paired arms, seeds, objective grid, threshold and GA parameters.
- `run_trial.py`: launches one `ti-planner official-ga` process per target and
  supports `--workers`, `--resume` and `--targets` subsets.
- `analyze_trial.py`: paired statistics (bootstrap CI, Wilcoxon, paired t-test,
  subject-level wins, timing and convergence curves) written to
  `official_summary.md` and `official_summary.json`.

No subject images, leadfields or result tables are bundled. You need your own
precomputed voxel leadfields and AAL3v1 label arrays.

## Run

From the repository root:

```bash
python examples/official_ga/run_trial.py \
  --label-root /path/to/labels \
  --voxel-root /path/to/pre_deal_voxel \
  --out-root /path/to/results_root \
  --workers 3 --device cuda

python examples/official_ga/analyze_trial.py \
  --results-dir /path/to/results_root/results
```

`--label-root` must contain `<sid>_aal3v1.npz` with a `labels` array aligned to
`voxel_gm.h5` voxel order (plus `mni_coords`/`coords` only for sphere targets).
`--voxel-root` must contain `<sid>/voxel_gm.h5` with dataset
`E [n_elec, n_vox, 3]` in V/m per 1 A. See `docs/data-formats.md` for details.
