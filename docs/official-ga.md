# Official-style GA benchmark and paired statistics

`ti-planner` includes an evaluation path aligned with the official Stoupis GA
formulation (`ratio × 10000`, target threshold/penalty and a 21-point current
grid) that works on arbitrary target ROIs. It is independent of the
zone-occupancy planning workflow and only needs a volume leadfield and label
file for each subject.

## Inputs

- Target JSON (`ti_planner.targets.v1`) — see
  [`data-formats.md`](data-formats.md) and
  [`examples/official_ga/targets.json`](../examples/official_ga/targets.json).
- Volume leadfields: `<voxel_root>/<sid>/voxel_gm.h5` with dataset
  `E [n_elec, n_vox, 3]` in V/m per 1 A.
- Labels: `<label_root>/<sid>_aal3v1.npz` with `labels [n_vox]` aligned to the
  leadfield voxel order; `mni_coords` / `coords` are needed only for sphere
  targets.

Verify the inputs before launching runs:

```bash
python -m ti_planner target-check \
  --targets examples/official_ga/targets.json \
  --sids 559053 --label-root /path/to/labels --voxel-root /path/to/pre_deal_voxel
```

`target-check` reports ROI voxel counts and excluded AAL labels for each
target/subject pair.

## How the objective is computed

For a candidate ordered four-electrode montage `(e0, e1, e2, e3)` and current
split `(I1, I2)` in mA with fixed total current `S = I1 + I2`:

1. Compute pair field differences per 1 A:
   `p1 = E[e0] - E[e1]`, `p2 = E[e2] - E[e3]`.
2. Scale to V/m: `F1 = (I1 × 1e-3) p1`, `F2 = (I2 × 1e-3) p2`.
3. Compute the Grossman max-TI envelope voxel-wise from `F1`, `F2`. The formula
   matches SimNIBS `get_maxTI` / `modulation_envelope`.
4. For the target ROI `R`:
   - `roi_mean = mean(TI_v for v in R)`;
   - for each non-zero AAL label not excluded, compute `region_mean(l)`;
   - `nonroi_sum = sum(region_mean(l) for l not excluded)`;
   - `ratio = roi_mean / max(nonroi_sum, 1e-12)`;
   - `fitness = ratio × 10000`.

The current grid defaults to `S = 2 mA`, `I1` from `0.5` to `1.5 mA` in
`0.05 mA` steps (`21` points). A current split passes the threshold if
`max(TI_ROI) >= 0.2 V/m`.

- If at least one split passes: `raw = max(fitness)` over passing splits.
- If none passes:
  `penalty = 100 × (0.2 - mean(max_TI_ROI))^2 + 1000`,
  `raw = min(fitness) - penalty`.
- Official objective (minimized): `official_objective = -round(raw, 2)`;
  `best_fitness = round(raw, 2)` is reported alongside.
- Duplicate electrodes (`n_unique != 4`) receive a large penalty:
  `100 × (n_unique - 4)^2 + 10000`.

The same evaluator also records the planning metrics at the selected current:

- `E_ROI`: mean TI envelope in the ROI (equal to `roi_mean`).
- `coverage`: fraction of ROI voxels with `TI >= 0.2 V/m`.
- `V_off`: fraction of all grey-matter voxels outside the ROI with
  `TI >= 0.2 V/m` (denominator is total GM voxel count).

The official fitness measures a region-level ratio of target mean to the sum of
other AAL region means; it is not an absolute field strength or a spatial
coverage measure. `V_off` is reported separately.

## Two GA arms

`official-ga` can run one or both arms under the same evaluator, target spec,
current grid and seed schedule:

- `official`: a row-by-row port of the `geneticalgorithm 1.0.2` elite GA
  (`pop=100`, `max_num_iteration=25` -> 26 population generations,
  `mutation_probability=0.4`, `elit_ratio=0.01`, `crossover_probability=0.5`,
  `parents_portion=0.1`, uniform crossover, bounds `0..n_elec-1`).
- `tool`: the `ti-planner` GA operators (`pop=100`, `gens=26`,
  `mutation=0.4`, `elite=0.05`, `crossover=0.5`, `parents=0.2`, deduplicating
  repair, unconstrained pattern). With default `--gens 25`, both arms evaluate
  26 population generations: the official arm runs 25 offspring rounds after
  initialization, while the tool arm is launched with `gens + 1` population
  generations.

Seed formula:

```text
seed = seed_base + 1000 * sid_index + 17 * seed_index
```

`sid_index` follows the order passed to `--sids`; `seed_base` defaults to
`20261218`.

## Commands

```bash
# Validate targets
python -m ti_planner target-check \
  --targets examples/official_ga/targets.json \
  --sids 559053 --label-root /path/to/labels --voxel-root /path/to/pre_deal_voxel

# Run paired arms for one target
python -m ti_planner official-ga \
  --targets examples/official_ga/targets.json --target rHC_deep \
  --sids 559053,102311 --seeds 8 --gens 25 --pop 100 \
  --label-root /path/to/labels --voxel-root /path/to/pre_deal_voxel \
  --out-dir results/rHC_deep --arms official,tool --device cuda

# Summarize paired statistics across targets
python -m ti_planner official-analyze \
  --results-dir results --targets examples/official_ga/targets.json \
  --sids 559053,102311 --seeds 8 --out-dir results/summary

# Or run the full single example (6 targets x 30 subject IDs x 8 seeds)
python examples/official_ga/run_trial.py \
  --label-root /path/to/labels --voxel-root /path/to/pre_deal_voxel \
  --out-root /path/to/results_root --workers 3 --device cuda
python examples/official_ga/analyze_trial.py \
  --results-dir /path/to/results_root/results
```

`official-ga` supports `--resume`, configurable `--total-current-mA`,
`--i-lo-mA`, `--i-step-mA`, `--threshold`, and CPU execution via `--device cpu`.
Runtime cache/effort fields (`n_requested`, `n_computed_montages`,
`n_cache_hits`, `n_duplicates`, `n_eval_calls`) are recorded for each run.

## Paired statistics

`official-analyze` pairs runs by `(target, subject, seed_index)` and computes
`Δ = tool_fitness - official_fitness`. It writes:

- `official_summary.json` — structured per-target, macro and subject-level
  statistics, including paired differences, 95% bootstrap confidence intervals,
  Wilcoxon signed-rank tests, paired t-tests, Cohen's d, win/tie/loss counts
  and the planning metrics `E_ROI`, `coverage`, `V_off`.
- `official_summary.md` — human-readable tables.
- `paired_runs.csv` — per-run paired records.
- `group_summary_per_subject.csv` — subject-level summaries.
- `convergence_curve_mean.csv` — mean best fitness per generation and target.

Bootstrap resampling is controlled by `--n-boot` (default 5000) and
`--boot-seed` (default 20261218).
