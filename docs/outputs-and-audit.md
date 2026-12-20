# Outputs, convergence analysis and audit records

All output directories are created by the CLI; nothing is uploaded or modified
outside the paths you pass.

## GA case directory

A single `run-ga` case (`--out-dir`) writes:

```text
<out_dir>/
├── optimization_trace.csv        # event trace: initial, per-generation, stage and timing rows
├── case_summary.json             # rounds, generations, best round, timing and convergence summary
├── convergence.json              # fixed-current generation + current-step saturation and early-stop target
├── convergence_generation_curve.csv
├── convergence_step_curve.csv
├── stage1_population.csv         # last-generation population with metrics per seed
├── stage1_history.csv            # best score per generation and seed
├── stage1_best.csv
├── stage1_meta.json              # pattern, zone pools, GA settings and run metadata
├── stage2/
│   ├── stage2_config.json
│   ├── stage2_meta.json
│   ├── stage2_per_montage.csv    # best current split and exact metrics for each unique montage
│   ├── stage2_case_best.csv
│   └── chunks/                   # resumable Stage 2 chunks
└── round_01/ round_02/ ...       # present when multiple outer rounds are used
```

`optimization_trace.csv` has one row per recorded event (`ga_initial`,
`ga_generation`, `stage1_done`, `stage2_done`, `convergence_done`, `round_done`,
`case_done`) with columns:

```text
event_index, timestamp, event, round, generation, score, score_seed_mean,
coverage, e_roi, v_off_vox, v_off_surf, i1_mA, i2_mA, elec4,
stage_elapsed_sec, total_elapsed_sec, saturation_value, early_stop_target, note
```

`total_elapsed_sec` measures wall time from case start to the event and is also
stored in `case_summary.json`.

## Stage 2 and adaptive refinement

For each unique first-stage candidate montage, Stage 2 evaluates current
splits on a finer grid and writes the best split plus `E_ROI`, `coverage`,
`V_off` and penalty terms to `stage2/stage2_per_montage.csv`.

With `--stage2-adaptive`, the current grid is refined through the configured
step ladder (default `0.2, 0.1, 0.05, 0.025, 0.02, 0.01, 0.005, 0.0025, 0.002,
0.001 mA`). A step stops the ladder when the relative gain of the running best
`E_ROI` falls below the tolerance (default 1.5%). The final solution is chosen
on the stopped grid using the full planning score including the off-target
penalty. Stage 2 chunks under `stage2/chunks/` allow a run to resume; pass
`--no-stage2-resume` to recompute.

## Convergence and early stopping

`run-ga` runs fixed-total-current convergence analysis after Stage 2 unless
`--no-convergence` is given. `converge` can recompute it independently. It
writes `convergence.json` with:

1. **Generation saturation** — exponential plateau fit to mean best score per
   generation: `y = y0 + A * (1 - exp(-idx / tau))`; reports
   `generation_saturation_generation`, `generation_converged_generation` and
   `recommended_gens`.
2. **Current-step saturation** — rescoring of top montages across decreasing
   current steps; reports `step_saturation_value`, `saturation_step_mA` and
   `converged_step_mA`.
3. **Combined target** — `fixed_total_saturation_value` is the larger of the
   two saturation estimates; `early_stop_target = early_stop_ratio ×
   fixed_total_saturation_value`.

Pass `--early-stop-from <convergence.json>` to `run-ga` to enable per-seed
early stopping in Stage 1. Stage 2 is still evaluated on the full fine grid.

`saturation` performs a multi-total-current plateau analysis (by default 2, 4,
6, 8, 10, 12, 16 mA) and writes `saturation.json` with the fitted plateau and an
early-stop target. If the tested curve is effectively linear, the fit falls back
to the observed maximum and marks `plateau_detected=false`; widen the current
range or adjust tolerances in that case.

## Full-workflow outputs

The staged workflow (`experiment-v4`) writes under the workspace:

```text
{ws}/
├── prior/
│   ├── zones_v4.json
│   ├── zones_v4_subject/<sid>.json
│   └── patterns_v4.json
├── dense/<sid>/ALL_<sid>_dense_config.json
├── leadfield/<sid>/
│   ├── surface/...
│   ├── volume/...
│   ├── ext_surface.h5
│   └── ext_voxel.h5
├── prior/ga/... and control/ga/...       # baseline/control cases
├── experimental/ga/<sid>/<target>/<dose>mA/prior_v4/...
├── protocol_v4.json                      # configuration, run matrix and input snapshots
└── analysis/
    ├── summary.json
    ├── summary.md
    ├── paired_cases.csv
    ├── all_runs.csv
    ├── zone_occupancy_summary.csv
    ├── dense_usage_audit.csv
    └── pattern_feasibility_audit.json
```

`protocol_v4.json` captures the resolved configuration, subject/target order,
dose and seed settings, GA specification, git revision, hashes/snapshots for
zones, patterns and dense configurations, and the planned run matrix.

`analysis/summary.json` contains the overall paired results, per-target and
per-dose breakdowns, cost summaries, missing-case records and audit sections.
The CSV files provide case-level pairing, dense electrode use, zone occupancy
statistics and feasibility audits. For the phase `compare-v3`, a separate
`analysis_vs_v3/` directory is written without modifying the referenced
workspace.

## Reports and reproducibility

- `report --workspace <ws>` collects GA, Stage 2 and saturation results into a
  Markdown summary.
- Orchestrator phases write per-case `run.log` files and a phase log under
  `{ws}/logs/`.
- Use `--dry-run` before long runs to inspect the exact command list, and
  `--resume` to skip cases whose outputs are already complete.
- Keep `config.json`, `{ws}/protocol_v4.json` (when using the orchestrator) and
  the command log alongside any results you publish.

## Data hygiene

Do not commit workspace outputs, subject leadfields, label files, checkpoints
or generated result tables. The repository `.gitignore` excludes common data
and output extensions, but you should still review `git status` before every
commit.
