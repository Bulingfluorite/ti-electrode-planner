# Full planning workflow

The full workflow turns baseline GA results into an individualized
high-density electrode plan and evaluates it against a matched baseline. It is
implemented by the staged orchestrator `experiment-v4` and by the individual
commands that the orchestrator calls.

The workflow has six conceptual stages:

1. **Baseline and prior data** — raw 75-electrode, 4 mA baseline GA results
   (8 seeds) provide the high-scoring population for prior extraction.
2. **Per-target hot zones and occupancy patterns** — align subject electrode
   positions, cluster the baseline top-5% support electrodes per target, and
   derive allowed count-only zone patterns.
3. **Zone-aware dense electrodes** — place new target electrodes near the
   inferred zones, add matched distal controls, and validate spacing, quotas and
   zone coverage.
4. **Leadfield preparation** — run SimNIBS for the expanded electrode set and
   assemble extended feature files (volume-only mode is supported).
5. **Constrained GA and Stage 2** — run the pattern-constrained first-stage GA
   and adaptive current refinement under the AAL3v1 evaluation backend.
6. **Control arm, paired analysis and audits** — run the matched baseline arm,
   compare paired cases, and write occupancy, feasibility and dense-usage audits.

## Prerequisites

- A Python ≥ 3.9 virtual environment with the package and optional
  dependencies installed; see the Installation section of the
  [README](../README.md) for `venv`/`conda` setup and the validated Python
  3.11 environment. Install only the extras for the stages you run:
  - `pip install -e ".[planning]"` for prior/dense generation
  - `pip install -e ".[optimization]"` for GA and convergence analysis
- A workspace initialized with `ti-planner init` and a completed `config.json`.
- Precomputed subject inputs described in [`data-formats.md`](data-formats.md):
  `voxel_gm.h5`, `*_aal3v1.npz`, `features.npz`, `skin.stl`, and a configured
  SimNIBS Python environment.
- SimNIBS 4.6 in its own separate environment for `prep-leadfield`; set
  `paths.simnibs_python` in `config.json` to that interpreter.

All examples below assume an initialized workspace `{ws}` and use
`python -m ti_planner`; after `pip install -e .` the shorter `ti-planner`
entry point is equivalent.

## Option A — staged orchestrator

`experiment-v4` supports `--dry-run`, `--resume`, worker pools, subject/target
filters and per-phase execution.

```bash
# Inspect the complete command plan without executing it
python -m ti_planner experiment-v4 --workspace {ws} --phase all --dry-run

# Optionally reuse raw baseline inputs from an existing workspace
python -m ti_planner experiment-v4 --workspace {ws} --phase reuse-baselines \
  --reuse-prior-dir {old_ws}/prior/ga --reuse-control-dir {old_ws}/control/ga

# Run the stages in order
python -m ti_planner experiment-v4 --workspace {ws} --phase prior --resume
python -m ti_planner experiment-v4 --workspace {ws} --phase infer-zones --resume
python -m ti_planner experiment-v4 --workspace {ws} --phase infer-patterns --resume
python -m ti_planner experiment-v4 --workspace {ws} --phase dense --resume
python -m ti_planner experiment-v4 --workspace {ws} --phase leadfield --resume --cpus 16 --leadfield-mode volume
python -m ti_planner experiment-v4 --workspace {ws} --phase control --resume
python -m ti_planner experiment-v4 --workspace {ws} --phase experimental --resume
python -m ti_planner experiment-v4 --workspace {ws} --phase analyze
python -m ti_planner experiment-v4 --workspace {ws} --phase compare-v3 --v3-workspace {old_ws}
```

Phase reference:

| Phase | Purpose |
|---|---|
| `prior` | Baseline 4 mA GA cases (75 original electrodes, unconstrained). |
| `infer-zones` | Per-target zone inference from baseline top-5% individuals. |
| `infer-patterns` | Zone-occupancy pattern inference with fallback rules. |
| `dense` | Per-subject zone-aware dense electrode generation. |
| `leadfield` | SimNIBS leadfield preparation for the expanded electrode set (`--leadfield-mode all` or `volume`). |
| `control` | Matched 75-electrode comparator arm (4 mA reuses the prior with AAL3v1 evaluation; 8 mA is run with the same protocol). |
| `experimental` | Full arm: 75 original + target dense electrodes, zone-pattern constrained GA, adaptive Stage 2, 4/8 mA. |
| `analyze` | Paired evaluation, protocol summary and feasibility/dense audits. |
| `compare-v3` | Optional read-only comparison against an existing earlier workspace; writes a separate comparison directory. |
| `all` | Runs prior → infer-zones → infer-patterns → dense → leadfield → control → experimental → analyze. |

Useful orchestrator options:

- `--sids`, `--targets`, `--doses 4,8`, `--seeds 8`, `--workers N`
- `--leadfield-mode volume` for volume-only leadfields when the AAL3v1 backend
  is used
- `--prior-dir`, `--control-dir`, `--patterns-v4` to override inferred-input
  locations
- `--resume` / `--no-resume` to skip complete cases
- `--dry-run` to print commands without running them

## Option B — manual stage-by-stage commands

### 1. Prior inference

```bash
# Infer per-target zones (Procrustes alignment + weighted KMeans)
python -m ti_planner infer-prior --workspace {ws} --config {ws}/config.json \
  --phase zones --prior-dir {ws}/prior/ga --out-dir {ws}/prior

# Infer allowed occupancy patterns from the inferred zones
python -m ti_planner infer-prior --workspace {ws} --config {ws}/config.json \
  --phase patterns --zones {ws}/prior/zones_v4.json \
  --prior-dir {ws}/prior/ga --out-dir {ws}/prior
```

Zones are inferred independently per target: two zones for superficial targets
(`M1_L`, `DLPFC_L`, `SMA_L`) and four for deep targets (`rHC_deep`,
`lHC_deep`, `rAmyg_deep`). Occupancy patterns encode how many of the four
electrodes may fall in each zone (for example `31` or `22` for shallow targets;
`1111` or `2101` for deep targets). The constraint is count-only: electrode slot
order is unrestricted.

### 2. Dense electrode generation

```bash
python -m ti_planner generate-dense --workspace {ws} --sid {sid} \
  --zones {ws}/prior/zones_v4_subject/{sid}.json \
  --patterns {ws}/prior/patterns_v4.json \
  --dense-total-per-target 12 --d-min 15 --r-band 30 --margin 5 \
  --out-dir {ws}/dense/{sid}
```

The generator creates target dense electrodes near the zone anchors and a
matching set of control dense electrodes, while checking minimum center
distance, per-zone capacity, quota shortfalls and target/control balance. It
writes `ALL_<sid>_dense_config.json` with schema `ti_planner.dense.v4`.

### 3. Leadfield preparation

```bash
python -m ti_planner prep-leadfield --workspace {ws} --sid {sid} \
  --dense-config {ws}/dense/{sid}/ALL_{sid}_dense_config.json \
  --out-dir {ws}/leadfield/{sid} --mode all --cpus 16

# Volume-only alternative (skips surface leadfield)
python -m ti_planner prep-leadfield --workspace {ws} --sid {sid} \
  --dense-config {ws}/dense/{sid}/ALL_{sid}_dense_config.json \
  --out-dir {ws}/leadfield/{sid} --mode volume --cpus 16
```

`--mode all` runs SimNIBS surface and volume solves and assembles extended
HDF5 snapshots. `--mode volume` runs the volume solve and writes the volume
feature file needed by AAL3v1 evaluation. Add `--dry-run` to print the SimNIBS
commands without running them.

### 4. Constrained GA + adaptive Stage 2

```bash
python -m ti_planner run-ga --workspace {ws} --sid {sid} --target M1_L --itotal 4 \
  --dense-config {ws}/dense/{sid}/ALL_{sid}_dense_config.json \
  --pool target_dense --pattern prior_v4 --patterns-v4 {ws}/prior/patterns_v4.json \
  --eval-bed aal3v1 --stage1-grid ga21 --stage2-adaptive \
  --seeds 8 --gens 26 --rounds 1 --no-convergence \
  --out-dir {ws}/experimental/ga/{sid}/M1_L/4mA/prior_v4
```

Notes:

- `--pattern any` with `--pool original --region none` gives the unconstrained
  75-electrode baseline.
- `--pattern prior_v4` requires either `--patterns-v4 <patterns_v4.json>` or an
  explicit `--allowed-zone-patterns "31,40"` / `"1111,2101"` list.
- `--stage2-adaptive` enables the stepped current-refinement loop; without it,
  the fixed Stage 2 grid is used.
- `--eval-bed aal3v1` evaluates voxel-level `E_ROI`, `coverage` and `V_off` on
  AAL3v1 labels.

### 5. Convergence and saturation analysis

```bash
python -m ti_planner converge --workspace {ws} --sid {sid} --target M1_L --itotal 4 \
  --dense-config {ws}/dense/{sid}/ALL_{sid}_dense_config.json \
  --leadfield-dir {ws}/leadfield/{sid} \
  --ga-dir {ws}/experimental/ga/{sid}/M1_L/4mA/prior_v4 \
  --top-k 5 --out-dir {ws}/convergence/{sid}_M1_L_4mA

# History-only generation saturation (no torch needed)
python -m ti_planner converge --workspace {ws} --sid {sid} --target M1_L \
  --ga-dir {ws}/experimental/ga/{sid}/M1_L/4mA/prior_v4 --no-step-curve \
  --out-dir {ws}/convergence/{sid}_M1_L_4mA
```

`converge` reports generation saturation and current-step saturation and writes
`convergence.json` including a recommended early-stop target. `saturation`
performs a multi-total-current plateau analysis (see
[`outputs-and-audit.md`](outputs-and-audit.md)).

To reuse an early-stop target from a convergence file:

```bash
python -m ti_planner run-ga --workspace {ws} --sid {sid} --target M1_L --itotal 4 \
  --dense-config {ws}/dense/{sid}/ALL_{sid}_dense_config.json \
  --leadfield-dir {ws}/leadfield/{sid} \
  --pool target_dense --pattern prior_v4 --patterns-v4 {ws}/prior/patterns_v4.json \
  --eval-bed aal3v1 --stage1-grid ga21 --stage2-adaptive \
  --early-stop-from {ws}/convergence/{sid}_M1_L_4mA/convergence.json \
  --out-dir {ws}/experimental/ga/{sid}/M1_L/4mA/prior_v4_earlystop
```

### 6. Reports

```bash
python -m ti_planner report --workspace {ws} --print
```

## Related guides

- Official-style comparison and paired statistics: [`official-ga.md`](official-ga.md)
- Input contracts: [`data-formats.md`](data-formats.md)
- Output files and audits: [`outputs-and-audit.md`](outputs-and-audit.md)
