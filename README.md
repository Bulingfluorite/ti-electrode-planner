# ti-electrode-planner

**Individualized high-density electrode planning for temporal interference (TI) brain stimulation.**

Publication date: 20 December 2026 · License: MIT · Python ≥ 3.9 · Personal optimization tool — not a medical device

ti-electrode-planner is an open-source command-line optimization tool for planning four-electrode transcranial temporal interference stimulation (tTIS). It combines hot-zone prior extraction, individualized dense-electrode placement, leadfield preparation, zone-constrained genetic-algorithm search, adaptive current refinement and reproducible evaluation in a single package.

## Optimization problem and objective

tTIS applies two pairs of high-frequency currents whose difference-frequency envelope is modulated in the brain. A plan consists of an ordered four-electrode montage (e0, e1, e2, e3), its pairing into two channels (e0, e1) and (e2, e3), and the current split (I1, I2) with fixed total current I1 + I2 = I_total (4 mA or 8 mA in the reference workflow).

Given a precomputed volume leadfield E[e, v, :] in V/m per 1 A, candidate plans are scored voxel-wise:

```text
p1(v) = E[e0, v] - E[e1, v]
p2(v) = E[e2, v] - E[e3, v]
F1(v) = (I1 * 1e-3) * p1(v)
F2(v) = (I2 * 1e-3) * p2(v)
TI(v) = max-TI envelope(F1(v), F2(v))
```

TI(v) is the Grossman max-TI envelope (matching SimNIBS get_maxTI / modulation_envelope). Evaluation uses the full AAL3v1 2 mm grey-matter voxel grid of the subject. For an ROI R:

- E_ROI = mean(TI(v) for v in R), the mean target envelope.
- coverage = fraction of v in R with TI(v) >= 0.2 V/m; reported only, not part of the objective.
- V_off = fraction of all grey-matter voxels outside R with TI(v) >= 0.2 V/m; the denominator is the total grey-matter voxel count.
- The optimized objective is

```text
J = E_ROI - lambda * max(0, V_off - epsilon)
```

| Total current | epsilon | lambda |
|---:|---:|---:|
| 4 mA | 0.1 | 100 |
| 8 mA | 0.3 | 30 |

The objective rewards target-field strength and penalizes off-target spread only after V_off exceeds epsilon. All evaluations are batched on NumPy/PyTorch (CUDA when available); a precomputed volume leadfield makes repeated GA fitness evaluations fast.

## Hot-zone prior and dense electrode layout

The planning workflow first learns where high-scoring electrodes concentrate, then expands the candidate layout around those regions:

1. **Baseline prior data.** Run the unconstrained 75-electrode, 4 mA, 8-seed GA and take the top 5% of the final-generation population for each seed (5 individuals per seed, 40 individuals per subject-target pair).
2. **Per-target hot zones.** Align electrode coordinates across subjects with a non-reflecting Procrustes similarity transform to reference subject 559053, pool the aligned top-5% electrode coordinates per target, and run frequency-weighted KMeans independently per target: K = 2 zones for superficial targets (M1_L, DLPFC_L, SMA_L) and K = 4 zones for deep targets (rHC_deep, lHC_deep, rAmyg_deep). Zones are ordered by prior mass and deep zones are never shared across targets.
3. **Zone-occupancy patterns.** Map each top-5% individual to a count vector of its four electrodes over the target's zones (2-digit code for shallow targets, 4-digit code for deep targets; code sum is 4). Candidate patterns must occur in at least 4 of the 8 seeds, satisfy zone pool capacity, and for deep targets occupy at least 3 zones. Candidates are ranked by seed count, individual frequency and code; patterns are accumulated until they cover at least 80% of top-5% individuals (at most 6, at least 1). If none qualify, a fallback selects the most frequent feasible observed pattern and records the fallback flag and reason. The resulting set is a count-only hard constraint shared by the 4 mA and 8 mA experimental runs.
4. **Individualized dense electrodes.** New electrodes are generated near zone anchor electrodes inside a 30 mm surface band with a 5 mm margin, while keeping a global minimum center distance of 15 mm from every original electrode and every other dense electrode. The default budget is Q = 12 target dense electrodes per target: deep targets split the budget across their four zones (3 per zone under the Q = 12 cap); shallow targets use a compact-hotspot split with a geometry-adaptive main-zone count, 1–2 secondary-zone electrodes, and 70% secondary-hotspot / 30% background sampling for remaining original background electrodes. Target dense electrodes enter the experimental pool; matched control dense electrodes are kept only for metadata and audit. A case's experimental pool is the 75 original electrodes plus that target's dense electrodes.
5. **Leadfield preparation.** SimNIBS (volume-only mode) solves the expanded electrode set once per subject for the union of target and control dense electrodes. The original 75 leadfield columns stay unchanged and dense columns are appended with recorded electrode IDs, names and geometry metadata; all subsequent GA and Stage 2 runs reuse this volume leadfield.

## Genetic algorithm (Stage 1)

Stage 1 is an elitist genetic algorithm over electrode montages using a fixed population size of 100 for 26 generations (initial population plus 25 offspring generations) per random seed, with 8 seeds per case and one outer round. Early stopping and adaptive generation counts are disabled.

### Individual representation and fitness

- Each individual is an ordered four-electrode montage (e0, e1, e2, e3) sampled without replacement from the active candidate pool.
- For every individual, all 21 Stage-1 current splits are scanned and the split maximizing J is used as its fitness; the selected (I1, I2) is stored with that individual. Crossover and mutation operate on the four electrode alleles, and the current split is re-selected by the grid scan each generation.
- Stage-1 current grid (ga21, fixed total current):
  - 4 mA: I1 = 1.0 .. 3.0 mA in 0.1 mA steps (21 points), I2 = 4.0 - I1.
  - 8 mA: I1 = 2.0 .. 6.0 mA in 0.2 mA steps (21 points), I2 = 8.0 - I1.
- Pair currents are bounded below by 0.5 mA.
- Each seed uses an independent numpy.random.default_rng stream with the deterministic schedule seed = 20261218 + 1000 * case_idx + 17 * seed_index, where case_idx = ((sid_idx * 6 + target_idx) * 2 + dose_idx) and dose_idx is 0 for 4 mA and 1 for 8 mA; both arms use the same seed sequence.

### Operators and parameters

| Parameter | Value |
|---|---:|
| Population size | 100 |
| Generations | 26 (initial + 25 offspring generations) |
| Outer rounds | 1 |
| Mutation probability (individual) | 0.4 |
| Per-gene mutation probability (inside a mutated individual) | 0.12 |
| Elite fraction | 0.05 (5 individuals) |
| Uniform crossover probability | 0.5 |
| Parent fraction | 0.2 (top 20 individuals) |
| Stage-1 current grid | ga21 (21 points) |
| Seeds per case | 8 |
| Early stop / auto generations | disabled |

Each generation:

1. Rank the current population by J descending.
2. Copy the top 5 individuals unchanged into the next population (elitism).
3. Fill the remaining slots by selecting two parents uniformly from the top 20 and applying uniform crossover with probability 0.5 (each of the four electrode slots independently takes the allele from either parent); otherwise copy one parent.
4. With probability 0.4, mutate the offspring: each of the four electrode alleles is independently replaced with probability 0.12.
5. Repair the offspring, evaluate all 100 individuals over the 21 current splits, and record generation-best metrics and history.

### Initialization and repair

- **Unconstrained control / baseline arm** (75 original electrodes, no zone constraint): each initial individual is four distinct electrodes sampled uniformly without replacement from the 75 original electrodes. Duplicates or invalid alleles after crossover/mutation are replaced by random unused electrodes.
- **Experimental arm** (75 original + target dense electrodes, zone-pattern constrained): each initial individual chooses one allowed zone-occupancy pattern uniformly at random, samples the required count of distinct electrodes uniformly without replacement from each zone pool, and shuffles the four slots. Slot order is unrestricted; only the per-zone counts are constrained.
- On every experimental-arm generation, the repair operator enforces the count-only occupancy constraint after reproduction:
  1. If the individual has four distinct valid electrodes and its zone count vector is already in the allowed pattern set, keep it unchanged.
  2. Otherwise choose an allowed pattern that preserves the maximum number of existing alleles (closest occupancy vector; ties broken uniformly at random), keep those retained alleles in their slots, and fill missing slots without replacement from the required zone pools.
  3. If a missing zone has no candidates left, resample the whole individual according to the chosen pattern.
  4. On shallow secondary zones, gap filling uses the configured 70% secondary-hotspot / 30% background draw when enabled.
- Each generation record stores zone_pattern, zone_occupancy, zone_ids, n_dense_used and related fields for feasibility auditing.

The unconstrained 75-electrode baseline is the control arm (4 mA reuses the prior baseline; 8 mA runs the same Stage-1 protocol). The experimental arm adds the target dense electrodes and zone-occupancy constraint, then proceeds to Stage 2.

## Adaptive current refinement (Stage 2)

Stage 2 runs only for the experimental arm, after Stage 1:

1. Take the deduplicated candidate montages from the final Stage-1 population (slot order within pairs and pair order are canonicalized; the two electrode pairs themselves remain distinct).
2. Iterate through the current-step ladder (coarse to fine):
   0.2, 0.1, 0.05, 0.025, 0.02, 0.01, 0.005, 0.0025, 0.002, 0.001 mA.
3. For each step, build the current split grid over [0.5 mA, I_total - 0.5 mA] with that step and evaluate every candidate montage on every current split in one batched scan.
4. Track M_raw = max E_ROI at the current step and the running maximum across steps. Starting from the second step, compute the relative gain of the running maximum; when the gain is below the saturation tolerance of 1.5%, stop refinement at that step, mark the case as saturated, and record the converged step. If no step triggers the stop down to 0.001 mA, record that the minimum step was reached.
5. On the stopped step's candidate-by-current grid, choose each montage's best current split by the full objective J (including the V_off penalty), then choose the best montage by J. E_ROI is used only for the saturation stop rule; final selection uses J.

In the reference validation, 355 of 360 experimental cases stopped at 0.1 mA, 5 stopped at 0.05 mA, all 360 reached saturation, and none reached the 0.001 mA minimum step; Stage 2 averaged about 0.31 s per experimental case.

## End-to-end workflow

The staged workflow (experiment-v4) chains the stages and writes a protocol snapshot, per-case logs and paired audits:

1. prior — 4 mA unconstrained 75-electrode baseline GA (8 seeds).
2. infer-zones and infer-patterns — per-target hot zones and allowed occupancy patterns.
3. dense — per-subject zone-aware dense electrode configuration and capacity checks.
4. leadfield — SimNIBS volume (or surface+volume) leadfield preparation and extended feature assembly.
5. control — matched 75-electrode comparator arm (8 mA; 4 mA reuses prior).
6. experimental — zone-pattern-constrained Stage 1 GA + adaptive Stage 2 current refinement at 4/8 mA.
7. analyze — paired case comparison, effect summaries and feasibility/occupancy/dense-usage audits.

## What is included

| Capability | Main modules | CLI entry points |
|---|---|---|
| Per-target electrode zones and occupancy-pattern inference | planning/prior.py, planning/patterns.py | infer-prior |
| Zone-aware dense electrode generation | planning/dense.py | generate-dense |
| SimNIBS surface/volume leadfield preparation and feature assembly | leadfield/ | prep-leadfield |
| Pattern-constrained GA + adaptive Stage 2 current refinement | optimization/ga.py | run-ga |
| Fixed-current convergence and multi-current saturation | optimization/convergence.py, optimization/saturation.py | converge, saturation |
| Staged workflow orchestration, resume and paired analysis | workflows/experiment.py | experiment-v4 |
| Official-style objective, paired GA comparison and target validation | benchmark/ | target-check, official-ga, official-analyze |

## Official-style GA comparison path

ti-planner also includes an independent Stoupis-aligned benchmark path (official-ga / official-analyze) for comparing the ti-planner GA with an official-style elite GA under a shared objective:

- Both arms use the same volume leadfield, target ROI, current grid (total current 2 mA, I1 = 0.5 .. 1.5 mA in 0.05 mA steps, 21 splits), threshold (0.2 V/m), seeds and ratio * 10000 objective (roi_mean / sum of non-excluded AAL region means * 10000, with threshold/penalty and duplicate-electrode penalty).
- official arm: geneticalgorithm 1.0.2-style elite GA (pop = 100, max_num_iteration = 25 giving 26 population generations, mutation 0.4, elit_ratio = 0.01, crossover 0.5, parents_portion = 0.1, uniform crossover, bounds 0 .. n_elec - 1).
- tool arm: ti-planner GA (pop = 100, 26 population generations, mutation 0.4, elite 0.05, crossover 0.5, parents 0.2, deduplicating repair, unconstrained pattern).
- official-analyze pairs runs by (target, subject, seed) and reports paired differences, subject-level bootstrap confidence intervals, Wilcoxon/paired t-tests, Cohen's d, win/tie/loss and convergence curves.

See [docs/official-ga.md](docs/official-ga.md) for the full objective, penalty rules and command examples.

## Validation snapshot

The workflow was validated with 30 subject head models, 6 targets (3 superficial and 3 deep), 2 current doses (4 and 8 mA) and 8 random seeds, giving 360 paired cases. The complete planning workflow was compared with a 75-electrode, single-stage GA baseline:

| Voxel-level endpoint | 75-electrode GA | Full workflow | Ratio | Relative change | Direction |
|---|---:|---:|---:|---:|---|
| Mean target TI envelope E_ROI (V/m) | 0.4502 | 0.4900 | 1.0885 | +8.9% | improved |
| Target coverage (TI >= 0.2 V/m) | 0.9211 | 0.9378 | 1.0182 | +1.8% | improved |
| Off-target stimulated voxel fraction V_off | 0.1928 | 0.1952 | 1.0127 | +1.3% | **worse** |

Per-target mean metric values (60 paired cases per target: 30 subjects × 2 doses, each averaged over 8 seeds) are:

| Target | Depth | E_ROI GA (V/m) | E_ROI workflow (V/m) | coverage GA | coverage workflow | V_off GA | V_off workflow |
|---|---|---:|---:|---:|---:|---:|---:|
| M1_L | superficial | 0.5927 | 0.6778 | 0.9843 | 0.9898 | 0.1924 | 0.1955 |
| DLPFC_L | superficial | 0.6632 | 0.7036 | 0.9757 | 0.9852 | 0.1933 | 0.1963 |
| SMA_L | superficial | 0.4280 | 0.5002 | 0.9625 | 0.9751 | 0.1931 | 0.1962 |
| rHC_deep | deep | 0.3067 | 0.3147 | 0.8263 | 0.8518 | 0.1937 | 0.1956 |
| lHC_deep | deep | 0.2893 | 0.2964 | 0.7904 | 0.8309 | 0.1930 | 0.1949 |
| rAmyg_deep | deep | 0.4210 | 0.4474 | 0.9874 | 0.9942 | 0.1910 | 0.1928 |

For E_ROI and coverage, higher values are better; for V_off, higher values are worse.

All 360 paired cases were complete and all 288,000 Stage-1 population rows passed the feasibility audits with zero violations. Interpret these numbers with their boundaries:

- Gains were smaller for the deep hippocampal targets (+2.5% to +2.6% in E_ROI) than for superficial targets (+6.1% to +16.9%).
- The comparison is a whole-workflow comparison and does not attribute gains to individual components.
- V_off increased slightly: the workflow improves target-field strength and coverage but does not improve off-target confinement.
- All endpoints are voxel-level envelope estimates, not measurements of neural activation or clinical outcomes.

## Installation

Python 3.9 or newer is required. The base package uses only the standard library;
optional dependencies are loaded by the commands that need them.

### Environment setup

Use an isolated Python virtual environment for ti-planner rather than
installing into the system interpreter. Either venv or conda works.

**Option A — venv (standard library):**

```bash
python -m venv .venv
source .venv/bin/activate            # Linux/macOS
# .venv\Scripts\Activate.ps1         # Windows PowerShell
# .venv\Scripts\activate.bat         # Windows cmd
python -m pip install --upgrade pip
```

**Option B — conda:**

```bash
conda create -n ti-planner python=3.11 -y
conda activate ti-planner
python -m pip install --upgrade pip
```

Then clone the repository and install the package in editable mode together
with the optional dependencies for the commands you plan to run:

```bash
git clone https://github.com/Bulingfluorite/ti-electrode-planner.git ti-electrode-planner
cd ti-electrode-planner
pip install -e .
```

Optional dependency groups:

```bash
pip install -e ".[planning]"     # numpy, scipy, scikit-learn
pip install -e ".[optimization]" # numpy, torch, h5py
pip install -e ".[benchmark]"    # numpy, scipy, torch, h5py
pip install -e ".[leadfield]"    # numpy, scipy, h5py (SimNIBS is external)
pip install -e ".[all]"          # everything above except SimNIBS
```

The full workflow and official-GA benchmark were validated on Linux with
Python 3.11.8 and the following package versions:
numpy 1.26.4, scipy 1.13.0, scikit-learn 1.4.2, torch 2.2.2+cu121
(CUDA available), h5py 3.11.0. CPU execution is supported by passing
--device cpu to run-ga, official-ga, converge and saturation.

SimNIBS 4.6 must be installed separately in its own environment for
prep-leadfield; set its Python path in the workspace config.json
(paths.simnibs_python). Do not install SimNIBS into the same environment as
ti-planner.

## Quick start

```bash
# 1. Check the CLI and run the test suite
ti-planner --help
python -m unittest discover -s tests -v

# 2. Inspect available electrode distribution patterns
ti-planner patterns
```

No subject images, leadfields, workspace outputs or result tables are bundled.
To run an evaluation you need precomputed voxel leadfields and aligned AAL3v1
label arrays:

```text
<label_root>/<sid>_aal3v1.npz     # labels [n_vox], optional mni_coords/coords
<voxel_root>/<sid>/voxel_gm.h5    # E [n_elec, n_vox, 3], V/m per 1 A
```

The repository ships one runnable reference example:

```bash
python examples/official_ga/run_trial.py \
  --label-root /path/to/labels \
  --voxel-root /path/to/pre_deal_voxel \
  --out-root /path/to/results_root \
  --workers 3 --device cuda

python examples/official_ga/analyze_trial.py \
  --results-dir /path/to/results_root/results
```

For a quick single-target sanity check:

```bash
ti-planner target-check \
  --targets examples/official_ga/targets.json \
  --sids <SID> --label-root <label_root> --voxel-root <voxel_root>
```

For the full prior → dense electrodes → leadfield → constrained GA → paired
analysis workflow, see [docs/workflow.md](docs/workflow.md). The data contracts
and output reference are in [docs/](docs/).

## Repository layout

```text
ti-electrode-planner/
├── README.md
├── LICENSE
├── pyproject.toml
├── docs/
│   ├── workflow.md
│   ├── official-ga.md
│   ├── data-formats.md
│   └── outputs-and-audit.md
├── examples/
│   └── official_ga/            # single runnable example
├── src/
│   └── ti_planner/
│       ├── cli.py
│       ├── core/               # config, I/O, target specs, traces
│       ├── planning/           # priors, occupancy patterns, dense electrodes
│       ├── leadfield/          # SimNIBS preparation and features
│       ├── optimization/       # GA, convergence, saturation
│       ├── benchmark/          # official-style objective and paired stats
│       └── workflows/          # staged workflow and reports
└── tests/                      # unit and integration tests
```

## Documentation

- [docs/workflow.md](docs/workflow.md) — end-to-end workflow, phases and commands
- [docs/official-ga.md](docs/official-ga.md) — official-style objective, target
  specs and paired statistics
- [docs/data-formats.md](docs/data-formats.md) — leadfield, label and target
  input contracts
- [docs/outputs-and-audit.md](docs/outputs-and-audit.md) — output files,
  convergence analysis, traces and audit records

## Scope and limitations

- This is a personal optimization tool, not a medical device. Do not use it for
  diagnosis, treatment or clinical decision-making.
- Outputs are voxel-level envelope estimates from an isotropic, quasi-static head
  model; they are not measurements of neural activation or clinical outcomes.
- Results depend on head-model quality, electrode placement accuracy, leadfield
  settings, target definitions and solver configuration.
- You are responsible for data-use permissions and any hardware or safety
  constraints.
- The repository contains code, documentation and one reference protocol only; it
  does not distribute subject imaging, leadfields, fitted models or raw result
  tables.

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgements

I sincerely thank Associate Professor Mengting Liu (Sun Yat-sen University) for
guidance on this project, and Assistant Professor Mengye Lyu (Shenzhen
Technology University) for providing equipment support.
