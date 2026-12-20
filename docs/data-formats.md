# Data formats and workspace contracts

This page describes the files consumed and produced by `ti-planner`. No subject
images, leadfields or study results are bundled with the repository.

## Workspace

Create a workspace with:

```bash
ti-planner init ti_workspace
```

`init` creates `config.json` and these subdirectories:

```text
ti_workspace/
├── config.json
├── configs/
├── dense/
├── ga/
├── leadfield/
├── logs/
├── reports/
└── saturation/
```

`config.json` contains default paths, subjects, targets, GA parameters, penalty
rules and convergence settings. The most important path keys are:

| Key | Meaning |
|---|---|
| `paths.dataset_root` | Root containing per-subject SimNIBS head models (`<sid>/m2m_<sid>/skin.stl`) |
| `paths.features_root` | Root containing per-subject `features.npz` electrode geometry |
| `paths.voxel_root` | Root containing `<sid>/voxel_gm.h5` volume leadfields |
| `paths.label_root` | Root containing `<sid>_aal3v1.npz` labels |
| `paths.snapshot_root` | Preprocessed surface/voxel snapshots used by the legacy evaluator |
| `paths.simnibs_python` | Python interpreter inside the SimNIBS environment |
| `paths.task_root` | Optional base directory expanded into other `{task_root}` paths |

`config.json` is merged over built-in defaults at load time, and `{task_root}`
placeholders are expanded in all `paths` values. Use `--config <path>` on CLI
commands to override `{workspace}/config.json`.

## Volume leadfield: `<voxel_root>/<sid>/voxel_gm.h5`

The official-style evaluation backend reads:

| Field | Type / shape | Meaning |
|---|---|---|
| `E` (required dataset) | float32/float64 `[n_elec, n_vox, 3]` | Electric field in V/m per 1 A injected current. Row order is electrode index `0..n_elec-1`. For the standard 75-electrode set, `n_elec = 75`. |
| `coords` (optional dataset) | float `[n_vox, 3]` | Voxel coordinates in subject space (mm) for `coord_sphere` targets. |
| attr `electrode_names` (optional) | string array | Electrode order for traceability. |

Voxel order must match the label file exactly.

Surface/voxel snapshots built by `prep-leadfield` are written as
`ext_surface.h5` and `ext_voxel.h5` under the leadfield output directory. They
retain the original 75 columns and append dense electrodes, recording
`dense_eids`, `dense_zone_ids` and `electrode_names`.

## Label / ROI file: `<sid>_aal3v1.npz`

| Key | Required for | Shape | Meaning |
|---|---|---|---|
| `labels` (or custom `labels_key`) | All `official-ga` / `target-check` runs | int `[n_vox]` | AAL3v1 label per voxel. `0` means no AAL label and is excluded from the denominator. |
| `mni_coords` | `mni_sphere` targets | float `[n_vox, 3]` | MNI coordinates (mm) per voxel. |
| `coords` | `coord_sphere` targets when not in the HDF5 | float `[n_vox, 3]` | Subject-space coordinates (mm) per voxel. |

Voxel order must be identical to `voxel_gm.h5`'s `E` voxel dimension.

## Target specification (`ti_planner.targets.v1`)

Targets are described in JSON. See
[`examples/official_ga/targets.json`](../examples/official_ga/targets.json) for
the six-target example.

```json
{
  "schema": "ti_planner.targets.v1",
  "defaults": {
    "labels_pattern": "{label_root}/{sid}_aal3v1.npz",
    "voxel_pattern": "{voxel_root}/{sid}/voxel_gm.h5",
    "labels_key": "labels"
  },
  "subjects": ["559053", "..."],
  "targets": [
    {"name": "rHC_deep", "kind": "aal", "labels": [42]},
    {"name": "bilateral_hc", "kind": "aal", "labels": [41, 42], "exclude_labels": [41, 42]},
    {"name": "custom_mask", "kind": "voxel_mask",
     "mask_file": "{label_root}/masks/{sid}.npz", "mask_key": "mask",
     "exclude_labels": "overlap"},
    {"name": "mni_sphere_example", "kind": "mni_sphere",
     "center_mni": [27.0, -22.0, -16.0], "radius_mm": 5.0, "exclude_labels": [42]},
    {"name": "local_sphere_example", "kind": "coord_sphere",
     "center": [-56.447, 26.812, 44.659], "radius_mm": 5.0,
     "exclude_labels": "overlap"}
  ]
}
```

Supported `kind` values:

- `aal`: ROI is the union of voxels whose label is in `labels` (or `label`).
- `voxel_mask`: ROI comes from an external per-subject boolean mask. `.npz`
  files use `mask_key` (default `mask`, falling back to `roi_mask`/`is_roi`);
  `.npy` files contain a boolean/0-1 vector of length `n_vox`.
- `mni_sphere`: `||mni_coords - center_mni||_2 <= radius_mm`.
- `coord_sphere`: `||coords - center||_2 <= radius_mm`.

Rules:

- Each target `name` must be unique. Any number of targets may be added.
- `defaults` fields can be overridden per target. `{sid}`, `{label_root}` and
  `{voxel_root}` placeholders are substituted at load time.
- `exclude_labels` controls which AAL labels are removed from the non-ROI
  denominator. For `aal` targets the default is the target's own labels. For
  `voxel_mask` and sphere targets the default is `"overlap"` (all AAL labels
  overlapping the ROI mask). An explicit integer list is also accepted.
- JSON files may contain a UTF-8 BOM (`utf-8-sig` is used when loading).

## Prior baseline inputs for the full workflow

The zone/pattern inference stage consumes baseline GA population files, one per
case:

```text
{prior_dir}/{sid}/{target}/4mA/any/stage1_population.csv
{prior_dir}/{sid}/{target}/4mA/any/stage1_history.csv
{prior_dir}/{sid}/{target}/4mA/any/stage1_best.csv
{prior_dir}/{sid}/{target}/4mA/any/stage1_meta.json
```

The baseline uses 8 random seeds over the original 75 electrodes. Population
CSVs must include electrode positions (`e0..e3` or `elec4`), scores and per-seed
metadata written by `run-ga`. Use `experiment-v4 --phase reuse-baselines` to
copy raw baseline files from an existing workspace into the new workspace, or
generate them with the baseline/control phases.

## Dense-electrode inputs

`generate-dense` reads:

- inferred per-subject zones: `{ws}/prior/zones_v4_subject/<sid>.json`
- allowed occupancy patterns: `{ws}/prior/patterns_v4.json`
- electrode geometry features: `<features_root>/<sid>/features.npz`
- scalp surface mesh: `<dataset_root>/<sid>/m2m_<sid>/skin.stl`

It writes `{ws}/dense/<sid>/ALL_<sid>_dense_config.json` plus per-subject
coordinate/config artifacts. The dense configuration includes zone assignments
for the original electrodes, per-zone anchors, target and control dense IDs,
quotas, capacity checks and geometry assertions.

## Outputs

See [`outputs-and-audit.md`](outputs-and-audit.md) for the GA, convergence,
workflow-summary and audit file reference.
