# BlitzGS Development Log

This log records local development decisions, implementation changes, and
verification results that are not part of the upstream BlitzGS release notes.
New entries should be added in reverse chronological order.

## 2026-08-14: Algorithm-Preserving Architecture Refactor

Separated training, camera sampling, renderer contracts, workload algorithms,
culling, distribution, runtime state, and configuration I/O into uniquely owned
modules. Historical algorithm iterations remain registered and executable.
Obsolete Python import paths, tuple/dictionary adapters, and mirrored global
runtime state were intentionally removed.

The training loop now lives in `training/engine.py`. Renderer preprocessing and
rendering return native fielded dataclasses. A single explicit `RuntimeContext`
owns distributed groups, device, logger, timers, iteration, and image layout.
Only `cfg_args` is written; its `Namespace(...)` representation is parsed with a
restricted AST instead of `eval()`.

Algorithm registries cover four workload strategies, two workload schedulers,
four renderers, two culling variants, two importance metrics, four gradient-sync
variants, and two redistribution variants. Fused dense and fused sparse gradient
sync flatten feature gradients per Gaussian before communication and restore the
original shapes, allowing the historical fused variants to run on the real 2D
and 3D parameter layouts.

Also repaired previously unusable execution branches:

- single-GPU rendering preprocessing now bypasses distributed collectives;
- local camera sampling initializes nearest-camera batches correctly;
- training and evaluation no longer pass a Gaussian model as `tile_size`;
- local evaluation no longer unpacks a camera list as a tuple.

Verification completed:

- 10 architecture contract tests and 7 canonical reader tests;
- Python compilation and removal-of-compatibility import checks;
- single-GPU training and two-GPU distributed training;
- two-GPU local-sampling training and two-GPU checkpoint rendering;
- both historical culling variants and all four gradient-sync variants;
- 100-iteration two-GPU baseline comparison from the first refactor pass with all
  50 logged loss batches identical, equal Gaussian counts and peak memory, and no
  performance regression (`0.0316 s/it` versus `0.0339 s/it` baseline).

CUDA rasterization is not bitwise deterministic. Repeated current-version runs
showed checkpoint variation at least as large as the baseline-to-refactor
variation, while logged losses remained identical.

## 2026-08-13: Organized 30k Flattening Results

Collected the six completed Mill-19 Building runs under
`experiments/building_30k_flattening_ablation/`. The folder uses symbolic
links to the full artifacts in `output/` so checkpoints and renders are not
duplicated. Added `README.md` for the comparison and `results.csv` for later
analysis and plotting.

All runs reached iteration 30000 and contain aggregate and per-view metrics.
Among this ablation, weight `30` starting at iteration `7000` has the best
PSNR, SSIM, and LPIPS.

## 2026-08-13: Mill-19 Building 30k Flattening Ablation

Added `scripts/ablate_mill19_building_flattening_30k.sh` for a matched first
stage screening experiment. It runs six 30k configurations sequentially:

```text
baseline  weight=0,   start=0
w10       weight=10,  start=7000
w30       weight=30,  start=7000
w100      weight=100, start=7000
w30_from0      weight=30, start=0
w30_from15000  weight=30, start=15000
```

Every run reuses the same Building training, rendering, and metric workflow
and receives a separate output label. `EXPERIMENTS` can select a comma-separated
subset when resuming or distributing the runs manually.

## 2026-08-13: Flattening Log Trigger and Baseline Naming

Changed the FlatGS diagnostic trigger to use the batch-aware
`check_update_at_this_iter()` helper with residual `1`. Training advances by
`bsz`, starting at iteration `1`, so an exact `iteration % log_interval == 0`
condition did not fire for common settings such as `bsz=4` and
`log_interval=250`.

The default run label of `scripts/train_mill19_building.sh` is now:

```text
building_100k_baseline_no_flat
```

The explicit `_baseline_no_flat` suffix distinguishes the newly trained true
baseline from `building_100k_new_retry`, which was trained with the legacy
hard-coded minimum-scale loss. An explicitly supplied `RUN_LABEL` or
`MODEL_PATH` still takes precedence.

## 2026-08-13: Mill-19 Building Flattening Experiment Script

Added a dedicated flattened-Gaussian training entry point while retaining the
original Building script as the baseline entry point.

The default experiments are:

```text
baseline: scale_loss_weight=0.0
flat:     scale_loss_weight=100.0, scale_loss_from_iter=0
```

The script roles are explicit:

```text
scripts/train_mill19_building.sh       original Gaussian baseline
scripts/train_mill19_building_flat.sh  flattened Gaussian experiment
```

The baseline defaults to `scale_loss_weight=0.0`. The flat wrapper defaults
to `scale_loss_weight=100.0` from iteration `0`; it delegates all other work
to the baseline script so the two workflows cannot drift apart.

## 2026-08-13: PGSR-Style Flattened Gaussian Prior

### Goal

Constrain the existing anisotropic 3D Gaussian primitives to become flat in
preparation for later surface-oriented geometry losses and external priors.
This stage changes only the primitive shape regularization. It does not add
normal, depth, multi-view, or prior-supervision losses.

### Design

BlitzGS and PGSR use the same effective Gaussian geometry parameters:

- center position `xyz`;
- three log-scale values;
- a rotation quaternion;
- opacity and spherical-harmonic appearance coefficients.

No new learnable primitive parameter is required. The three activated scale
values are sorted, and the smallest axis is penalized:

```text
L_flat = scale_loss_weight * (1 / N) * sum_i min(scale_i)
```

Reducing one axis turns the Gaussian ellipsoid into a thin disk. A future
surface normal can therefore be derived from the rotation axis associated
with the minimum scale, as PGSR does, without changing the PLY schema.

### Changes

#### `arguments/__init__.py`

Added the optimization parameter:

```text
--scale_loss_weight 100.0
```

The existing `--scale_loss_from_iter` controls when the constraint starts.
Setting `--scale_loss_weight 0` disables it.

#### `gaussian_renderer/loss_distribution.py`

Removed the previous minimum-scale penalty from the per-image distributed
loss loop. That implementation used a hard-coded weight of `10.0` and applied
the penalty to each image worker's redistributed visible Gaussian set. Its
effective strength consequently depended on visibility, batch composition,
image workload division, and duplicate appearances across cameras.

#### `train_internal.py`

Added `compute_flattening_loss()`. The loss is now evaluated once per training
step over the Gaussian shard owned by each rank.

The local scale sum is divided by the global Gaussian count. This gives each
sharded parameter the gradient of the global mean without gathering all scale
tensors onto one GPU.

The loss is multiplied by `bsz` before backward because the BlitzGS optimizer
path divides accumulated parameter gradients by `bsz`. This keeps the final
regularization strength independent of batch size.

Training logs now include:

```text
[FlatGS iter=...] local_loss=... local_mean_min_scale=... local_min_to_mid_ratio=...
```

These diagnostics are rank-local:

- `local_mean_min_scale` tracks the absolute thickness of local primitives;
- `local_min_to_mid_ratio` tracks anisotropy and should decrease as primitives
  become flatter;
- `local_loss` is the current rank's contribution to the globally normalized
  flattening objective.

### Recommended Initial Configuration

Apply the PGSR-compatible weight from the start:

```bash
--scale_loss_weight 100 \
--scale_loss_from_iter 0
```

If early flattening destabilizes color, position, or densification, delay the
constraint:

```bash
--scale_loss_weight 100 \
--scale_loss_from_iter 7000
```

Compare runs using RGB metrics, Gaussian count, minimum scale, and the
minimum-to-middle scale ratio. A lower scale alone is insufficient evidence
of useful flattening because all three axes could shrink together.

### Compatibility

The following components remain unchanged:

- `scene/gaussian_model.py` parameterization;
- Gaussian clone, split, and prune behavior;
- PLY and checkpoint Gaussian fields;
- CUDA rasterizers;
- Octree LOD metadata and filtering;
- distributed Gaussian ownership and redistribution;
- RGB reconstruction loss.

The default sparse optimizer updates visible Gaussians only. The flattening
loss produces gradients for the local shard, while the sparse optimizer still
applies updates according to its visibility mask. This preserves the existing
BlitzGS performance behavior.

### Verification

Completed:

- Python syntax compilation for `arguments/__init__.py`,
  `gaussian_renderer/loss_distribution.py`, and `train_internal.py`;
- `git diff --check`;
- static review of single-rank, multi-rank, batch-scaling, and empty-shard
  handling.

Not completed:

- an end-to-end CUDA training run;
- numerical comparison against PGSR;
- a flattening-weight ablation.

The system Python available during implementation did not contain PyTorch, so
runtime validation must be performed in the BlitzGS Conda environment.

### Deferred Work

Future PGSR migration stages may add, independently:

1. normal derivation from the minimum-scale rotation axis;
2. rendered normal, alpha, plane distance, and plane-depth outputs;
3. single-view depth-normal consistency;
4. multi-view geometric reprojection and photometric NCC;
5. depth, normal, mask, or confidence priors from the canonical dataset
   contract.

Those stages must not require changing the flattened primitive's core
parameter layout unless experiments demonstrate a concrete need.
