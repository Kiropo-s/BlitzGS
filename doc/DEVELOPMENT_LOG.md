# BlitzGS Development Log

This log records local development decisions, implementation changes, and
verification results that are not part of the upstream BlitzGS release notes.
New entries should be added in reverse chronological order.

## 2026-08-15: Evaluation Protocol Finalization and Operator Manuals

Finalized the RGB/geometry evaluation contract after the distributed geometry
review. Geometry prediction now matches the current RGB evaluator by rendering
the complete Gaussian checkpoint without Octree LOD filtering and by fixing
the formal MatrixCity render resolution to `4`. This supersedes the earlier
LOD-aware geometry-render description below.

Prediction-depth cache schema v5 invalidates caches produced by the previous
LOD-aware path. Cache validation still covers camera calibration, dataset
contents, the complete checkpoint state, protocol contents, iteration, tensor
shape, and representation. Rank-zero fingerprint failures are broadcast to all
ranks, and the distributed process group is released after depth rendering so
rank-zero TSDF fusion cannot leave other ranks blocked in NCCL.

Replaced topology-dependent mesh sampling (`vertices + triangles`) with an
area-density rule:

```text
ceil(surface_area * surface_samples_per_voxel / eval_voxel_size^2)
```

The count is capped by `max_points`, and samples are generated in bounded
chunks. Prediction meshes and mesh references share the same rule; depth
references continue to use bounded streaming back-projection. The MatrixCity
protocol fixes `surface_samples_per_voxel=4.0`, records pre-voxelization sample
counts, and fingerprints this setting so results from different sampling rules
cannot be silently mixed.

Added operator documentation in:

- `doc/RGB_EVALUATION.md` for checkpoint rendering and PSNR/SSIM/LPIPS;
- `doc/GEOMETRY_EVALUATION.md` for contract-v2 references, plane-depth caches,
  TSDF fusion, surface sampling, and precision/recall/F1.

Final verification for this state includes 22 geometry unit/contract tests, 11
architecture-contract smoke tests, and 6 normal-regularization smoke tests.
Earlier validation also covered real two-rank NCCL depth reconstruction,
process-group release, rank-zero exception propagation, and CUDA finite
differences through the combined RGB/geometry renderer.

## 2026-08-15: Geometry Backward and Checkpoint Cache Correctness

Restored the PGSR geometry-gradient path in the source-built fused rasterizer.
The existing bucketized RGB backward remains unchanged; a tile-based geometry
pass now propagates gradients from rendered normal/all-map and plane-depth
outputs into per-Gaussian plane attributes, 2D means, conics, and opacity. The
plane-depth derivative matches the guarded forward equation, and saturated
alpha values do not emit derivatives through the clamp.

Geometry cache schema v4 fingerprints the complete state used by checkpoint
loading: `point_cloud.ply` and the sibling `octree_state.pt` when present.
Changing only the Octree state therefore invalidates cached prediction depths.

Verification used a forced reinstall of `diff_gaussian_rasterization_f` from
the current source. Geometry-only CUDA losses produced finite, nonzero
gradients both for rasterizer intermediates and, through the real fused
preprocessor/plane-attribute path, Gaussian xyz, scales, rotations, and
opacity. The full geometry unit suite (14 tests), architecture contracts (11),
canonical reader contracts (7), and the two-process distribution smoke all
passed.

## 2026-08-15: Canonical Geometry Contract v2 Integration

Coordinated the geometry benchmark with `dataset-toolkit` contract v2. The
toolkit is now authoritative for source-specific scale composition, strict
geometry-ready metadata, and reference registration; BlitzGS performs only
declared deterministic decoding and evaluation.

The authoritative toolkit disk and boundary contracts are marked implemented
for the supported v1/v2 RGB handoff and v2 geometry-evaluation scope. This does
not claim support for external depth/normal training losses.

Contract v2 introduces versioned `depth_sequence`, `point_cloud`, and `mesh`
references in `dataset.json.geometry_references`. Formal geometry evaluation
requires one ready v2 reference and validates its canonical coordinate system,
scene unit, representation, normalization, valid range, relative paths, and
asset hash. RGB loading remains compatible with contract v1 and v2.

MatrixCity conversion now composes its source depth factor with the pose scale:

```text
effective_depth_scale = 0.01 * 0.01 = 0.0001
canonical_max_depth    = 650 * 0.01  = 6.5
```

This removes the formal benchmark's manual MatrixCity scale workaround. The
old `--reference-depth-scale` and `--depth-trunc` flags require an explicit
unsafe mode and make the result non-comparable. Fusion/reference view limits
also mark results non-comparable automatically.

Added `matrixcity_scene_v1`, which freezes the scene-unit thresholds, TSDF,
mesh cleanup, sampling, alignment, and evaluation voxel settings. Cache schema
v4 uses relative manifest paths and fingerprints the dataset contract, camera,
protocol, and complete checkpoint state (`point_cloud.ply` plus optional
`octree_state.pt`) so stale data cannot be silently reused. Result JSON
records the same provenance and comparability decision.

Published and validated a separate canonical dataset without replacing v1:

```text
/data1/jzy/Projects/datasets/processed/MatrixCity/small_city_aerial_v2
train=5621, test=741, contract_valid=true, rgb_ready=true
```

Verification completed:

- 13 `dataset-toolkit` tests, including strict v2 semantics, v1 compatibility,
  MatrixCity scale composition, point-cloud registration, transformed mesh
  registration, transactional readiness updates, and existing converters;
- 13 BlitzGS geometry contract/evaluation tests, 11 architecture contract
  tests, and 7 canonical-reader tests;
- Python compilation, CLI help, schema JSON parsing, and whitespace checks;
- an 8-training-view plus 8-reference-view v2 end-to-end MatrixCity smoke run
  with no scale or truncation override;
- a two-GPU v2 render-only smoke whose four manifest records and cached depth
  and alpha arrays matched the first four single-GPU views exactly (maximum
  absolute error `0.0` for both arrays).

The v2 smoke F1 values were `0.3807308994`, `0.5051201487`, `0.7363924689`,
and `0.9778854788`. The run is deliberately marked non-comparable because both
view sets were limited. The full 5621+741 benchmark remains pending. The local
Mill-19 source has no dense GT geometry; the toolkit now provides an external
point-cloud/mesh registration contract, but formal Mill-19 scores remain
blocked until an authoritative aligned reference is supplied.

## 2026-08-15: CityGaussianV2-Style Geometry Benchmark

Added an independent `geometry_benchmark.py` entry point for city-scale
geometric evaluation. The implementation adopts CityGaussianV2's
mesh-to-reference-point-cloud protocol without copying its evaluation source
and keeps all depths, camera translations, voxel sizes, and thresholds in the
canonical dataset's scene unit.

The end-to-end pipeline is:

```text
LOD-aware training-view plane depth and alpha rendering
-> versioned compressed float32 NPZ caches
-> Open3D ScalableTSDFVolume fusion
-> connected-triangle mesh cleanup
-> test-view GT z-depth back-projection
-> GT-derived AABB crop and voxel downsampling
-> optional single rigid ICP alignment
-> bidirectional Precision / Recall / F1
```

For each distance threshold `t`, the reported metrics are:

```text
Precision = mean(d(prediction, reference) < t)
Recall    = mean(d(reference, prediction) < t)
F1        = 2 * Precision * Recall / (Precision + Recall)
```

The defaults use thresholds `0.1, 0.2, 0.5, 1.0`, no alignment, a `0.05`
TSDF voxel, `0.2` SDF truncation, an evaluation voxel equal to half the
smallest threshold, a deterministic seed of `42`, and a cap of `20,480,000`
points. Mesh cleanup retains at most the 1000 largest connected components
subject to a minimum size of 50 triangles. The complete effective protocol,
alignment transform, point counts, and scores are written to JSON so runs can
be audited rather than compared from metric values alone.

Benchmark artifacts are resumable and isolated from photometric evaluation:

```text
MODEL/test/ours_<iteration>/geometry/
|-- depth_train/*.npz
|-- depth_train/manifest.json
|-- fuse.ply
|-- fuse_post.ply
`-- reference_test.ply

MODEL/geometry_results_test.json
```

`--run-name` adds a suffix to both the geometry directory and result file, so
smoke runs do not overwrite a formal benchmark. `--render-only` produces only
the distributed prediction-depth cache. The cache schema records its version,
checkpoint iteration, intrinsics, world-to-camera transforms, split, and z-depth
representation; stale or incomplete per-view caches are rejected or rebuilt.

The fused CUDA rasterizer now accumulates the existing five-channel plane map
and computes plane depth during its normal color pass. Geometry output remains
conditional on `render_geo`, and the disabled path preserves the previous RGB
behavior. Scene loading gained read-only and nearest-camera controls, while
`skip_camera_images` avoids loading RGB pixels that geometry-only rendering does
not consume.

MatrixCity reference construction discovers a unique `geometry_ready` z-depth
prior, validates its metadata, decodes scalar PNG/EXR data including MatrixCity
RGBA EXRs, applies the declared scale and shift, and back-projects test views
with canonical camera poses. The currently converted `small_city_aerial` data
has two successive `0.01` coordinate conversions but declares only the first.
Until that metadata is repaired, its benchmark command must use:

```text
--reference-depth-scale 0.0001 --depth-trunc 6.5
```

Both the metadata scale and the effective override are saved in the result.
Thresholds currently remain canonical scene units; converting them to metric
distances requires an authoritative meters-per-scene-unit value in the dataset
metadata.

Verification completed after installing Open3D 0.19.0 and Trimesh 4.7.4:

- 8 unit/integration tests covering exact P/R/F1 values, z-depth projection,
  depth metadata and invalid pixels, RGBA EXR handling, prior selection,
  deterministic bounded sampling, synthetic TSDF-to-metrics, and ICP transform
  reuse;
- Python compilation, CLI help, and whitespace checks;
- fused CUDA extension compilation and a CUDA rasterizer smoke test, with center
  alpha `0.8777789`, center depth `2.0`, and bitwise-identical RGB between
  geometry-enabled and geometry-disabled rendering;
- one real MatrixCity render producing a float32 `270x480` cache with median
  predicted depth `2.4019`;
- an 8-training-view plus 8-test-view end-to-end MatrixCity smoke run;
- a two-GPU distributed render whose four caches and manifest records matched
  the single-GPU depths and alphas exactly (maximum absolute error `0.0`).

The limited-view smoke F1 values were `0.3795696374`, `0.5078597384`,
`0.7402711988`, and `0.9771610639` at the four default thresholds. These are
pipeline checks, not publishable benchmark results. The full 5621-training-view
plus 741-test-view MatrixCity evaluation has not been run. Mill-19 reference
geometry preparation and its dataset-specific benchmark remain deferred until
the required reference input is defined.

## 2026-08-15: PGSR Single-View Geometry Regularization

Ported PGSR's single-view depth-normal/render-normal consistency constraint to
the distributed BlitzGS training path. This constraint uses only rendered
geometry and the training RGB image; it does not consume external depth or
normal priors and does not include PGSR's multi-view reprojection or NCC loss.

The distributed renderer now derives each Gaussian's surface normal from the
axis with the smallest scale, flips it toward the active camera, transforms it
to camera coordinates, and rasterizes the five PGSR plane attributes:

```text
[normal_x, normal_y, normal_z, alpha=1, plane_distance]
```

The existing split rasterizer already supported differentiable `all_map` and
`plane_depth` outputs, so no CUDA kernel changes or extension rebuild were
required. `RenderCameraResult` now receives the rendered normal, alpha, plane
distance, and plane depth instead of placeholder `None` values. Validation
always enables these channels and saves non-empty depth, normal, and distance
images; training only enables them after the configured regularization start.

The loss reconstructs a normal map from plane depth using the camera intrinsics
and central finite differences, multiplies it by detached rendered alpha, and
compares it to the alpha-composited rendered normal with an image-gradient
weighted L1 objective. Loss contributions are normalized by the full image
pixel count so summed distributed gradients preserve the single-image
definition.

Two implementations are registered behind `single_view_normal_strategy`:

- `global_depth` is the default. It differentiably all-reduces the sparse depth
  shards into a complete image and reconstructs the full RGB image for exact
  image-gradient weights. Every rank participates in the same camera order,
  including ranks not assigned that camera, which keeps subset camera schedules
  free of collective deadlocks.
- `local_depth` performs no depth collective. It computes from the local sparse
  depth image and masks internal partition rows that lack a complete
  finite-difference neighborhood.

The new optimization defaults are:

```text
single_view_weight=0.0
single_view_weight_from_iter=7000
single_view_normal_strategy=global_depth
```

The zero default preserves existing training objectives. PGSR-equivalent runs
enable the constraint explicitly with `--single_view_weight 0.015`; the existing
`--wo_image_weight` flag disables RGB-gradient weighting for ablations.

Verification completed:

- 11 architecture contract tests, 7 canonical-reader tests, and 3 dedicated
  geometry/loss tests;
- constant-depth plane agreement, smallest-axis orientation, and finite
  rendered-normal gradients;
- single-GPU and two-GPU `global_depth` short training;
- two-GPU `local_depth` and subset-camera local-sampling training;
- all four distributed gradient synchronization smoke tests;
- validation output checks confirming non-zero depth, normal, and distance
  image ranges.

## 2026-08-15: Promote the Winning Flattening Defaults

The Mill-19 Building 30k ablation selected `scale_loss_weight=30` starting at
iteration `7000`: it achieved the best PSNR, SSIM, and LPIPS among all six
matched runs. Promoted that pair to `OptimizationParams`, the dedicated flat
Building workflow, and the MatrixCity workflow. The explicitly named original
Gaussian baseline remains unconstrained with `scale_loss_weight=0`.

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
