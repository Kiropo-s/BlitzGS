# Geometry Evaluation Manual

This manual describes the formal contract-v2 geometry benchmark implemented by
`geometry_benchmark.py`.

## 1. Prerequisites

- Activate the `blitzgs` conda environment with Open3D installed.
- Use a canonical dataset contract v2 with `contract_valid=true`.
- Declare a geometry-ready reference in `dataset.json.geometry_references`.
- For a depth-sequence reference, provide pixel-aligned camera z-depth in
  canonical `scene_unit`, with scale, shift, invalid rule, and valid range.
- Ensure the selected checkpoint PLY exists.

RGB-ready contract v1 scenes remain usable for training and RGB evaluation but
are intentionally rejected by the formal geometry benchmark.

## 2. Formal MatrixCity Command

```bash
conda activate blitzgs

torchrun --standalone --nproc_per_node 4 geometry_benchmark.py \
    -m /path/to/model \
    -s /path/to/canonical_matrixcity_scene \
    --resolution 4 \
    --iteration 100000 \
    --fusion-split train \
    --reference-id matrixcity_gt_depth \
    --protocol configs/geometry/matrixcity_scene_v1.json
```

The formal protocol overrides geometry thresholds, TSDF settings, evaluation
voxel size, render resolution, point limit, seed, and surface sampling density.
Use `--iteration -1` to select the largest saved iteration.

## 3. Data Flow

```text
complete Gaussian checkpoint + fusion cameras
  -> float32 plane z-depth and alpha caches
  -> alpha/depth filtering
  -> Open3D TSDF integration
  -> connected-component mesh cleanup
  -> area-density surface sampling
  -> reference point construction
  -> GT-AABB crop and voxel downsampling
  -> bidirectional distances
  -> Precision / Recall / F1
```

Prediction rendering uses the complete Gaussian checkpoint without Octree LOD
filtering, matching the current RGB evaluator. Cameras are distributed by rank,
but each rank loads the complete checkpoint. After all depth caches are
complete, the process group is destroyed and only rank zero performs TSDF and
point-cloud evaluation.

## 4. Geometry Protocol

The MatrixCity protocol currently fixes:

| Field | Value | Meaning |
|---|---:|---|
| `render_resolution` | `4` | Prediction camera resolution divisor |
| `tsdf_voxel_size` | `0.05` | TSDF voxel edge in scene units |
| `sdf_trunc` | `0.2` | TSDF truncation distance |
| `alpha_threshold` | `0.5` | Minimum rendered alpha to integrate |
| `eval_voxel_size` | `0.05` | Point-cloud evaluation voxel edge |
| `surface_samples_per_voxel` | `4.0` | Samples per evaluation-voxel surface area |
| `max_points` | `20480000` | Sampling and reference cap |
| `alignment` | `none` | No ICP alignment in the formal run |

Thresholds, camera translations, depth values, TSDF dimensions, and evaluation
voxel size must all use the canonical scene unit.

## 5. Surface Sampling

Mesh sampling is independent of vertex and triangle counts. The requested
sample count is:

```text
ceil(surface_area * surface_samples_per_voxel / eval_voxel_size^2)
```

It is capped by `max_points` and generated in bounded chunks. Prediction meshes
and mesh-type references use the same rule. Depth references are back-projected
per valid pixel and retained with deterministic bounded streaming sampling.

The result JSON records the density, cap, and pre-voxelization point counts.
Changing the protocol changes its SHA-256 fingerprint, so scores produced by
different sampling rules are distinguishable.

## 6. Cache and Resume Behavior

Prediction caches use schema version 5:

```text
MODEL/test/ours_<iteration>/geometry/depth_<fusion_split>/<frame_id>.npz
MODEL/test/ours_<iteration>/geometry/depth_<fusion_split>/manifest.json
```

Each cache stores float32 depth and alpha, iteration, schema version, and camera
fingerprint. Validation covers calibration, dataset contents, checkpoint PLY
and sibling `octree_state.pt`, protocol contents, image shape, and iteration.

Re-running the same command reuses valid caches. Use `--force-render` to rebuild
them. Use `--render-only` to stop after producing the complete depth manifest.
Use `--run-name NAME` to isolate diagnostic outputs from a formal run.

## 7. Outputs

The default run writes:

```text
MODEL/test/ours_<iteration>/geometry/fuse.ply
MODEL/test/ours_<iteration>/geometry/fuse_post.ply
MODEL/test/ours_<iteration>/geometry/reference_<split_or_id>.ply
MODEL/geometry_results_<split_or_id>.json
```

The result JSON includes protocol identity, comparability status, fingerprints,
reference metadata, thresholds, TSDF settings, sampling settings, point counts,
alignment transform, distance summaries, and all threshold metrics.

## 8. Comparability Rules

A formal comparable run requires the declared protocol without unsafe
overrides. The result is marked `comparable=false` when using:

- `--allow-unsafe-reference-overrides`;
- `--reference-view-limit`;
- a limited number of fusion cameras.

`--reference-depth-scale` and `--depth-trunc` require the unsafe override flag.
Do not compare results with different protocol hashes, dataset fingerprints,
checkpoint fingerprints, or sampling settings as if they used one protocol.

## 9. Known Limitations

- Every rank loads the complete Gaussian checkpoint, so large models can OOM on
  each GPU; adding ranks only parallelizes views.
- Nested frame IDs are not supported reliably by the current cache/output path.
- Training may use Octree LOD after densification, while RGB and geometry
  evaluation currently render the complete checkpoint.
- Optional ICP mode crops prediction points to the GT-derived AABB before ICP;
  the formal MatrixCity protocol uses `alignment=none` and is unaffected.
- The implementation is CityGaussianV2-style and protocol-controlled but is
  not a byte-for-byte copy of an external benchmark implementation.

## 10. Verification

Run the local regression suites with:

```bash
conda run -n blitzgs python -m unittest discover -s tests -p 'test_*.py'
conda run -n blitzgs python scripts/smoke/architecture_contracts.py
conda run -n blitzgs python scripts/smoke/normal_regularization.py
```

These cover contract validation, fingerprints, depth decoding, TSDF fusion,
surface sampling, metrics, distributed depth ownership, and geometry gradients.
A full dataset benchmark remains the final integration check for a production
checkpoint.

