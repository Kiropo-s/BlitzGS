# RGB Evaluation Manual

This manual describes the RGB rendering and metric path implemented by
`render_c.py` and `metrics.py`.

## 1. Prerequisites

- Activate the `blitzgs` conda environment.
- Use a canonical RGB-ready dataset contract v1 or v2.
- Ensure the model contains
  `point_cloud/iteration_<iteration>/point_cloud.ply`.
- Use the same dataset split and render resolution when comparing runs.

## 2. Render a Checkpoint

```bash
conda activate blitzgs

torchrun --standalone --nproc_per_node 4 render_c.py \
    -m /path/to/model \
    -s /path/to/canonical_scene \
    --split test \
    --resolution 4 \
    --iteration 100000 \
    --skip_train \
    --eval
```

Use `--iteration -1` to select the largest saved iteration. `--sample_freq`,
`--generate_num`, and `--l/--r` can restrict views for diagnostics; do not use
them for a formal full-split comparison.

Each rank loads the complete Gaussian checkpoint and renders a strided subset
of cameras. Adding GPUs increases view throughput but does not reduce per-GPU
checkpoint memory. The renderer currently uses every Gaussian in the PLY; it
does not apply Octree LOD filtering.

## 3. Render Outputs

With `--skip_train`, the current implementation writes:

```text
MODEL/test/ours_<iteration>/renders/<frame_id>.png
MODEL/test/ours_<iteration>/gt/<frame_id>.png
```

The output directory is named `test` even when another evaluation split is
passed through `--split`. For the current implementation, use `--split test`
for an unambiguous formal run.

Both prediction and GT are saved as PNG before metric computation. Rendering
uses the checkpoint's white/black background setting.

## 4. Compute Metrics

```bash
python metrics.py \
    -m /path/to/model \
    --mode test \
    --num_gpus 4
```

The evaluator reports mean and per-view:

- PSNR, higher is better;
- SSIM, higher is better;
- LPIPS with VGG, lower is better.

Results are written to:

```text
MODEL/results_test.json
MODEL/per_view_test.json
```

`metrics.py` currently resizes both render and GT to `1 / 1.2` of their saved
dimensions with bilinear interpolation before evaluation. This smoothing is
part of the current repository behavior. Do not compare these values directly
with an evaluator operating at the saved resolution unless it applies the same
resize. PNG quantization is also part of the current metric path.

## 5. Comparability Checklist

Before comparing two RGB runs, confirm that they use the same:

- dataset contract and split;
- checkpoint iteration;
- `--resolution` and background setting;
- complete view set;
- `metrics.py` resize behavior;
- Gaussian activation rule (currently complete checkpoint, no LOD).

Keep `renders/` and `gt/` paired from the same render invocation. Remove stale
files when changing the selected view subset because the renderer does not
write a manifest or delete outputs from an earlier run.

## 6. Troubleshooting

### CUDA out of memory

Every rank loads the complete checkpoint. Reduce the number of concurrent
processes only if it releases GPUs with more available memory; adding ranks does
not shard the Gaussian model. A larger `--resolution` divisor reduces image
buffers but not checkpoint storage.

### Metrics cannot find a split

Check the actual directory under `MODEL/`. The renderer currently writes
evaluation views under `MODEL/test`, so the matching metric mode is `test`.

### Missing or mismatched GT files

Verify that the canonical split is RGB-ready and that `renders/` and `gt/`
contain the same frame names. Nested frame IDs are not supported reliably by
the current output naming path.

