# BlitzGS Training Dataset Rules

BlitzGS training and evaluation consume canonical scene roots produced by
`dataset-toolkit`. Raw MatrixCity, Mill-19, Blender, and generic COLMAP layouts
are not runtime inputs.

## Runtime input

`--source_path` always identifies a directory containing `dataset.json`.
`--split` is a logical split declared by that manifest.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=4 train.py \
    --source_path "${SCENE_ROOT}" \
    --split train \
    --model_path "${MODEL_PATH}"
```

Training requires the logical `train` split and its initialization point
cloud. The reader uses every frame declared by `train/frames.json`; it does not
perform a runtime holdout.

Render an independently declared validation or test split with:

```bash
torchrun --nproc-per-node=4 render_c.py \
    --model_path "${MODEL_PATH}" \
    --source_path "${SCENE_ROOT}" \
    --split val \
    --eval --skip_train
```

Use `--split test` when `dataset.json` declares `test` rather than `val`.

The following legacy parameters and behaviors are unsupported:

```text
--dataset_type
--images
--split_strategy
--llffhold
```

The reader does not infer dataset type from names, parse raw transform files,
derive sibling paths, skip missing frames, or write converted point clouds
into the dataset directory.

## Checks

```bash
/data1/jzy/conda_envs/blitzgs/bin/python scripts/smoke/canonical_reader.py
bash -n scripts/train_mill19_building.sh
bash -n scripts/train_mill19_building_flat.sh
bash -n scripts/ablate_mill19_building_flattening_30k.sh
bash -n scripts/train_mill19_rubble.sh
bash -n scripts/train_matrixcity_small_city_aerial.sh
```

## Dataset scripts

- `scripts/train_mill19_building.sh` defaults to Mill-19 `building` with
  `train/val` splits and is the original Gaussian baseline. Its default
  `scale_loss_weight` is `0.0`, and its default run label ends in
  `_baseline_no_flat` to distinguish it from historical outputs that already
  used the legacy minimum-scale loss.
- `scripts/train_mill19_building_flat.sh` is the flattened-Gaussian variant.
  It reuses the baseline workflow and defaults to the ablation winner:
  `scale_loss_weight=30.0` from iteration `7000`.
- `scripts/ablate_mill19_building_flattening_30k.sh` runs a matched 30k
  screening experiment with six runs: a no-flat baseline; weights `10`, `30`,
  and `100` starting at iteration `7000`; and weight `30` starting at iteration
  `0` or `15000`.
- `scripts/train_mill19_rubble.sh` defaults to Mill-19 `rubble` with
  `train/val` splits and shares the validated Mill-19 training parameters.
- `scripts/train_matrixcity_small_city_aerial.sh` defaults to MatrixCity
  `small_city_aerial` with `train/test` splits. Geometry priors published with
  MatrixCity are not consumed by this training workflow. Its flattening defaults
  are `scale_loss_weight=30.0` from iteration `7000`; other defaults stay
  aligned with this fork's training setup: 4 GPUs, batch size 4, 100000
  iterations, resolution 4, density control through iteration 20000, and
  importance passes at iterations 15000 and 40000.
