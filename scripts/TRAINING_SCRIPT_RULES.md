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
bash -n scripts/train_matrixcity_small_city_aerial.sh
```

## Dataset scripts

- `scripts/train_mill19_building.sh` defaults to Mill-19 `building` with
  `train/val` splits.
- `scripts/train_matrixcity_small_city_aerial.sh` defaults to MatrixCity
  `small_city_aerial` with `train/test` splits. Geometry priors published with
  MatrixCity are not consumed by this training workflow. Its defaults stay
  aligned with this fork's training baseline: 4 GPUs, batch size 4, 100000
  iterations, resolution 4, density control through iteration 20000, and
  importance passes at iterations 15000 and 40000.
