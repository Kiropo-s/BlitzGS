<div align="center">

# ⚡ BlitzGS 🏙️

**A distributed 3D Gaussian Splatting framework for fast city-scale reconstruction.**

[![Paper](https://img.shields.io/badge/Paper-arXiv:BlitzGS-b31b1b)](https://arxiv.org/abs/2605.13794)
[![Code](https://img.shields.io/badge/Code-Available-green)](https://github.com/AkierRaee/BlitzGS)

![teaser](assets/teaser_combined.png)

</div>


BlitzGS is a high-performance distributed 3D Gaussian Splatting (3DGS) framework designed for rapid, city-scale 3D reconstruction. By focusing on active workload control, BlitzGS cuts down training time from hours to under 40 minutes on standard multi-GPU setups while maintaining state-of-the-art rendering quality.

## 🔧 Pipeline

![pipeline](assets/pipeline/pipeline-1.png)


## 🛠️ Installation

```bash
conda env create -f blitzgs_environment.yml
conda activate blitzgs

# PyTorch3D
pip install --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"

# Install the four CUDA submodules in editable mode
pip install --no-build-isolation submodule/diff-gaussian-rasterization_r
pip install --no-build-isolation submodule/diff-gaussian-rasterization_f
pip install --no-build-isolation submodule/simple-knn
pip install --no-build-isolation submodule/fused-ssim
```

## 📂 Data

BlitzGS consumes canonical scene roots published by the sibling
`dataset-toolkit` project. A scene root contains `dataset.json`,
`conversion_report.json`, and the self-contained splits declared by the
manifest. Raw dataset and generic COLMAP layouts are not runtime inputs.

```text
<scene_root>/
├── dataset.json
├── conversion_report.json
├── train/
│   ├── images/
│   ├── frames.json
│   └── sparse/0/
└── val/ or test/
```

## 🚀 Training

Use [`run_train_final.sh`](run_train_final.sh), or invoke training directly:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=4 train.py \
    --source_path /path/to/canonical/scene \
    --split train \
    --model_path /path/to/output
```

Direct training defaults to the best Mill-19 Building flattening ablation
setting: `--scale_loss_weight 30 --scale_loss_from_iter 7000`. Pass
`--scale_loss_weight 0` for an unconstrained Gaussian baseline.

PGSR-style single-view depth-normal consistency is available without external
geometry priors. It is disabled by default to preserve existing training runs:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=4 train.py \
    --source_path /path/to/canonical/scene \
    --split train \
    --model_path /path/to/output \
    --single_view_weight 0.015 \
    --single_view_weight_from_iter 7000 \
    --single_view_normal_strategy global_depth
```

`global_depth` uses a differentiable depth collective for exact normals across
GPU image partitions. Use `local_depth` to avoid that collective while masking
partition rows that do not have a complete finite-difference neighborhood.

## 🎨 Rendering and Evaluation

Operator manuals:

- [RGB evaluation](doc/RGB_EVALUATION.md)
- [Geometry evaluation](doc/GEOMETRY_EVALUATION.md)

```bash
# Render a trained model (multi-GPU)
torchrun --nproc_per_node <num_gpus> render_c.py \
    -m <model_path> \
    -s <canonical_scene_root> \
    --split test \
    --resolution 4 \
    --iteration <max_iters> \
    --skip_train --eval

# Compute PSNR / SSIM / LPIPS
python metrics.py -m <model_path> --mode test --num_gpus <num_gpus>
```

### Geometry benchmark (MatrixCity)

The independent geometry benchmark follows CityGaussianV2's mesh-to-reference
point-cloud protocol: render plane depth from training views, fuse an Open3D
TSDF mesh, back-project the canonical test GT z-depth prior, then report
bidirectional Precision / Recall / F1 at fixed scene-unit thresholds.

```bash
torchrun --standalone --nproc_per_node <num_gpus> geometry_benchmark.py \
    -m <model_path> \
    -s <contract_v2_matrixcity_scene_root> \
    --resolution 4 \
    --fusion-split train \
    --reference-id matrixcity_gt_depth \
    --protocol configs/geometry/matrixcity_scene_v1.json
```

The command resumes reusable float depth caches under
`test/ours_<iteration>/geometry/depth_train`, writes `fuse.ply` and
`fuse_post.ply`, and stores the final protocol and scores in
`geometry_results_test.json`. Thresholds, TSDF dimensions, camera translations,
and decoded depths must share the canonical scene unit. MatrixCity's declared
depth scale and valid range are applied automatically. Use `--reference-id`
when more than one geometry-ready reference exists. `--render-only` stops after
producing the reusable prediction depth cache.

The geometry protocol fixes the prediction render resolution to `4` and uses
the complete Gaussian checkpoint without Octree LOD filtering, matching the
RGB evaluation render path. Mesh surfaces are sampled by physical area at
`surface_samples_per_voxel` samples per evaluation-voxel area, capped by
`max_points`; sampling density is therefore independent of mesh tessellation.

Contract v2 composes MatrixCity's source-depth and pose scales in the toolkit,
so `small_city_aerial` declares effective scale `0.0001` and canonical maximum
`6.5`. `--reference-depth-scale` and `--depth-trunc` are diagnostic-only and
require `--allow-unsafe-reference-overrides`; such results are recorded as
`comparable=false`. Limited fusion or reference views are also non-comparable.

The cache manifest uses relative paths and fingerprints the dataset contract,
camera records, protocol, and complete checkpoint state. The checkpoint
fingerprint covers `point_cloud.ply` and the sibling `octree_state.pt` when it
exists. Formal geometry evaluation rejects contract v1. RGB training remains
compatible with canonical v1 and v2 scenes.

This implementation is protocol-compatible in spirit with CityGaussianV2 and
the Tanks and Temples precision/recall evaluation; it does not copy their
evaluation source.

## 📞 Contact

If you have any problems, feel free to contact us:

wangzhongtao[at]stu.pku.edu.cn or huishan_au[at]stu.pku.edu.cn


## 📜 License

Released under the **Gaussian-Splatting License** (research and non-commercial use). See [LICENSE.md](LICENSE.md). The included rasterizers in `submodule/` are derivatives of Inria's `diff-gaussian-rasterization` and inherit the same license; `submodule/fused-ssim/` is MIT.

## 📝 Citation

```bibtex
@misc{wang2026blitzgscityscalegaussiansplatting,
      title={BlitzGS: City-Scale Gaussian Splatting at Lightning Speed}, 
      author={Zhongtao Wang and Huishan Au and Yilong Li and Mai Su and Haojie Jin and Yisong Chen and Meng Gai and Fei Zhu and Guoping Wang},
      year={2026},
      eprint={2605.13794},
      archivePrefix={arXiv},
      primaryClass={cs.GR},
      url={https://arxiv.org/abs/2605.13794}, 
}
```
