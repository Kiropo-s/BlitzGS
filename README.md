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

## 🎨 Rendering and Evaluation

```bash
# Render a trained model (multi-GPU)
torchrun --nproc_per_node <num_gpus> render_c.py \
    -m <model_path> \
    -s <canonical_scene_root> \
    --split <val_or_test> \
    --resolution 4 \
    --iteration <max_iters> \
    --skip_train --eval

# Compute PSNR / SSIM / LPIPS
python metrics.py -m <model_path> --mode <split_name> --num_gpus <num_gpus>
```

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
