# BlitzGS Training Script Rules

正式训练只支持两类运行时数据：通用 COLMAP 和经过 COLMAP 预处理的合成城市数据。Blender/NeRF Synthetic 读取函数保留在代码中，但不接入 `Scene` 主流程。

## 数据类型

每个正式脚本必须显式声明：

```bash
--dataset_type <colmap|city>
```

- `colmap`：Mill19、UrbanScene3D、GauUScene 或其他 COLMAP 数据。
- `city`：采用 COLMAP 相机和点云格式的合成城市数据。
- `auto`：仅用于交互式检查，不写入正式脚本。

两种类型共用 `readColmapSceneInfo`。`city` 只表达数据来源，不维护另一份重复读取代码。

## 数据目录契约

每个训练或评测 split 都是独立、完整的 COLMAP 场景：

```text
<split>/
  images/                  # 可由 --images 指定为 rgbs 等名称
  sparse/0/
```

例如：

```text
<dataset>/
  train/
    rgbs/
    sparse/0/
  val/
    rgbs/
    sparse/0/
  test/
    images/
    sparse/0/
```

训练时将 `source_path` 指向 `train/`；渲染和评测时指向 `val/` 或 `test/`。读取器不通过文件名猜测另一个 split，也不要求不同 split 存在同名图片。

## 切分策略

正式脚本必须显式声明：

```bash
--split_strategy <all|llffhold>
```

### all

使用当前 `source_path` 中的全部相机：

- 正常训练时全部作为训练相机。
- 带 `--eval` 加载时全部作为测试相机，同时保留一份用于计算场景归一化。

这是 Mill19、合成城市和具有独立 train/val/test 目录的数据集的推荐策略：

```bash
--split_strategy all
```

### llffhold

仅用于单个 COLMAP 场景内部需要周期留出测试相机的情况：

```bash
--split_strategy llffhold \
--llffhold 8
```

排序后的相机每隔 `N` 张进入测试集，其余进入训练集。`N` 必须大于 1，且切分后训练集不能为空。

### auto

`auto` 统一解析为 `all`，只用于交互式使用和默认参数。正式脚本必须写明 `all` 或 `llffhold`。

## 训练模板

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=4 train.py \
    --source_path "${DATASET_ROOT}/train" \
    --model_path "${MODEL_PATH}" \
    --images rgbs \
    --dataset_type colmap \
    --split_strategy all
```

合成城市数据将 `colmap` 改为 `city`：

```bash
--dataset_type city \
--split_strategy all
```

## 渲染模板

评测 split 必须显式覆盖训练配置中的源目录、图片目录和数据类型：

```bash
torchrun --nproc-per-node=4 render_c.py \
    --model_path "${MODEL_PATH}" \
    --source_path "${DATASET_ROOT}/val" \
    --images rgbs \
    --dataset_type colmap \
    --split_strategy all \
    --eval \
    --skip_train
```

## 提交前检查

```bash
/data1/jzy/conda_envs/blitzgs/bin/python scripts/smoke/dataset_reader.py
bash -n scripts/<training-script>.sh
```

确认脚本没有使用 `dataset_type=auto` 或 `split_strategy=auto`，并明确设置 source split、图片目录、输出目录和 GPU 数量。
