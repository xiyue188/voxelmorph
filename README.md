# VoxelMorph 无监督医学图像配准 PyTorch 复现与改进探究工程

本仓库基于 VoxelMorph 的 PyTorch 代码框架，围绕无监督医学图像非刚性配准展开复现、源码理解与改进探索。

项目主题：

> VoxelMorph 无监督医学图像配准 PyTorch 复现与改进探究工程：原生基线 OASIS 脑 MRI 数据集完整复现、Mamba-SSM 主干替换消融对照、微分同胚 SVF 积分（积分步数 7）验证、2D 脑部成对配准训练链路；配套形变场量化评测指标（Dice 系数、Jacobian 折叠率、形变平滑损失），留存非刚性配准学习笔记、实验日志与代码探索记录，欢迎讨论交流。

需要说明的是，当前仓库处于阶段性复现与探索状态。已经完成的是 **2D Neurite-OASIS 脑 MRI 成对配准复现、正则强度消融、SVF/integration 初步对比、Jacobian/folding 可信化评估**。Mamba-SSM 主干替换、Dice 标签评估和 3D 完整复现仍属于后续计划，不在当前已完成结果中夸大呈现。

## 当前已完成

- 本地 synthetic 2D smoke test：验证 `moving/fixed -> VxmPairwise -> displacement -> warp -> loss -> update` 的最小闭环。
- Neurite-OASIS 2D 数据集复现：414 张脑 MRI 2D slice，scan-to-scan 无监督配准。
- VoxelMorph 2D baseline：`VxmPairwise(ndim=2)`，U-Net backbone，MSE 图像相似度 + 位移场平滑正则。
- 正则强度消融：`lambda_smooth = 0.001, 0.01, 0.1`。
- SVF/integration 对比：`integration_steps=0` vs `integration_steps=7`。
- 形变场可信化指标：Jacobian determinant、folding rate、形变平滑损失。
- AutoDL RTX 4090 训练流程记录和可复现实验脚本。

## 后续计划

- Mamba-SSM 主干替换：将 U-Net encoder 或 bottleneck 替换为 Mamba/SSM 模块，比较长程建模能力、速度、显存和配准指标。
- Dice 系数评估：引入 segmentation label，比较 warped segmentation 与 fixed segmentation 的重叠程度。
- 多 evaluation pair 平均指标：从单一固定 evaluation pair 扩展到 20-50 对 OASIS pair。
- 3D preliminary experiment：在显存允许时尝试 3D OASIS small-batch 复现。
- 更系统的形变合理性分析：Jacobian heatmap、folding rate 分布、不同正则权重下的平滑度统计。

## 项目结构

```text
voxelmorph/
  nn/
    models.py              VxmPairwise 主模型
    modules.py             SpatialTransformer, IntegrateVelocityField 等模块
    functional.py          PyTorch 配准底层函数
  py/
    utils.py               NIfTI/npz 读写、Dice、Jacobian 等工具
    generators.py          数据生成器参考实现

experiments/
  smoke_vxm2d.py           synthetic 2D 最小闭环实验
  train_oasis2d.py         Neurite-OASIS 2D 无监督配准训练脚本
  autodl_oasis2d_guide.md  AutoDL 复现实验操作指南
  day1_smoke_notes.md      smoke test 学习记录
  day2_oasis2d_runbook.md  OASIS 2D 运行手册
  results/oasis2d/         轻量公开实验结果图和指标

scripts/
  train.py                 原仓库训练脚本参考
  register.py              原仓库注册脚本参考
```

## 核心方法

无监督配准任务输入一对图像：

```text
source / moving image
target / fixed image
```

模型学习预测 dense displacement field 或 stationary velocity field：

```text
moving, fixed
-> channel concat
-> U-Net / registration backbone
-> displacement or velocity field
-> optional SVF integration
-> SpatialTransformer
-> warped moving image
```

训练目标：

```text
loss = image_similarity(warped, fixed) + lambda_smooth * smoothness(displacement)
```

当前实验中图像相似度使用 MSE，形变正则使用位移场空间梯度 L2 平滑损失。

## 复现实验结果

公开结果位于：

```text
experiments/results/oasis2d/
```

当前 OASIS 2D 结果来自固定 evaluation pair：

```text
data/OASIS_OAS1_0001_MR1/slice_norm.nii.gz
data/OASIS_OAS1_0002_MR1/slice_norm.nii.gz
```

训练配置：

```text
Dataset: Neurite-OASIS 2D
Number of images: 414
Image size: 128 x 128
Batch size: 8
Training steps: 1000
Learning rate: 1e-3
Hardware: AutoDL RTX 4090
```

| Run | MSE before | MSE after | PSNR before | PSNR after | NCC before | NCC after | Jac min | Folding rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lambda=0.001, int=0 | 0.01988 | 0.00544 | 17.02 | 22.65 | 0.8315 | 0.9493 | -12.1971 | 0.062561 |
| lambda=0.01, int=0 | 0.01988 | 0.00676 | 17.02 | 21.70 | 0.8315 | 0.9399 | -1.7743 | 0.024719 |
| lambda=0.1, int=0 | 0.01988 | 0.00896 | 17.02 | 20.48 | 0.8315 | 0.9241 | 0.0298 | 0.000000 |
| lambda=0.01, int=7 | 0.01988 | 0.00468 | 17.02 | 23.29 | 0.8315 | 0.9561 | 0.0355 | 0.000000 |

示例可视化：

![OASIS 2D SVF integration panel](experiments/results/oasis2d/oasis2d_int7_lam001/panel.png)

Jacobian determinant 示例：

![OASIS 2D SVF integration Jacobian](experiments/results/oasis2d/oasis2d_int7_lam001/jacobian.png)

## 结果解读

从图像相似度看，`lambda=0.001` 在 `integration_steps=0` 的三组正则消融中表现最好，但 Jacobian 指标显示其 folding rate 非零，说明较弱正则可能带来更剧烈甚至不合理的形变。

`lambda=0.1` 图像相似度弱一些，但当前 evaluation pair 上 folding rate 为 0，说明更强正则带来了更保守的形变。

`integration_steps=7` 在当前 evaluation pair 上同时取得更好的 MSE/PSNR/NCC 和 0 folding rate。这个结果支持进一步研究 SVF/integration 的价值，但还不能直接推广为完整测试集结论，需要更多 pair 和 segmentation label 评估。

## 快速运行

### 1. 安装

建议使用 Python 3.10+ 和 PyTorch GPU 环境。AutoDL 复现可参考：

```text
experiments/autodl_oasis2d_guide.md
```

基础依赖：

```bash
pip install nibabel matplotlib scipy scikit-image tqdm h5py
pip install "git+https://github.com/adalca/neurite.git@dev"
pip install -e . --no-deps
```

`--no-deps` 用于避免覆盖云端镜像里已有的 GPU 版 PyTorch。

### 2. Synthetic smoke test

```bash
python experiments/smoke_vxm2d.py \
  --steps 120 \
  --out-dir outputs/smoke_vxm2d
```

### 3. OASIS 2D 数据下载

```bash
mkdir -p data
cd data
wget -c https://surfer.nmr.mgh.harvard.edu/ftp/data/neurite/data/neurite-oasis.2d.v1.0.tar
tar -xf neurite-oasis.2d.v1.0.tar
cd ..
```

检查：

```bash
find data -name slice_norm.nii.gz | wc -l
```

### 4. OASIS 2D baseline

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 0 \
  --save-every 100 \
  --out-dir outputs/oasis2d_baseline_lam001
```

### 5. SVF/integration version

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 7 \
  --save-every 100 \
  --out-dir outputs/oasis2d_int7_lam001
```

## 注意事项

- 当前公开结果是 2D OASIS 复现，不等价于完整 3D VoxelMorph 论文复现。
- 当前表格是固定 evaluation pair 的指标，不是完整测试集平均。
- `MSE/PSNR/NCC` 衡量图像相似度，不直接证明解剖结构完全正确。
- `Jacobian folding rate` 用于初步判断形变拓扑合理性，但仍需更大规模评估。
- 原始数据、模型权重、完整训练输出、AutoDL 压缩包不上传到 GitHub。

## 致谢与引用

本项目基于 VoxelMorph 相关工作和开源实现进行学习与复现。若使用本仓库中的 VoxelMorph 相关代码或实验设计，请参考原始论文与项目：

- Balakrishnan et al., *VoxelMorph: A Learning Framework for Deformable Medical Image Registration*, IEEE TMI, 2019.
- Dalca et al., *Unsupervised Learning for Fast Probabilistic Diffeomorphic Registration*, MICCAI, 2018.
- VoxelMorph GitHub: <https://github.com/voxelmorph/voxelmorph>
- Neurite-OASIS dataset: <https://github.com/adalca/medical-datasets>

欢迎讨论医学图像配准、VoxelMorph、SVF 微分同胚配准、Mamba/SSM 主干替换与可信化评估。
