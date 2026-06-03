# Day 2: OASIS 2D Minimal Reproduction Runbook

## 目标

把 Day 1 的 synthetic 2D 闭环迁移到真实 OASIS 2D 脑 MRI slice。

本阶段只做 image-only unsupervised registration：

```text
moving slice + fixed slice
-> VxmPairwise(ndim=2)
-> displacement field
-> warped moving slice
-> MSE(warped, fixed) + lambda * smoothness(displacement)
```

暂时不做 Dice 和 Jacobian。它们属于下一阶段的可信化评估。

## 数据下载

推荐在 AutoDL/Linux 上下载：

```bash
mkdir -p data
cd data
wget https://surfer.nmr.mgh.harvard.edu/ftp/data/neurite/data/neurite-oasis.2d.v1.0.tar
tar -xf neurite-oasis.2d.v1.0.tar
cd ..
```

下载解压后，目录中应该能找到许多：

```text
slice_norm.nii.gz
```

可以用下面命令检查：

```bash
find data -name slice_norm.nii.gz | head
find data -name slice_norm.nii.gz | wc -l
```

## 本地/AutoDL 运行

先跑小步数 smoke 版本，确认路径正确：

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 20 \
  --batch-size 2 \
  --image-size 128 \
  --save-every 10 \
  --out-dir outputs/oasis2d_debug
```

如果能成功，再跑正式一点的 baseline：

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 500 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 0 \
  --save-every 100 \
  --out-dir outputs/oasis2d_baseline_lam001
```

如果在 CPU 上跑，先把参数压小：

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 100 \
  --batch-size 2 \
  --image-size 96 \
  --out-dir outputs/oasis2d_cpu_debug
```

## 输出文件

每次运行会保存：

- `panel.png`: Fixed / Moving / Warped / residual before / residual after.
- `flow_quiver.png`: predicted displacement field.
- `loss_curve.png`: total loss, image loss, weighted smoothness loss.
- `loss.csv`: 每一步的 loss 和 train NCC。
- `summary.json`: eval pair 上的 MSE, PSNR, NCC before/after。
- `best.pt`: eval MSE 最低的 checkpoint。
- `final.pt`: 最后一轮 checkpoint。
- `image_paths.txt`: 本次读取到的图像路径。

## PPT 中怎么讲

这部分建议放在 “OASIS 2D 实验配置” 和 “复现结果” 两页。

实验配置页应该包括：

```text
Dataset: neurite-oasis 2D
Task: scan-to-scan deformable registration
Input: moving/fixed 2D brain MRI slices, normalized to [0, 1]
Model: VxmPairwise, 2D U-Net backbone
Loss: MSE image similarity + lambda * displacement smoothness
Metrics: MSE, PSNR, NCC
Hardware: local CPU debug / AutoDL GPU training
```

结果页讲法：

1. `Moving` 与 `Fixed` 初始存在解剖结构位置差异。
2. 模型预测 dense displacement field。
3. `Warped` 是 moving image 被形变场采样后的结果。
4. 如果 `|Fixed-Warped|` 比 `|Fixed-Moving|` 更暗，说明图像相似度提高。
5. 结合 `summary.json` 中 MSE/PSNR/NCC before-after 说明定量改善。

## 需要保持谨慎的地方

- 2D slice 复现不能代表完整 3D 脑 MRI 配准性能。
- MSE/NCC 只能说明图像强度相似度，不能直接证明解剖结构完全对齐。
- 没有 Dice 时，不能声称 segmentation overlap 提升。
- 没有 Jacobian determinant 时，不能声称形变拓扑完全合理。
- 如果只训练少量 step，只能称为 smoke/debug run，不能称为正式收敛结果。

## 下一阶段

完成 baseline 后，做两个最便宜但有价值的实验：

1. `lambda_smooth` 消融：

```text
0.001, 0.01, 0.1
```

观察相似度和形变平滑性的 trade-off。

2. `integration_steps` 对比：

```text
0 vs 7
```

观察普通 displacement 和 SVF/integration 版本的差异，为后续 Jacobian/folding 分析做准备。
