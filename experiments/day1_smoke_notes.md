# Day 1: Minimal VoxelMorph 2D Smoke Experiment

## 目标

先不碰真实医学数据，先在本地 CPU 上跑通 VoxelMorph 的最小闭环：

```text
moving image + fixed image
-> VxmPairwise
-> displacement field
-> SpatialTransformer warp
-> warped moving image
-> image similarity loss + smoothness regularization
-> optimizer update
```

这个实验的意义不是证明医学配准性能，而是证明自己已经理解并跑通了深度配准的核心计算链路。

## 如何运行

在仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe experiments\smoke_vxm2d.py --steps 120 --out-dir outputs\smoke_vxm2d
```

## 当前结果

本地 CPU 上 120 step 的结果：

```text
MSE before registration: 0.025616
MSE after registration:  0.000138
Improvement ratio:       185.50x
```

主要输出：

- `outputs/smoke_vxm2d/panel.png`: Fixed / Moving / Warped / residual before / residual after.
- `outputs/smoke_vxm2d/loss_curve.png`: total loss, image loss, weighted smoothness loss.
- `outputs/smoke_vxm2d/flow_quiver.png`: predicted displacement field.
- `outputs/smoke_vxm2d/loss.csv`: training loss log.
- `outputs/smoke_vxm2d/summary.json`: experiment summary.
- `outputs/smoke_vxm2d/model.pt`: trained weights for this tiny synthetic example.

## PPT 中怎么讲

建议把这页放在 MNIST/OASIS 之前，标题可以是：

**最小可运行闭环：用合成 2D 图像验证 VoxelMorph 主链路**

讲法：

1. 我先构造了一对有已知错位趋势的 2D synthetic images，分别作为 moving 和 fixed。
2. 模型输入是 `(B, 1, H, W)` 的 moving/fixed pair。
3. `VxmPairwise` 将 moving 和 fixed 在 channel 维拼接，送入 U-Net backbone。
4. 网络输出 dense displacement field。
5. `SpatialTransformer` 用 displacement field 对 moving image 做可微采样，得到 warped moving。
6. Loss 使用 `MSE(warped, fixed) + lambda * smoothness(displacement)`。
7. 训练后 warped image 明显接近 fixed image，残差图变暗，说明配准闭环是有效的。

## 这一步的局限

- 这是 synthetic 2D overfitting，不代表真实医学影像泛化性能。
- 数据只有一对图像，不能说明模型学到了 population-level registration prior。
- 没有 segmentation label，所以暂时不能计算 Dice。
- 没有 Jacobian determinant 分析，所以还不能评价拓扑合理性。

## 下一步

下一步进入真实数据最小复现：

1. 下载 `neurite-oasis.2d.v1.0.tar`。
2. 写 `experiments/train_oasis2d.py`，读取 `slice_norm.nii.gz`。
3. 随机采样 scan-to-scan pair。
4. 训练 2D VoxelMorph baseline。
5. 输出 fixed / moving / warped / diff / flow / loss。
6. 再做 `lambda_smooth` 和 `integration_steps` 两个小消融。
