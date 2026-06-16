# 补充实验结果汇总

这份摘要用于 结果说明和研究记录。它整合了 `autodl_results/` 中新下载的补充实验结果，并区分“结果支持什么”和“还不能说明什么”。

## 1. 为什么补这些实验

前面的 OASIS 2D 主结果主要证明了训练链路、single-pair 可视化和基础消融。补充实验的目标是回答四个更接近结果分析问题：

| 维度 | 问题 | 实验 |
|---|---|---|
| 稳定性 | single pair 结果是否偶然？ | 30 pair multi-pair evaluation |
| 鲁棒性 | 强度分布变化后模型是否稳定？ | noise、gamma、invert、blur 扰动 |
| 可信性 | 形变是否产生局部 folding？ | Jacobian distribution / folding rate |
| 解剖一致性 | 解剖结构标签是否更重叠？ | seg4/seg24 Dice evaluation |

## 2. Multi-pair evaluation

30 对随机 OASIS 2D moving/fixed pair 的均值和标准差如下：

| Run | MSE after | NCC after | PSNR after | Folding rate |
|---|---:|---:|---:|---:|
| lambda=0.001, int=0 | 0.01390 ± 0.01234 | 0.9326 ± 0.0258 | 20.12 ± 3.69 | 0.065788 ± 0.026025 |
| lambda=0.01, int=0 | 0.01465 ± 0.01237 | 0.9316 ± 0.0224 | 19.77 ± 3.55 | 0.024819 ± 0.016134 |
| lambda=0.1, int=0 | 0.01750 ± 0.01355 | 0.9193 ± 0.0219 | 18.79 ± 3.30 | 0.000694 ± 0.001493 |
| lambda=0.01, int=7 | 0.01076 ± 0.01065 | 0.9476 ± 0.0231 | 21.45 ± 3.84 | 0.000008 ± 0.000021 |

可说明结论：

`integration_steps=7` 在 multi-pair 上取得最低 MSE、最高 NCC/PSNR 和接近 0 的 folding rate。这个结果比 single-pair 更有说服力，说明 SVF integration 在当前 2D 设置下不仅是单例有效。

边界：

这仍然是 2D slice-level evaluation，不是完整 3D volume benchmark。

## 3. Robustness simulation

扰动包括 identity、noise、gamma_dark、gamma_bright、invert、blur。关键观察如下：

| Perturbation | baseline NCC after | int7 NCC after | baseline folding | int7 folding |
|---|---:|---:|---:|---:|
| identity | 0.9343 | 0.9531 | 0.01918 | 0.00004 |
| noise | 0.9095 | 0.9315 | 0.01832 | 0.00002 |
| gamma_dark | 0.9034 | 0.9182 | 0.02449 | 0.00006 |
| gamma_bright | 0.9239 | 0.9363 | 0.03307 | 0.00009 |
| invert | -0.0676 | 0.1651 | 0.20505 | 0.01964 |
| blur | 0.9400 | 0.9552 | 0.01382 | 0.00001 |

可说明结论：

在多数强度扰动下，SVF-int7 比 baseline 更稳定，尤其 folding rate 明显更低。强度反相 `invert` 会显著破坏 MSE-based 配准，说明当前同模态 MSE 训练对强 contrast shift 仍然敏感。

边界：

这是 cross-contrast-like simulation，不是真实 CT-MRI 或 PET-MRI 跨模态实验。它只能作为后续 SynthMorph、NCC/MI/MIND similarity 的动机。

## 4. Jacobian distribution

| Run | Folding rate | Jacobian std | p05 | p95 | Median |
|---|---:|---:|---:|---:|---:|
| lambda=0.001, int=0 | 0.054889 | 1.0431 | -0.0311 | 2.3774 | 0.9841 |
| lambda=0.01, int=0 | 0.018152 | 0.5875 | 0.2252 | 1.9360 | 0.9797 |
| lambda=0.1, int=0 | 0.000521 | 0.2566 | 0.6310 | 1.4012 | 0.9862 |
| lambda=0.01, int=7 | 0.000012 | 0.6265 | 0.2700 | 1.8518 | 0.9875 |

可说明结论：

弱正则的形变分布最宽，并产生较多负 Jacobian；强正则让分布更集中；SVF-int7 不是最保守，但能在保持配准能力的同时显著降低 folding。

边界：

Jacobian/folding 是形变拓扑合理性的必要检查之一，但不能替代临床解剖评价。

## 5. Dice evaluation

Dice 使用 OASIS 2D 中的 segmentation label：

- `slice_seg4.nii.gz`
- `slice_seg24.nii.gz`

结果：

| Run | seg4 Dice after | seg24 Dice after | Folding rate |
|---|---:|---:|---:|
| lambda=0.001, int=0 | 0.6518 ± 0.0905 | 0.5163 ± 0.1071 | 0.056610 ± 0.022501 |
| lambda=0.01, int=0 | 0.6658 ± 0.0832 | 0.5422 ± 0.0981 | 0.020046 ± 0.016916 |
| lambda=0.1, int=0 | 0.6818 ± 0.0676 | 0.5765 ± 0.0907 | 0.000452 ± 0.001100 |
| lambda=0.01, int=7 | 0.6770 ± 0.1110 | 0.5528 ± 0.1218 | 0.000006 ± 0.000019 |

可说明结论：

`lambda=0.1` 在 seg4 和 seg24 Dice 上最高，说明结构级指标可能偏好更保守、更平滑的形变；`int7` 在 Dice 上接近强正则结果，同时 folding 更接近 0，图像相似度也更强。

边界：

Dice 依赖标签质量和标签粒度。seg4/seg24 结果可作为结构级补充评估，但不能直接等同于完整 3D 多结构临床 benchmark。

## 6. 建议结论

最稳妥的总述：

```text
我完成了 OASIS 2D 无监督配准的训练闭环、lambda_smooth 消融、SVF integration 对比，并进一步补充了 30-pair 批量评估、强度扰动鲁棒性、Jacobian 分布和 Dice 结构级评估。结果显示，SVF-int7 在当前 2D 设置下具有更好的图像相似度和接近零的 folding；强正则在 Dice 上更保守、更稳定。这说明医学配准不能只看 MSE/NCC，还需要同时关注结构重叠和形变拓扑可信性。
```

不能说的过头话：

```text
不要说已经完成完整 3D VoxelMorph benchmark。
不要说已经解决跨模态配准。
不要说 Mamba 已经证明优于 U-Net。
不要说 Dice 结果代表所有解剖结构和所有数据集。
```

## 7. 真实影像 panel 推荐

柱状图和表格负责说明统计趋势，真实影像 panel 负责说明配准结果在空间上是什么样。建议正文只放 2-4 张，其他放附录。

推荐正文图：

```text
experiments/results/oasis2d_supplement/figures/23_multipair_int7_representative_pairs.png
experiments/results/oasis2d_supplement/figures/24_robustness_identity_invert_visual_comparison.png
experiments/results/oasis2d_supplement/figures/27_dice_seg4_controlled_four_runs_pair00.png
experiments/results/oasis2d_supplement/figures/28_dice_seg24_controlled_four_runs_pair00.png
```

推荐附录图：

```text
experiments/results/oasis2d_supplement/figures/25_dice_segmentation_representative_panels.png
experiments/results/oasis2d_supplement/figures/26_supplement_visual_appendix_contact_sheet.png
```

讲法：

```text
multi-pair panel 用来说明 30 pair 统计结果背后有真实影像证据。
robustness panel 用 identity 和 invert 对比说明：正常同模态输入下能配准，但强度反相会暴露 MSE similarity 的边界。
Dice controlled panels 用来说明在同一 pair、同一 segmentation label 下，四组 registration setting 的可视化差异。
Dice representative panel 可放附录，用来解释 seg4 与 seg24 的标签粒度差异。
```
