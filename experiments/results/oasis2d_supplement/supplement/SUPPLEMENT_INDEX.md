# 补充实验结果索引

这些结果来自新一轮 AutoDL 补充实验，已从 `autodl_results/` 整合到 `experiments/results/oasis2d_supplement/`。这一批结果的作用是把前面的 single-pair 复现推进到更完整的评估：多 pair 稳定性、强度扰动鲁棒性、Jacobian 分布可信性、Dice 结构级评估。

## 推荐结果图

- `figures/17_multipair_evaluation.png`  
  30 对 OASIS 2D random pairs 的 MSE、NCC、PSNR、folding rate 均值与标准差。
- `figures/18_robustness_perturbation.png`  
  baseline 与 SVF-int7 在 noise、gamma、invert、blur 扰动下的鲁棒性对比。
- `figures/19_dice_segmentation_eval.png`  
  seg4 与 seg24 标签下的 Dice before/after 对比，并附 folding rate。
- `figures/20_jacobian_distribution_summary.png`  
  Jacobian determinant 的 folding rate、std、p05-p95 区间概览。
- `figures/21_jacobian_histograms_autodl.png`  
  AutoDL 生成的 Jacobian determinant histogram 原图。
- `figures/22_supplement_result_gallery.png`  
  multi-pair、扰动鲁棒性、Dice panel 的精选可视化拼图。
- `figures/23_multipair_int7_representative_pairs.png`  
  从 multi-pair 评估中挑出的 3 个 SVF-int7 真实 pair，可用于展示 Fixed / Moving / Warped / residual 的直观变化。
- `figures/24_robustness_identity_invert_visual_comparison.png`  
  identity 与 intensity inversion 的 baseline / SVF-int7 可视化对比，用于说明 MSE similarity 在强 contrast shift 下的边界。
- `figures/25_dice_segmentation_representative_panels.png`  
  seg4 与 seg24 的 segmentation 可视化，展示 moving label 被同一 deformation field warp 后如何与 fixed label 比较。
- `figures/26_supplement_visual_appendix_contact_sheet.png`  
  真实实验 panel 的附录拼图，适合放在备选页或答辩问答页。
- `figures/27_dice_seg4_controlled_four_runs_pair00.png`  
  固定 pair00 和 seg4 标签，只改变四组 registration 设置，适合做严格控制变量的 Dice 可视化对比。
- `figures/28_dice_seg24_controlled_four_runs_pair00.png`  
  固定 pair00 和 seg24 标签，只改变四组 registration 设置，适合做严格控制变量的 Dice 可视化对比。

## 原始输出目录

```text
experiments/results/oasis2d_supplement/supplement/
  oasis2d_multipair_eval/
  oasis2d_robustness_eval/
  oasis2d_jacobian_hist/
  oasis2d_dice_eval_seg4/
  oasis2d_dice_eval_seg24/
```

## 关键结果摘要

### Multi-pair evaluation

30 对随机 moving/fixed pair 上，`integration_steps=7, lambda=0.01` 在图像相似度上最好，同时 folding rate 接近 0：

| Run | MSE after | NCC after | PSNR after | Folding rate |
|---|---:|---:|---:|---:|
| lambda=0.001, int=0 | 0.01390 ± 0.01234 | 0.9326 ± 0.0258 | 20.12 ± 3.69 | 0.065788 ± 0.026025 |
| lambda=0.01, int=0 | 0.01465 ± 0.01237 | 0.9316 ± 0.0224 | 19.77 ± 3.55 | 0.024819 ± 0.016134 |
| lambda=0.1, int=0 | 0.01750 ± 0.01355 | 0.9193 ± 0.0219 | 18.79 ± 3.30 | 0.000694 ± 0.001493 |
| lambda=0.01, int=7 | 0.01076 ± 0.01065 | 0.9476 ± 0.0231 | 21.45 ± 3.84 | 0.000008 ± 0.000021 |

### Dice evaluation

Dice 是结构标签层面的评估，需要 segmentation label。当前使用 `slice_seg4.nii.gz` 和 `slice_seg24.nii.gz`：

| Run | seg4 Dice after | seg24 Dice after | Folding rate |
|---|---:|---:|---:|
| lambda=0.001, int=0 | 0.6518 ± 0.0905 | 0.5163 ± 0.1071 | 0.056610 ± 0.022501 |
| lambda=0.01, int=0 | 0.6658 ± 0.0832 | 0.5422 ± 0.0981 | 0.020046 ± 0.016916 |
| lambda=0.1, int=0 | 0.6818 ± 0.0676 | 0.5765 ± 0.0907 | 0.000452 ± 0.001100 |
| lambda=0.01, int=7 | 0.6770 ± 0.1110 | 0.5528 ± 0.1218 | 0.000006 ± 0.000019 |

解释重点：`lambda=0.1` 在 Dice 上最高，说明“图像相似度最好”和“结构标签最对齐”不完全等价；`int7` 的主要优势是相似度更高且 folding 近乎为零。

### Jacobian distribution

| Run | Folding rate | Jacobian std | Jacobian median |
|---|---:|---:|---:|
| lambda=0.001, int=0 | 0.054889 | 1.0431 | 0.9841 |
| lambda=0.01, int=0 | 0.018152 | 0.5875 | 0.9797 |
| lambda=0.1, int=0 | 0.000521 | 0.2566 | 0.9862 |
| lambda=0.01, int=7 | 0.000012 | 0.6265 | 0.9875 |

解释重点：弱正则 `lambda=0.001` 的 Jacobian 分布更宽且 folding 更多；强正则 `lambda=0.1` 分布最集中；SVF-int7 在保持较强形变能力的同时显著降低 folding。

### Robustness simulation

强度扰动评估不是正式跨模态实验，只是低成本模拟 contrast shift。结果显示：

- identity/noise/gamma/blur 下，SVF-int7 的 NCC 通常高于 baseline，MSE 通常更低，folding rate 接近 0。
- invert 强度反相会显著破坏 MSE-based 配准：baseline NCC after 为 -0.0676，SVF-int7 为 0.1651，二者都远低于正常同模态输入。
- 这个结果支持后续讨论 local NCC、MI、MIND、SynthMorph 或合成 contrast 训练，但不能直接声称已经解决跨模态配准。

## 证据边界

这些结果仍是 OASIS 2D slice-level evaluation，不等价于完整 3D volume benchmark。

Dice 评估只说明当前 2D slice label 上的结构重叠变化，不等价于完整 3D anatomical label benchmark。

强度扰动实验是模拟，不是真实 CT-MRI 或 PET-MRI 数据集实验。
