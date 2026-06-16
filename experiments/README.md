# Experiments

这个目录保存本项目的复现实验脚本、补充评估脚本和公开实验结果。原则是：

- `results/` 保留轻量公开结果，方便读者快速查看复现现象。
- `results/oasis2d_supplement/` 保留精选图表、补充评估表格和真实影像 panel，用于结果展示和复核。
- `outputs/`、模型权重、原始数据和完整 AutoDL 备份不进入 Git。

## 核心训练脚本

| 文件 | 用途 | 运行位置 |
|---|---|---|
| `smoke_vxm2d.py` | synthetic 2D 最小训练闭环 | 本地 CPU/GPU |
| `train_oasis2d.py` | Neurite-OASIS 2D 无监督配准训练 | AutoDL / GPU |
| `train_oasis3d_prelim.py` | 小规模 3D preliminary 实验 | AutoDL / 大显存 GPU |

### Smoke test

```bash
python experiments/smoke_vxm2d.py \
  --steps 120 \
  --out-dir outputs/smoke_vxm2d
```

### OASIS 2D baseline

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 0 \
  --out-dir outputs/oasis2d_baseline_lam001
```

### OASIS 2D SVF integration

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 7 \
  --out-dir outputs/oasis2d_int7_lam001
```

## 补充评估脚本

这些脚本默认读取：

```text
data/
outputs/oasis2d_lam0001/
outputs/oasis2d_baseline_lam001/
outputs/oasis2d_lam01/
outputs/oasis2d_int7_lam001/
```

每个 run 目录需要包含 `final.pt` 和 `summary.json`。

| 文件 | 输出 | 说明 |
|---|---|---|
| `eval_oasis2d_multipair.py` | `outputs/oasis2d_multipair_eval/` | 30 pair MSE/NCC/PSNR/folding 批量评估 |
| `eval_oasis2d_robustness.py` | `outputs/oasis2d_robustness_eval/` | identity/noise/gamma/invert/blur 强度扰动 |
| `eval_oasis2d_jacobian_distribution.py` | `outputs/oasis2d_jacobian_hist/` | Jacobian determinant 分布和 folding rate |
| `eval_oasis2d_dice.py` | `outputs/oasis2d_dice_eval_*` | 使用 seg4/seg24 标签做 Dice 离线评估 |

示例：

```bash
python experiments/eval_oasis2d_multipair.py \
  --data-root data \
  --runs-root outputs \
  --num-pairs 30 \
  --out-dir outputs/oasis2d_multipair_eval
```

```bash
python experiments/eval_oasis2d_dice.py \
  --data-root data \
  --runs-root outputs \
  --seg-name slice_seg24.nii.gz \
  --num-pairs 30 \
  --out-dir outputs/oasis2d_dice_eval_seg24
```

## 公开结果

### `results/oasis2d/`

保留四组 OASIS 2D single-pair 结果：

```text
oasis2d_lam0001/
oasis2d_baseline_lam001/
oasis2d_lam01/
oasis2d_int7_lam001/
oasis2d_jacobian_summary.csv
README.md
```

每个 run 目录包含：

```text
panel.png
loss_curve.png
flow_quiver.png
jacobian.png
summary.json
```

### `results/oasis2d_supplement/`

保留结果图和补充评估结果。核心表格包括：

```text
tables/oasis2d_metrics_enriched.csv
supplement/oasis2d_multipair_eval/summary_by_run.csv
supplement/oasis2d_robustness_eval/perturbation_summary.csv
supplement/oasis2d_jacobian_hist/jacobian_hist_summary.csv
supplement/oasis2d_dice_eval_seg4/dice_summary.csv
supplement/oasis2d_dice_eval_seg24/dice_summary.csv
```

## AutoDL 说明

公开仓库只保留根目录的 `setup_autodl.sh` 作为环境配置入口。更细的实例租用、备份恢复和临时运行记录不纳入版本控制。

AutoDL closeout 的核心原则是：**关机前必须先备份并在本地验证压缩包可读**。完整备份位于本机 `autodl_backups/`，不提交到 Git。

## 证据边界

- `results/oasis2d/` 的四组结果是固定 evaluation pair，适合说明训练链路和消融现象。
- `results/oasis2d_supplement/supplement/` 的 multi-pair / Dice 结果更适合支持统计趋势，但仍是 OASIS 2D slice-level evaluation。
- intensity perturbation 是 cross-contrast-like simulation，不是真实 CT-MRI 或 PET-MRI 跨模态实验。
- Dice 依赖 OASIS 2D 标签质量和标签粒度，不等价于完整 3D 多结构临床 benchmark。

