# OASIS 2D Supplementary Results

This directory stores lightweight public artifacts from supplementary OASIS 2D evaluations. It complements `experiments/results/oasis2d/`, which contains the four single-pair reproduction runs.

The files here are result records, not raw datasets or model checkpoints. Raw data, weights, logs, and AutoDL backups are intentionally excluded.

## Directory Layout

```text
figures/              selected summary figures and representative image panels
selected_results/     copied single-pair panels, curves, Jacobian maps, summaries
supplement/           multi-pair, robustness, Jacobian distribution, Dice outputs
tables/               CSV and Markdown metric tables
```

## Summary Figures

| Figure | Content |
|---|---|
| `figures/17_multipair_evaluation.png` | 30-pair MSE, NCC, PSNR, folding-rate summary |
| `figures/18_robustness_perturbation.png` | intensity perturbation robustness summary |
| `figures/07_folding_tradeoff.png` | NCC-vs-folding trade-off for deformation risk inspection |
| `figures/10_jacobian_montage.png` | single-pair Jacobian determinant heatmap montage |
| `figures/20_jacobian_distribution_summary.png` | Jacobian distribution and folding-rate summary |
| `figures/23_multipair_int7_representative_pairs.png` | representative SVF-int7 registration panels |
| `figures/24_robustness_identity_invert_visual_comparison.png` | identity vs invert visual comparison |
| `figures/27_dice_seg4_controlled_four_runs_pair00.png` | controlled seg4 Dice visualization |
| `figures/28_dice_seg24_controlled_four_runs_pair00.png` | controlled seg24 Dice visualization |

## Tables

| File | Content |
|---|---|
| `tables/oasis2d_metrics_enriched.csv` | single-pair four-run metrics |
| `supplement/oasis2d_multipair_eval/summary_by_run.csv` | 30-pair aggregate metrics |
| `supplement/oasis2d_robustness_eval/perturbation_summary.csv` | intensity perturbation aggregate metrics |
| `supplement/oasis2d_jacobian_hist/jacobian_hist_summary.csv` | Jacobian distribution statistics |
| `supplement/oasis2d_dice_eval_seg4/dice_summary.csv` | seg4 Dice summary |
| `supplement/oasis2d_dice_eval_seg24/dice_summary.csv` | seg24 Dice summary |

## Evidence Boundaries

- These results are OASIS 2D slice-level evaluations, not a full 3D volume benchmark.
- The intensity perturbation experiment is a cross-contrast-like simulation, not a real CT-MRI or PET-MRI multimodal registration experiment.
- Dice depends on available OASIS 2D segmentation labels and label granularity.
- Jacobian folding evaluates deformation regularity, but it does not replace anatomical or downstream clinical evaluation.
