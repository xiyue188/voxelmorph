# OASIS 2D Reproduction Results

This folder keeps lightweight, public-facing artifacts from the OASIS 2D reproduction runs.
Model weights, raw data, full training logs, and downloaded archives are intentionally excluded.

## Experimental Setting

```text
Dataset: Neurite-OASIS 2D
Number of images: 414
Task: scan-to-scan deformable registration
Image size: 128 x 128
Model: VxmPairwise, 2D U-Net backbone
Loss: MSE(warped, fixed) + lambda_smooth * smoothness(displacement)
Optimizer: Adam
Learning rate: 1e-3
Batch size: 8
Steps: 1000
Hardware: AutoDL RTX 4090
```

The reported metrics are measured on one fixed evaluation pair:

```text
data/OASIS_OAS1_0001_MR1/slice_norm.nii.gz
data/OASIS_OAS1_0002_MR1/slice_norm.nii.gz
```

They are useful for checking the reproduction pipeline and comparing controlled ablations, but
they are not a full held-out test-set average.

## Metrics

| Run | MSE before | MSE after | PSNR before | PSNR after | NCC before | NCC after | Jac min | Jac mean | Folding rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lambda=0.001, int=0 | 0.01988 | 0.00544 | 17.02 | 22.65 | 0.8315 | 0.9493 | -12.1971 | 1.0204 | 0.062561 |
| lambda=0.01, int=0 | 0.01988 | 0.00676 | 17.02 | 21.70 | 0.8315 | 0.9399 | -1.7743 | 0.9974 | 0.024719 |
| lambda=0.1, int=0 | 0.01988 | 0.00896 | 17.02 | 20.48 | 0.8315 | 0.9241 | 0.0298 | 0.9991 | 0.000000 |
| lambda=0.01, int=7 | 0.01988 | 0.00468 | 17.02 | 23.29 | 0.8315 | 0.9561 | 0.0355 | 0.9986 | 0.000000 |

## Artifacts

Each run folder contains:

```text
panel.png        Fixed / Moving / Warped / residual-before / residual-after
loss_curve.png   total loss, image loss, weighted smoothness loss
flow_quiver.png  predicted displacement field
jacobian.png     Jacobian determinant heatmap for the evaluation pair
summary.json     scalar metrics and run configuration
```

`oasis2d_jacobian_summary.csv` stores the Jacobian and folding-rate table.

## Interpretation Notes

- Smaller `lambda_smooth` improves image similarity in this evaluation pair, but can produce
  less regular deformation fields.
- `lambda=0.001` has the best image similarity among `integration_steps=0` runs, but also has
  a non-zero folding rate.
- `lambda=0.1` is more conservative: image similarity is weaker, but folding rate is zero here.
- `integration_steps=7` gives the best image similarity and zero folding rate on this pair,
  but this should be validated on more pairs before making a stronger claim.
