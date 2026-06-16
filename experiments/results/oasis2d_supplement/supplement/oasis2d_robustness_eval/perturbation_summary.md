# OASIS 2D intensity robustness evaluation

This is a perturbation simulation, not a real cross-modality benchmark.

| Run | Perturbation | pairs | MSE after | NCC after | Folding rate |
|---|---|---:|---:|---:|---:|
| oasis2d_baseline_lam001 | identity | 20 | 0.00988 +/- 0.00743 | 0.9343 +/- 0.0299 | 0.019183 +/- 0.018900 |
| oasis2d_baseline_lam001 | noise | 20 | 0.01201 +/- 0.00737 | 0.9095 +/- 0.0299 | 0.018320 +/- 0.017837 |
| oasis2d_baseline_lam001 | gamma_dark | 20 | 0.02193 +/- 0.01723 | 0.9034 +/- 0.0240 | 0.024487 +/- 0.014365 |
| oasis2d_baseline_lam001 | gamma_bright | 20 | 0.01382 +/- 0.00828 | 0.9239 +/- 0.0328 | 0.033069 +/- 0.025674 |
| oasis2d_baseline_lam001 | invert | 20 | 0.32488 +/- 0.02216 | -0.0676 +/- 0.0800 | 0.205048 +/- 0.018810 |
| oasis2d_baseline_lam001 | blur | 20 | 0.00958 +/- 0.00762 | 0.9400 +/- 0.0226 | 0.013824 +/- 0.014945 |
| oasis2d_int7_lam001 | identity | 20 | 0.00680 +/- 0.00564 | 0.9531 +/- 0.0243 | 0.000037 +/- 0.000092 |
| oasis2d_int7_lam001 | noise | 20 | 0.00857 +/- 0.00524 | 0.9315 +/- 0.0251 | 0.000024 +/- 0.000061 |
| oasis2d_int7_lam001 | gamma_dark | 20 | 0.01780 +/- 0.01609 | 0.9182 +/- 0.0257 | 0.000064 +/- 0.000172 |
| oasis2d_int7_lam001 | gamma_bright | 20 | 0.00854 +/- 0.00360 | 0.9363 +/- 0.0296 | 0.000095 +/- 0.000217 |
| oasis2d_int7_lam001 | invert | 20 | 0.22089 +/- 0.02684 | 0.1651 +/- 0.0773 | 0.019641 +/- 0.001305 |
| oasis2d_int7_lam001 | blur | 20 | 0.00699 +/- 0.00610 | 0.9552 +/- 0.0172 | 0.000009 +/- 0.000030 |
