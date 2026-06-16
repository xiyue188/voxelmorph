# OASIS 2D Dice evaluation

Dice requires segmentation label maps. It measures anatomical label overlap, not image intensity similarity.

| Run | λ | int | pairs | Dice before | Dice after | NCC after | Folding |
|---|---:|---:|---:|---:|---:|---:|---:|
| oasis2d_lam0001 | 0.001 | 0 | 30 | 0.6164 +/- 0.0678 | 0.6518 +/- 0.0905 | 0.9399 +/- 0.0239 | 0.056610 +/- 0.022501 |
| oasis2d_baseline_lam001 | 0.01 | 0 | 30 | 0.6164 +/- 0.0678 | 0.6658 +/- 0.0832 | 0.9377 +/- 0.0205 | 0.020046 +/- 0.016916 |
| oasis2d_lam01 | 0.1 | 0 | 30 | 0.6164 +/- 0.0678 | 0.6818 +/- 0.0676 | 0.9245 +/- 0.0205 | 0.000452 +/- 0.001100 |
| oasis2d_int7_lam001 | 0.01 | 7 | 30 | 0.6164 +/- 0.0678 | 0.6770 +/- 0.1110 | 0.9571 +/- 0.0156 | 0.000006 +/- 0.000019 |
