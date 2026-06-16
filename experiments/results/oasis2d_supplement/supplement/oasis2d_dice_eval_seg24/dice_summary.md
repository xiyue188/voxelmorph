# OASIS 2D Dice evaluation

Dice requires segmentation label maps. It measures anatomical label overlap, not image intensity similarity.

| Run | λ | int | pairs | Dice before | Dice after | NCC after | Folding |
|---|---:|---:|---:|---:|---:|---:|---:|
| oasis2d_lam0001 | 0.001 | 0 | 30 | 0.5256 +/- 0.0869 | 0.5163 +/- 0.1071 | 0.9399 +/- 0.0239 | 0.056610 +/- 0.022501 |
| oasis2d_baseline_lam001 | 0.01 | 0 | 30 | 0.5256 +/- 0.0869 | 0.5422 +/- 0.0981 | 0.9377 +/- 0.0205 | 0.020046 +/- 0.016916 |
| oasis2d_lam01 | 0.1 | 0 | 30 | 0.5256 +/- 0.0869 | 0.5765 +/- 0.0907 | 0.9245 +/- 0.0205 | 0.000452 +/- 0.001100 |
| oasis2d_int7_lam001 | 0.01 | 7 | 30 | 0.5256 +/- 0.0869 | 0.5528 +/- 0.1218 | 0.9571 +/- 0.0156 | 0.000006 +/- 0.000019 |
