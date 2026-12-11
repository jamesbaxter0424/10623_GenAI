# gm_full_val200_T0.8

200 blocks (val200), input `oracle`, 0 without prediction.
Buildings: 7031 predicted, 6868 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.237 | 0.193 - 0.276 |
| Building count (WD) | 0.074 | 0.066 - 0.117 |
| Footprint area (WD) | 0.285 | 0.225 - 0.343 |
| Width (WD) | 0.199 | 0.164 - 0.242 |
| Length (WD) | 0.169 | 0.136 - 0.208 |
| Height (WD) | 0.235 | 0.185 - 0.301 |
| Height step between touching buildings (WD) | 0.733 | 0.632 - 0.829 |
| Share of touching buildings (abs. error) | 0.228 | 0.200 - 0.252 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.045 | 0.039 - 0.051 |
| Coverage error (relative) | 0.204 | 0.181 - 0.223 |
| Volume error (relative) | 0.326 | 0.301 - 0.353 |
| Agreement with the input map, IoU (higher better) | 0.479 | 0.459 - 0.497 |
| Height class agrees with the input map (higher better) | 0.696 | 0.667 - 0.725 |
| Mean score used to pick checkpoints | 0.305 | 0.285 - 0.327 |
