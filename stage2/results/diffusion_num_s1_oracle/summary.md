# diffusion_num_s1_oracle

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 40072 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.481 | 0.429 - 0.563 |
| Building count (WD) | 0.372 | 0.340 - 0.403 |
| Footprint area (WD) | 0.340 | 0.313 - 0.369 |
| Width (WD) | 0.163 | 0.154 - 0.177 |
| Length (WD) | 0.193 | 0.173 - 0.215 |
| Height (WD) | 0.057 | 0.052 - 0.067 |
| Height step between touching buildings (WD) | 0.203 | 0.188 - 0.219 |
| Share of touching buildings (abs. error) | 0.204 | 0.191 - 0.219 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.041 | 0.038 - 0.043 |
| Volume error (relative) | 0.103 | 0.099 - 0.108 |
| Agreement with the input map, IoU (higher better) | 0.869 | 0.864 - 0.873 |
| Height class agrees with the input map (higher better) | 0.835 | 0.827 - 0.841 |
| Mean score used to pick checkpoints | 0.198 | 0.187 - 0.212 |
