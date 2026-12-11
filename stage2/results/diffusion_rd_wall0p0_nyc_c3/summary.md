# diffusion_rd_wall0p0_nyc_c3

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3.pkl`, 0 without prediction.
Buildings: 39017 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.393 | 1.132 - 1.744 |
| Building count (WD) | 0.324 | 0.282 - 0.376 |
| Footprint area (WD) | 0.204 | 0.175 - 0.234 |
| Width (WD) | 0.136 | 0.125 - 0.151 |
| Length (WD) | 0.166 | 0.141 - 0.194 |
| Height (WD) | 0.054 | 0.043 - 0.070 |
| Height step between touching buildings (WD) | 0.178 | 0.149 - 0.224 |
| Share of touching buildings (abs. error) | 0.256 | 0.245 - 0.266 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 21.377 | 7.335 - 39.774 |
| Volume error (relative) | 148.098 | 48.258 - 274.375 |
| Agreement with the input map, IoU (higher better) | 0.853 | 0.851 - 0.856 |
| Height class agrees with the input map (higher better) | 0.801 | 0.792 - 0.810 |
| Mean score used to pick checkpoints | 0.296 | 0.261 - 0.341 |
