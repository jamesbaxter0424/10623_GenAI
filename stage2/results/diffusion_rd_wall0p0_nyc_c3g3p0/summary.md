# diffusion_rd_wall0p0_nyc_c3g3p0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 36950 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.060 | 0.853 - 1.353 |
| Building count (WD) | 0.230 | 0.197 - 0.277 |
| Footprint area (WD) | 0.167 | 0.138 - 0.200 |
| Width (WD) | 0.134 | 0.118 - 0.154 |
| Length (WD) | 0.132 | 0.110 - 0.160 |
| Height (WD) | 0.062 | 0.050 - 0.081 |
| Height step between touching buildings (WD) | 0.225 | 0.177 - 0.276 |
| Share of touching buildings (abs. error) | 0.269 | 0.258 - 0.282 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 17.432 | 7.451 - 30.172 |
| Volume error (relative) | 124.431 | 47.544 - 220.703 |
| Agreement with the input map, IoU (higher better) | 0.864 | 0.861 - 0.868 |
| Height class agrees with the input map (higher better) | 0.810 | 0.800 - 0.818 |
| Mean score used to pick checkpoints | 0.257 | 0.230 - 0.294 |
