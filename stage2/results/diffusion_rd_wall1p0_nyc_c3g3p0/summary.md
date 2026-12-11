# diffusion_rd_wall1p0_nyc_c3g3p0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 40424 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.231 | 1.008 - 1.570 |
| Building count (WD) | 0.387 | 0.347 - 0.441 |
| Footprint area (WD) | 0.265 | 0.233 - 0.297 |
| Width (WD) | 0.116 | 0.111 - 0.125 |
| Length (WD) | 0.176 | 0.151 - 0.205 |
| Height (WD) | 0.066 | 0.054 - 0.086 |
| Height step between touching buildings (WD) | 0.214 | 0.176 - 0.262 |
| Share of touching buildings (abs. error) | 0.276 | 0.263 - 0.289 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 17.387 | 7.416 - 30.105 |
| Volume error (relative) | 123.131 | 47.162 - 218.463 |
| Agreement with the input map, IoU (higher better) | 0.862 | 0.860 - 0.866 |
| Height class agrees with the input map (higher better) | 0.819 | 0.809 - 0.826 |
| Mean score used to pick checkpoints | 0.288 | 0.260 - 0.331 |
