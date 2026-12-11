# diffusion_rd_wall1p0_nyc_c3

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3.pkl`, 0 without prediction.
Buildings: 42437 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.605 | 1.316 - 1.973 |
| Building count (WD) | 0.479 | 0.429 - 0.539 |
| Footprint area (WD) | 0.306 | 0.277 - 0.337 |
| Width (WD) | 0.145 | 0.140 - 0.155 |
| Length (WD) | 0.211 | 0.185 - 0.240 |
| Height (WD) | 0.058 | 0.046 - 0.073 |
| Height step between touching buildings (WD) | 0.173 | 0.153 - 0.205 |
| Share of touching buildings (abs. error) | 0.266 | 0.256 - 0.279 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 21.264 | 7.295 - 39.568 |
| Volume error (relative) | 146.242 | 47.932 - 271.058 |
| Agreement with the input map, IoU (higher better) | 0.851 | 0.849 - 0.854 |
| Height class agrees with the input map (higher better) | 0.811 | 0.802 - 0.819 |
| Mean score used to pick checkpoints | 0.338 | 0.300 - 0.387 |
