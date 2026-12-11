# seed_rd_wall1p0_nyc_c3g3p0_s1

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 40523 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.238 | 0.975 - 1.595 |
| Building count (WD) | 0.392 | 0.358 - 0.452 |
| Footprint area (WD) | 0.270 | 0.247 - 0.302 |
| Width (WD) | 0.121 | 0.113 - 0.129 |
| Length (WD) | 0.172 | 0.149 - 0.201 |
| Height (WD) | 0.064 | 0.051 - 0.089 |
| Height step between touching buildings (WD) | 0.210 | 0.172 - 0.245 |
| Share of touching buildings (abs. error) | 0.280 | 0.264 - 0.295 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 19.749 | 8.308 - 27.325 |
| Volume error (relative) | 143.249 | 57.177 - 205.076 |
| Agreement with the input map, IoU (higher better) | 0.861 | 0.857 - 0.865 |
| Height class agrees with the input map (higher better) | 0.814 | 0.803 - 0.819 |
| Mean score used to pick checkpoints | 0.290 | 0.262 - 0.338 |
