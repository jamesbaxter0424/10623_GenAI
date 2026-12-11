# seed_rd_wall0p0_nyc_c3g3p0_s1

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 36960 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.057 | 0.836 - 1.390 |
| Building count (WD) | 0.231 | 0.201 - 0.281 |
| Footprint area (WD) | 0.168 | 0.148 - 0.193 |
| Width (WD) | 0.130 | 0.116 - 0.149 |
| Length (WD) | 0.127 | 0.107 - 0.154 |
| Height (WD) | 0.060 | 0.047 - 0.081 |
| Height step between touching buildings (WD) | 0.222 | 0.175 - 0.264 |
| Share of touching buildings (abs. error) | 0.273 | 0.261 - 0.285 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 19.808 | 8.314 - 27.403 |
| Volume error (relative) | 145.581 | 58.091 - 208.469 |
| Agreement with the input map, IoU (higher better) | 0.863 | 0.859 - 0.867 |
| Height class agrees with the input map (higher better) | 0.805 | 0.795 - 0.813 |
| Mean score used to pick checkpoints | 0.256 | 0.229 - 0.297 |
