# rule_nyc_c3g3p0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 36390 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.126 | 0.896 - 1.446 |
| Building count (WD) | 0.205 | 0.165 - 0.257 |
| Footprint area (WD) | 0.210 | 0.185 - 0.241 |
| Width (WD) | 0.402 | 0.375 - 0.434 |
| Length (WD) | 0.333 | 0.309 - 0.361 |
| Height (WD) | 0.172 | 0.144 - 0.207 |
| Height step between touching buildings (WD) | 0.356 | 0.304 - 0.402 |
| Share of touching buildings (abs. error) | 0.330 | 0.314 - 0.346 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.010 | 0.009 - 0.010 |
| Coverage error (relative) | 18.863 | 8.124 - 32.245 |
| Volume error (relative) | 209.718 | 63.232 - 388.920 |
| Agreement with the input map, IoU (higher better) | 0.830 | 0.828 - 0.833 |
| Height class agrees with the input map (higher better) | 0.877 | 0.871 - 0.881 |
| Mean score used to pick checkpoints | 0.346 | 0.316 - 0.385 |
