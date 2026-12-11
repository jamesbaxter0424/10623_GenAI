# seed_rd_wall1p0_nyc_c3g3p0_s0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 40283 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.234 | 1.006 - 1.585 |
| Building count (WD) | 0.381 | 0.337 - 0.435 |
| Footprint area (WD) | 0.251 | 0.227 - 0.277 |
| Width (WD) | 0.113 | 0.110 - 0.121 |
| Length (WD) | 0.169 | 0.149 - 0.191 |
| Height (WD) | 0.066 | 0.058 - 0.084 |
| Height step between touching buildings (WD) | 0.212 | 0.176 - 0.250 |
| Share of touching buildings (abs. error) | 0.278 | 0.267 - 0.293 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 17.260 | 6.669 - 26.939 |
| Volume error (relative) | 123.501 | 40.330 - 200.880 |
| Agreement with the input map, IoU (higher better) | 0.864 | 0.861 - 0.867 |
| Height class agrees with the input map (higher better) | 0.819 | 0.805 - 0.828 |
| Mean score used to pick checkpoints | 0.286 | 0.258 - 0.327 |
