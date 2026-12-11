# rule_nyc_c3

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3.pkl`, 0 without prediction.
Buildings: 38535 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.497 | 1.194 - 1.891 |
| Building count (WD) | 0.302 | 0.258 - 0.357 |
| Footprint area (WD) | 0.236 | 0.208 - 0.269 |
| Width (WD) | 0.396 | 0.373 - 0.424 |
| Length (WD) | 0.351 | 0.329 - 0.380 |
| Height (WD) | 0.172 | 0.145 - 0.207 |
| Height step between touching buildings (WD) | 0.323 | 0.274 - 0.371 |
| Share of touching buildings (abs. error) | 0.319 | 0.305 - 0.335 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.009 | 0.008 - 0.009 |
| Coverage error (relative) | 23.056 | 8.210 - 42.752 |
| Volume error (relative) | 210.284 | 80.105 - 373.992 |
| Agreement with the input map, IoU (higher better) | 0.825 | 0.823 - 0.828 |
| Height class agrees with the input map (higher better) | 0.882 | 0.878 - 0.885 |
| Mean score used to pick checkpoints | 0.390 | 0.351 - 0.439 |
