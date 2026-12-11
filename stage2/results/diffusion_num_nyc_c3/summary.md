# diffusion_num_nyc_c3

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3.pkl`, 0 without prediction.
Buildings: 48877 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 2.073 | 1.721 - 2.505 |
| Building count (WD) | 0.771 | 0.707 - 0.839 |
| Footprint area (WD) | 0.498 | 0.465 - 0.533 |
| Width (WD) | 0.224 | 0.208 - 0.243 |
| Length (WD) | 0.332 | 0.303 - 0.364 |
| Height (WD) | 0.047 | 0.038 - 0.061 |
| Height step between touching buildings (WD) | 0.200 | 0.184 - 0.225 |
| Share of touching buildings (abs. error) | 0.286 | 0.273 - 0.301 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 21.079 | 7.244 - 39.258 |
| Volume error (relative) | 149.028 | 48.951 - 275.823 |
| Agreement with the input map, IoU (higher better) | 0.843 | 0.840 - 0.846 |
| Height class agrees with the input map (higher better) | 0.810 | 0.802 - 0.818 |
| Mean score used to pick checkpoints | 0.436 | 0.388 - 0.491 |
