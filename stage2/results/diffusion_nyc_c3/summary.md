# diffusion_nyc_c3

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3.pkl`, 0 without prediction.
Buildings: 49443 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 2.127 | 1.764 - 2.567 |
| Building count (WD) | 0.796 | 0.728 - 0.866 |
| Footprint area (WD) | 0.504 | 0.470 - 0.540 |
| Width (WD) | 0.228 | 0.211 - 0.245 |
| Length (WD) | 0.335 | 0.303 - 0.369 |
| Height (WD) | 0.108 | 0.097 - 0.123 |
| Height step between touching buildings (WD) | 0.232 | 0.219 - 0.252 |
| Share of touching buildings (abs. error) | 0.302 | 0.288 - 0.317 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 22.188 | 7.615 - 41.354 |
| Volume error (relative) | 208.434 | 59.481 - 389.285 |
| Agreement with the input map, IoU (higher better) | 0.832 | 0.830 - 0.835 |
| Height class agrees with the input map (higher better) | 0.876 | 0.871 - 0.881 |
| Mean score used to pick checkpoints | 0.459 | 0.409 - 0.517 |
