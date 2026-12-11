# diffusion_num_s1_nyc_c3g3p0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 48682 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.492 | 1.274 - 1.752 |
| Building count (WD) | 0.762 | 0.705 - 0.825 |
| Footprint area (WD) | 0.566 | 0.530 - 0.604 |
| Width (WD) | 0.268 | 0.247 - 0.291 |
| Length (WD) | 0.369 | 0.337 - 0.407 |
| Height (WD) | 0.057 | 0.047 - 0.071 |
| Height step between touching buildings (WD) | 0.261 | 0.236 - 0.292 |
| Share of touching buildings (abs. error) | 0.291 | 0.275 - 0.305 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 3.510 | 1.894 - 5.392 |
| Volume error (relative) | 23.687 | 11.931 - 37.683 |
| Agreement with the input map, IoU (higher better) | 0.689 | 0.679 - 0.697 |
| Height class agrees with the input map (higher better) | 0.800 | 0.790 - 0.808 |
| Mean score used to pick checkpoints | 0.406 | 0.376 - 0.439 |
