# diffusion_num_nyc_c3g3p0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 47286 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.719 | 1.415 - 2.149 |
| Building count (WD) | 0.698 | 0.644 - 0.766 |
| Footprint area (WD) | 0.460 | 0.429 - 0.496 |
| Width (WD) | 0.189 | 0.175 - 0.211 |
| Length (WD) | 0.301 | 0.271 - 0.336 |
| Height (WD) | 0.051 | 0.042 - 0.067 |
| Height step between touching buildings (WD) | 0.240 | 0.210 - 0.276 |
| Share of touching buildings (abs. error) | 0.301 | 0.284 - 0.317 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 17.271 | 7.390 - 29.964 |
| Volume error (relative) | 124.471 | 48.513 - 222.685 |
| Agreement with the input map, IoU (higher better) | 0.854 | 0.851 - 0.857 |
| Height class agrees with the input map (higher better) | 0.818 | 0.809 - 0.825 |
| Mean score used to pick checkpoints | 0.388 | 0.350 - 0.442 |
