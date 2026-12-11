# globalmapper_nyc_c3g3p0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 37576 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.094 | 0.881 - 1.388 |
| Building count (WD) | 0.264 | 0.232 - 0.317 |
| Footprint area (WD) | 0.373 | 0.337 - 0.411 |
| Width (WD) | 0.174 | 0.143 - 0.207 |
| Length (WD) | 0.306 | 0.283 - 0.333 |
| Height (WD) | 0.288 | 0.255 - 0.317 |
| Height step between touching buildings (WD) | 1.087 | 0.991 - 1.182 |
| Share of touching buildings (abs. error) | 0.295 | 0.283 - 0.307 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.032 | 0.030 - 0.035 |
| Coverage error (relative) | 12.963 | 5.831 - 21.852 |
| Volume error (relative) | 143.556 | 41.649 - 261.508 |
| Agreement with the input map, IoU (higher better) | 0.408 | 0.402 - 0.415 |
| Height class agrees with the input map (higher better) | 0.800 | 0.791 - 0.808 |
| Mean score used to pick checkpoints | 0.488 | 0.458 - 0.528 |
