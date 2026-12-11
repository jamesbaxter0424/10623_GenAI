# seed_rd_wall1p0_nyc_c3g3p0_s2

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 40188 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.189 | 0.956 - 1.525 |
| Building count (WD) | 0.377 | 0.345 - 0.423 |
| Footprint area (WD) | 0.265 | 0.242 - 0.291 |
| Width (WD) | 0.117 | 0.111 - 0.126 |
| Length (WD) | 0.176 | 0.153 - 0.197 |
| Height (WD) | 0.069 | 0.055 - 0.085 |
| Height step between touching buildings (WD) | 0.221 | 0.187 - 0.264 |
| Share of touching buildings (abs. error) | 0.277 | 0.258 - 0.293 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 15.336 | 4.767 - 23.949 |
| Volume error (relative) | 98.333 | 25.633 - 157.956 |
| Agreement with the input map, IoU (higher better) | 0.861 | 0.858 - 0.865 |
| Height class agrees with the input map (higher better) | 0.823 | 0.808 - 0.830 |
| Mean score used to pick checkpoints | 0.285 | 0.256 - 0.323 |
