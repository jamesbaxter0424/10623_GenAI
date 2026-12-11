# seed_rd_wall0p0_nyc_c3g3p0_s3

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 37311 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.117 | 0.933 - 1.470 |
| Building count (WD) | 0.246 | 0.217 - 0.301 |
| Footprint area (WD) | 0.179 | 0.161 - 0.201 |
| Width (WD) | 0.129 | 0.114 - 0.146 |
| Length (WD) | 0.146 | 0.125 - 0.170 |
| Height (WD) | 0.064 | 0.051 - 0.088 |
| Height step between touching buildings (WD) | 0.222 | 0.189 - 0.276 |
| Share of touching buildings (abs. error) | 0.268 | 0.254 - 0.282 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 17.202 | 5.272 - 26.254 |
| Volume error (relative) | 127.860 | 32.834 - 213.173 |
| Agreement with the input map, IoU (higher better) | 0.865 | 0.862 - 0.869 |
| Height class agrees with the input map (higher better) | 0.810 | 0.801 - 0.819 |
| Mean score used to pick checkpoints | 0.264 | 0.241 - 0.303 |
