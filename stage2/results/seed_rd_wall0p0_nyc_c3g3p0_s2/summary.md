# seed_rd_wall0p0_nyc_c3g3p0_s2

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 36778 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.020 | 0.811 - 1.316 |
| Building count (WD) | 0.222 | 0.195 - 0.273 |
| Footprint area (WD) | 0.169 | 0.147 - 0.193 |
| Width (WD) | 0.135 | 0.116 - 0.158 |
| Length (WD) | 0.132 | 0.109 - 0.152 |
| Height (WD) | 0.063 | 0.051 - 0.079 |
| Height step between touching buildings (WD) | 0.235 | 0.197 - 0.277 |
| Share of touching buildings (abs. error) | 0.266 | 0.248 - 0.278 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 15.360 | 4.767 - 24.007 |
| Volume error (relative) | 99.680 | 25.771 - 160.404 |
| Agreement with the input map, IoU (higher better) | 0.864 | 0.861 - 0.867 |
| Height class agrees with the input map (higher better) | 0.813 | 0.799 - 0.823 |
| Mean score used to pick checkpoints | 0.253 | 0.227 - 0.285 |
