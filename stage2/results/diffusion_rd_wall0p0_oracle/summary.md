# diffusion_rd_wall0p0_oracle

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 31969 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.163 | 0.142 - 0.196 |
| Building count (WD) | 0.015 | 0.016 - 0.029 |
| Footprint area (WD) | 0.022 | 0.017 - 0.034 |
| Width (WD) | 0.173 | 0.160 - 0.190 |
| Length (WD) | 0.046 | 0.044 - 0.049 |
| Height (WD) | 0.053 | 0.048 - 0.065 |
| Height step between touching buildings (WD) | 0.136 | 0.115 - 0.154 |
| Share of touching buildings (abs. error) | 0.140 | 0.132 - 0.151 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.026 | 0.024 - 0.028 |
| Volume error (relative) | 0.100 | 0.095 - 0.104 |
| Agreement with the input map, IoU (higher better) | 0.913 | 0.910 - 0.915 |
| Height class agrees with the input map (higher better) | 0.841 | 0.833 - 0.847 |
| Mean score used to pick checkpoints | 0.097 | 0.093 - 0.103 |
