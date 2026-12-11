# seed_rd_wall1p0_oracle_s1

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 34121 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.204 | 0.183 - 0.238 |
| Building count (WD) | 0.102 | 0.093 - 0.117 |
| Footprint area (WD) | 0.097 | 0.086 - 0.111 |
| Width (WD) | 0.139 | 0.131 - 0.148 |
| Length (WD) | 0.055 | 0.051 - 0.061 |
| Height (WD) | 0.052 | 0.045 - 0.063 |
| Height step between touching buildings (WD) | 0.140 | 0.126 - 0.159 |
| Share of touching buildings (abs. error) | 0.147 | 0.140 - 0.159 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.029 | 0.027 - 0.032 |
| Volume error (relative) | 0.101 | 0.097 - 0.107 |
| Agreement with the input map, IoU (higher better) | 0.910 | 0.907 - 0.913 |
| Height class agrees with the input map (higher better) | 0.845 | 0.833 - 0.851 |
| Mean score used to pick checkpoints | 0.109 | 0.105 - 0.118 |
