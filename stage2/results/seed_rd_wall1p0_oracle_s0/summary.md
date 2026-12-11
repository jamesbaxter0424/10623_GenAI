# seed_rd_wall1p0_oracle_s0

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 34086 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.221 | 0.188 - 0.267 |
| Building count (WD) | 0.100 | 0.089 - 0.119 |
| Footprint area (WD) | 0.098 | 0.087 - 0.113 |
| Width (WD) | 0.140 | 0.130 - 0.151 |
| Length (WD) | 0.055 | 0.052 - 0.064 |
| Height (WD) | 0.054 | 0.047 - 0.071 |
| Height step between touching buildings (WD) | 0.131 | 0.120 - 0.147 |
| Share of touching buildings (abs. error) | 0.154 | 0.145 - 0.165 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.027 | 0.026 - 0.030 |
| Volume error (relative) | 0.096 | 0.091 - 0.101 |
| Agreement with the input map, IoU (higher better) | 0.912 | 0.908 - 0.914 |
| Height class agrees with the input map (higher better) | 0.854 | 0.842 - 0.862 |
| Mean score used to pick checkpoints | 0.111 | 0.105 - 0.120 |
