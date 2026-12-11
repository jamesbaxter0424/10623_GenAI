# seed_rd_wall0p0_oracle_s2

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 31844 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.167 | 0.147 - 0.207 |
| Building count (WD) | 0.019 | 0.023 - 0.033 |
| Footprint area (WD) | 0.019 | 0.016 - 0.031 |
| Width (WD) | 0.177 | 0.162 - 0.191 |
| Length (WD) | 0.046 | 0.045 - 0.052 |
| Height (WD) | 0.054 | 0.049 - 0.068 |
| Height step between touching buildings (WD) | 0.131 | 0.112 - 0.149 |
| Share of touching buildings (abs. error) | 0.144 | 0.131 - 0.154 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.024 | 0.023 - 0.027 |
| Volume error (relative) | 0.099 | 0.092 - 0.104 |
| Agreement with the input map, IoU (higher better) | 0.914 | 0.910 - 0.916 |
| Height class agrees with the input map (higher better) | 0.835 | 0.823 - 0.845 |
| Mean score used to pick checkpoints | 0.097 | 0.093 - 0.105 |
