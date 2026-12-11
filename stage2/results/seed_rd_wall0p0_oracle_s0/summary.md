# seed_rd_wall0p0_oracle_s0

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 31980 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.159 | 0.133 - 0.197 |
| Building count (WD) | 0.022 | 0.021 - 0.038 |
| Footprint area (WD) | 0.024 | 0.019 - 0.036 |
| Width (WD) | 0.172 | 0.158 - 0.188 |
| Length (WD) | 0.046 | 0.044 - 0.049 |
| Height (WD) | 0.057 | 0.049 - 0.078 |
| Height step between touching buildings (WD) | 0.130 | 0.110 - 0.144 |
| Share of touching buildings (abs. error) | 0.139 | 0.129 - 0.149 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.026 | 0.024 - 0.029 |
| Volume error (relative) | 0.097 | 0.093 - 0.103 |
| Agreement with the input map, IoU (higher better) | 0.913 | 0.910 - 0.916 |
| Height class agrees with the input map (higher better) | 0.848 | 0.836 - 0.856 |
| Mean score used to pick checkpoints | 0.096 | 0.091 - 0.103 |
