# seed_rd_wall0p0_oracle_s3

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 32107 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.162 | 0.142 - 0.197 |
| Building count (WD) | 0.020 | 0.022 - 0.036 |
| Footprint area (WD) | 0.024 | 0.018 - 0.037 |
| Width (WD) | 0.171 | 0.158 - 0.188 |
| Length (WD) | 0.045 | 0.044 - 0.050 |
| Height (WD) | 0.052 | 0.047 - 0.063 |
| Height step between touching buildings (WD) | 0.141 | 0.120 - 0.160 |
| Share of touching buildings (abs. error) | 0.140 | 0.130 - 0.154 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.026 | 0.024 - 0.029 |
| Volume error (relative) | 0.101 | 0.097 - 0.107 |
| Agreement with the input map, IoU (higher better) | 0.912 | 0.909 - 0.915 |
| Height class agrees with the input map (higher better) | 0.840 | 0.831 - 0.847 |
| Mean score used to pick checkpoints | 0.097 | 0.093 - 0.104 |
