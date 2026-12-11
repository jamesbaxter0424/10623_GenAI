# seed_rd_wall0p0_oracle_s1

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 31946 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.162 | 0.142 - 0.197 |
| Building count (WD) | 0.015 | 0.018 - 0.029 |
| Footprint area (WD) | 0.023 | 0.016 - 0.034 |
| Width (WD) | 0.174 | 0.159 - 0.189 |
| Length (WD) | 0.047 | 0.045 - 0.051 |
| Height (WD) | 0.053 | 0.049 - 0.065 |
| Height step between touching buildings (WD) | 0.145 | 0.126 - 0.162 |
| Share of touching buildings (abs. error) | 0.137 | 0.128 - 0.148 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.028 | 0.026 - 0.032 |
| Volume error (relative) | 0.102 | 0.097 - 0.107 |
| Agreement with the input map, IoU (higher better) | 0.912 | 0.909 - 0.914 |
| Height class agrees with the input map (higher better) | 0.840 | 0.828 - 0.846 |
| Mean score used to pick checkpoints | 0.098 | 0.094 - 0.106 |
