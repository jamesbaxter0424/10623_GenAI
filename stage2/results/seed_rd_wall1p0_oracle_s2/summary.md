# seed_rd_wall1p0_oracle_s2

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 33952 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.224 | 0.190 - 0.283 |
| Building count (WD) | 0.094 | 0.087 - 0.109 |
| Footprint area (WD) | 0.089 | 0.081 - 0.104 |
| Width (WD) | 0.141 | 0.130 - 0.149 |
| Length (WD) | 0.052 | 0.050 - 0.057 |
| Height (WD) | 0.054 | 0.048 - 0.064 |
| Height step between touching buildings (WD) | 0.131 | 0.119 - 0.152 |
| Share of touching buildings (abs. error) | 0.154 | 0.142 - 0.167 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.025 | 0.023 - 0.028 |
| Volume error (relative) | 0.097 | 0.091 - 0.103 |
| Agreement with the input map, IoU (higher better) | 0.912 | 0.909 - 0.915 |
| Height class agrees with the input map (higher better) | 0.841 | 0.829 - 0.853 |
| Mean score used to pick checkpoints | 0.110 | 0.106 - 0.120 |
