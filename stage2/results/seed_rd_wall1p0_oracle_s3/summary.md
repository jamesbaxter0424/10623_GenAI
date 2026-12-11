# seed_rd_wall1p0_oracle_s3

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 34115 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.215 | 0.182 - 0.266 |
| Building count (WD) | 0.102 | 0.088 - 0.125 |
| Footprint area (WD) | 0.097 | 0.084 - 0.110 |
| Width (WD) | 0.140 | 0.129 - 0.149 |
| Length (WD) | 0.056 | 0.052 - 0.064 |
| Height (WD) | 0.053 | 0.049 - 0.064 |
| Height step between touching buildings (WD) | 0.139 | 0.124 - 0.160 |
| Share of touching buildings (abs. error) | 0.146 | 0.137 - 0.160 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.027 | 0.025 - 0.030 |
| Volume error (relative) | 0.099 | 0.095 - 0.105 |
| Agreement with the input map, IoU (higher better) | 0.911 | 0.907 - 0.914 |
| Height class agrees with the input map (higher better) | 0.845 | 0.836 - 0.853 |
| Mean score used to pick checkpoints | 0.110 | 0.104 - 0.118 |
