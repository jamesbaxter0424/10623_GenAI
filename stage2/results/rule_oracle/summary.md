# rule_oracle

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 32396 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.329 | 0.296 - 0.375 |
| Building count (WD) | 0.037 | 0.035 - 0.061 |
| Footprint area (WD) | 0.118 | 0.102 - 0.137 |
| Width (WD) | 0.394 | 0.371 - 0.422 |
| Length (WD) | 0.263 | 0.244 - 0.284 |
| Height (WD) | 0.086 | 0.064 - 0.112 |
| Height step between touching buildings (WD) | 0.379 | 0.334 - 0.414 |
| Share of touching buildings (abs. error) | 0.269 | 0.255 - 0.285 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.010 | 0.009 - 0.011 |
| Coverage error (relative) | 0.034 | 0.032 - 0.036 |
| Volume error (relative) | 0.144 | 0.136 - 0.150 |
| Agreement with the input map, IoU (higher better) | 0.858 | 0.854 - 0.862 |
| Height class agrees with the input map (higher better) | 0.873 | 0.868 - 0.878 |
| Mean score used to pick checkpoints | 0.215 | 0.206 - 0.225 |
