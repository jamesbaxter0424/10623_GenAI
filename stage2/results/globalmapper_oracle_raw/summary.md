# globalmapper_oracle_raw

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 33915 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.268 | 0.243 - 0.297 |
| Building count (WD) | 0.115 | 0.093 - 0.144 |
| Footprint area (WD) | 0.111 | 0.095 - 0.129 |
| Width (WD) | 0.099 | 0.089 - 0.113 |
| Length (WD) | 0.178 | 0.164 - 0.195 |
| Height (WD) | 0.129 | 0.119 - 0.141 |
| Height step between touching buildings (WD) | 0.671 | 0.609 - 0.727 |
| Share of touching buildings (abs. error) | 0.267 | 0.253 - 0.280 |
| Overlapping area | 0.096 | 0.093 - 0.101 |
| Area outside the block | 0.031 | 0.029 - 0.034 |
| Coverage error (relative) | 0.170 | 0.161 - 0.180 |
| Volume error (relative) | 0.222 | 0.209 - 0.235 |
| Agreement with the input map, IoU (higher better) | 0.427 | 0.418 - 0.438 |
| Height class agrees with the input map (higher better) | 0.776 | 0.762 - 0.789 |
| Mean score used to pick checkpoints | 0.277 | 0.266 - 0.287 |
