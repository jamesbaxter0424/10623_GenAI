# sd_full_val200

200 blocks (val200), input `oracle`, 0 without prediction.
Buildings: 7618 predicted, 6868 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.279 | 0.229 - 0.339 |
| Building count (WD) | 0.152 | 0.121 - 0.198 |
| Footprint area (WD) | 0.100 | 0.074 - 0.137 |
| Width (WD) | 0.165 | 0.130 - 0.208 |
| Length (WD) | 0.092 | 0.076 - 0.124 |
| Height (WD) | 0.056 | 0.042 - 0.080 |
| Height step between touching buildings (WD) | 0.068 | 0.056 - 0.098 |
| Share of touching buildings (abs. error) | 0.296 | 0.267 - 0.324 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.014 | 0.011 - 0.018 |
| Coverage error (relative) | 0.063 | 0.056 - 0.070 |
| Volume error (relative) | 0.177 | 0.157 - 0.200 |
| Agreement with the input map, IoU (higher better) | 0.719 | 0.703 - 0.734 |
| Height class agrees with the input map (higher better) | 0.731 | 0.706 - 0.758 |
| Mean score used to pick checkpoints | 0.156 | 0.146 - 0.172 |
