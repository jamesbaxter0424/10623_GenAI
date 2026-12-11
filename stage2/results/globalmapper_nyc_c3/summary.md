# globalmapper_nyc_c3

1000 blocks (test1000), input `out/stage1/nyc_c3.pkl`, 0 without prediction.
Buildings: 39658 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.403 | 1.146 - 1.749 |
| Building count (WD) | 0.356 | 0.321 - 0.419 |
| Footprint area (WD) | 0.410 | 0.373 - 0.448 |
| Width (WD) | 0.203 | 0.170 - 0.236 |
| Length (WD) | 0.342 | 0.320 - 0.369 |
| Height (WD) | 0.304 | 0.273 - 0.335 |
| Height step between touching buildings (WD) | 1.069 | 0.977 - 1.164 |
| Share of touching buildings (abs. error) | 0.292 | 0.282 - 0.303 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.032 | 0.030 - 0.034 |
| Coverage error (relative) | 17.275 | 6.527 - 31.799 |
| Volume error (relative) | 141.857 | 46.460 - 249.842 |
| Agreement with the input map, IoU (higher better) | 0.401 | 0.395 - 0.407 |
| Height class agrees with the input map (higher better) | 0.808 | 0.800 - 0.814 |
| Mean score used to pick checkpoints | 0.535 | 0.503 - 0.579 |
