# diffusion_oracle

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 39192 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.455 | 0.396 - 0.545 |
| Building count (WD) | 0.332 | 0.305 - 0.361 |
| Footprint area (WD) | 0.275 | 0.251 - 0.298 |
| Width (WD) | 0.152 | 0.146 - 0.160 |
| Length (WD) | 0.147 | 0.133 - 0.164 |
| Height (WD) | 0.076 | 0.068 - 0.093 |
| Height step between touching buildings (WD) | 0.214 | 0.197 - 0.231 |
| Share of touching buildings (abs. error) | 0.216 | 0.202 - 0.231 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.034 | 0.032 - 0.037 |
| Volume error (relative) | 0.116 | 0.110 - 0.121 |
| Agreement with the input map, IoU (higher better) | 0.885 | 0.882 - 0.888 |
| Height class agrees with the input map (higher better) | 0.855 | 0.848 - 0.860 |
| Mean score used to pick checkpoints | 0.188 | 0.177 - 0.203 |
