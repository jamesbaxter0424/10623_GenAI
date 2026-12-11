# diffusion_num_oracle

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 38324 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.402 | 0.350 - 0.484 |
| Building count (WD) | 0.292 | 0.266 - 0.316 |
| Footprint area (WD) | 0.259 | 0.237 - 0.284 |
| Width (WD) | 0.140 | 0.134 - 0.147 |
| Length (WD) | 0.143 | 0.129 - 0.161 |
| Height (WD) | 0.071 | 0.060 - 0.086 |
| Height step between touching buildings (WD) | 0.171 | 0.158 - 0.187 |
| Share of touching buildings (abs. error) | 0.187 | 0.175 - 0.201 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.031 | 0.029 - 0.033 |
| Volume error (relative) | 0.099 | 0.095 - 0.105 |
| Agreement with the input map, IoU (higher better) | 0.901 | 0.898 - 0.904 |
| Height class agrees with the input map (higher better) | 0.837 | 0.830 - 0.844 |
| Mean score used to pick checkpoints | 0.166 | 0.158 - 0.179 |
