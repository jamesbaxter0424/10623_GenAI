# diffusion_rd_wall1p0_oracle

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 34068 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.216 | 0.182 - 0.260 |
| Building count (WD) | 0.100 | 0.084 - 0.116 |
| Footprint area (WD) | 0.095 | 0.080 - 0.110 |
| Width (WD) | 0.140 | 0.131 - 0.150 |
| Length (WD) | 0.054 | 0.051 - 0.062 |
| Height (WD) | 0.053 | 0.047 - 0.062 |
| Height step between touching buildings (WD) | 0.135 | 0.120 - 0.152 |
| Share of touching buildings (abs. error) | 0.150 | 0.140 - 0.162 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.027 | 0.025 - 0.029 |
| Volume error (relative) | 0.098 | 0.094 - 0.103 |
| Agreement with the input map, IoU (higher better) | 0.911 | 0.909 - 0.914 |
| Height class agrees with the input map (higher better) | 0.846 | 0.838 - 0.852 |
| Mean score used to pick checkpoints | 0.110 | 0.104 - 0.118 |
