# diffusion_rd_wall2p0_oracle

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 35666 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.281 | 0.240 - 0.344 |
| Building count (WD) | 0.172 | 0.152 - 0.193 |
| Footprint area (WD) | 0.152 | 0.135 - 0.170 |
| Width (WD) | 0.129 | 0.123 - 0.137 |
| Length (WD) | 0.078 | 0.069 - 0.090 |
| Height (WD) | 0.053 | 0.048 - 0.066 |
| Height step between touching buildings (WD) | 0.158 | 0.142 - 0.176 |
| Share of touching buildings (abs. error) | 0.163 | 0.153 - 0.174 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 0.028 | 0.026 - 0.030 |
| Volume error (relative) | 0.098 | 0.094 - 0.103 |
| Agreement with the input map, IoU (higher better) | 0.910 | 0.907 - 0.913 |
| Height class agrees with the input map (higher better) | 0.844 | 0.836 - 0.851 |
| Mean score used to pick checkpoints | 0.128 | 0.122 - 0.139 |
