# diffusion_rd_wall2p0_nyc_c3g3p0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 43084 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.379 | 1.132 - 1.751 |
| Building count (WD) | 0.508 | 0.461 - 0.568 |
| Footprint area (WD) | 0.341 | 0.310 - 0.374 |
| Width (WD) | 0.138 | 0.128 - 0.152 |
| Length (WD) | 0.221 | 0.195 - 0.253 |
| Height (WD) | 0.059 | 0.048 - 0.079 |
| Height step between touching buildings (WD) | 0.239 | 0.207 - 0.283 |
| Share of touching buildings (abs. error) | 0.283 | 0.269 - 0.297 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 17.325 | 7.411 - 30.035 |
| Volume error (relative) | 124.209 | 47.788 - 222.289 |
| Agreement with the input map, IoU (higher better) | 0.862 | 0.859 - 0.866 |
| Height class agrees with the input map (higher better) | 0.816 | 0.807 - 0.824 |
| Mean score used to pick checkpoints | 0.322 | 0.292 - 0.368 |
