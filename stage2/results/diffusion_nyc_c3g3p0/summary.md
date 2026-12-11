# diffusion_nyc_c3g3p0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 47324 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.679 | 1.378 - 2.106 |
| Building count (WD) | 0.700 | 0.642 - 0.769 |
| Footprint area (WD) | 0.456 | 0.424 - 0.494 |
| Width (WD) | 0.187 | 0.174 - 0.207 |
| Length (WD) | 0.296 | 0.267 - 0.333 |
| Height (WD) | 0.093 | 0.083 - 0.108 |
| Height step between touching buildings (WD) | 0.251 | 0.227 - 0.282 |
| Share of touching buildings (abs. error) | 0.311 | 0.295 - 0.327 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 18.143 | 7.807 - 31.216 |
| Volume error (relative) | 212.076 | 62.567 - 406.074 |
| Agreement with the input map, IoU (higher better) | 0.846 | 0.843 - 0.849 |
| Height class agrees with the input map (higher better) | 0.871 | 0.866 - 0.875 |
| Mean score used to pick checkpoints | 0.391 | 0.354 - 0.444 |
