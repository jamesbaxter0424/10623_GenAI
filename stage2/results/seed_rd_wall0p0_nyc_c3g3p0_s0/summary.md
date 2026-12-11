# seed_rd_wall0p0_nyc_c3g3p0_s0

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 36753 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.047 | 0.832 - 1.352 |
| Building count (WD) | 0.221 | 0.190 - 0.265 |
| Footprint area (WD) | 0.151 | 0.126 - 0.179 |
| Width (WD) | 0.144 | 0.125 - 0.162 |
| Length (WD) | 0.123 | 0.105 - 0.146 |
| Height (WD) | 0.064 | 0.056 - 0.081 |
| Height step between touching buildings (WD) | 0.222 | 0.179 - 0.265 |
| Share of touching buildings (abs. error) | 0.270 | 0.259 - 0.287 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 17.357 | 6.701 - 27.050 |
| Volume error (relative) | 124.601 | 40.512 - 202.997 |
| Agreement with the input map, IoU (higher better) | 0.866 | 0.862 - 0.869 |
| Height class agrees with the input map (higher better) | 0.812 | 0.796 - 0.822 |
| Mean score used to pick checkpoints | 0.254 | 0.227 - 0.287 |
