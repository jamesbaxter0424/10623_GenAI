# seed_rd_wall1p0_nyc_c3g3p0_s3

1000 blocks (test1000), input `/home/ubuntu/stage2_test/out_rd/stage1/nyc_c3g3p0.pkl`, 0 without prediction.
Buildings: 40703 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 1.265 | 1.050 - 1.649 |
| Building count (WD) | 0.400 | 0.362 - 0.455 |
| Footprint area (WD) | 0.273 | 0.248 - 0.300 |
| Width (WD) | 0.116 | 0.112 - 0.124 |
| Length (WD) | 0.187 | 0.162 - 0.211 |
| Height (WD) | 0.069 | 0.056 - 0.094 |
| Height step between touching buildings (WD) | 0.216 | 0.188 - 0.262 |
| Share of touching buildings (abs. error) | 0.271 | 0.257 - 0.286 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.001 | 0.001 - 0.001 |
| Coverage error (relative) | 17.203 | 5.246 - 26.273 |
| Volume error (relative) | 127.441 | 32.874 - 211.795 |
| Agreement with the input map, IoU (higher better) | 0.863 | 0.860 - 0.867 |
| Height class agrees with the input map (higher better) | 0.820 | 0.812 - 0.831 |
| Mean score used to pick checkpoints | 0.293 | 0.267 - 0.336 |
