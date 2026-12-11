# globalmapper_oracle

1000 blocks (test1000), input `oracle`, 0 without prediction.
Buildings: 32956 predicted, 31874 real.

| Metric | Value | 95% CI (blocks) |
|---|---|---|
| Building count error (relative, per block) | 0.259 | 0.233 - 0.289 |
| Building count (WD) | 0.075 | 0.059 - 0.101 |
| Footprint area (WD) | 0.253 | 0.231 - 0.278 |
| Width (WD) | 0.135 | 0.116 - 0.161 |
| Length (WD) | 0.185 | 0.173 - 0.201 |
| Height (WD) | 0.151 | 0.131 - 0.177 |
| Height step between touching buildings (WD) | 1.072 | 0.977 - 1.157 |
| Share of touching buildings (abs. error) | 0.261 | 0.250 - 0.271 |
| Overlapping area | 0.000 | 0.000 - 0.000 |
| Area outside the block | 0.032 | 0.029 - 0.035 |
| Coverage error (relative) | 0.173 | 0.164 - 0.181 |
| Volume error (relative) | 0.248 | 0.237 - 0.259 |
| Agreement with the input map, IoU (higher better) | 0.425 | 0.417 - 0.435 |
| Height class agrees with the input map (higher better) | 0.776 | 0.766 - 0.785 |
| Mean score used to pick checkpoints | 0.338 | 0.322 - 0.352 |
