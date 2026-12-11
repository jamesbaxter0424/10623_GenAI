# seed_nyc_baseline_test1000_gtpos_s1

1000 windows, 1817 target blocks, 1 sample(s) per window, 7227 block-neighbour pairs. 95% block-cluster bootstrap intervals (100 draws).

| Metric | Value | 95% CI | Better |
|---|---|---|---|
| FAR err. | 0.426 | [0.397, 0.459] | lower |
| FAR rel. err. (median) | 0.313 | [0.300, 0.328] | lower |
| Cov. err. | 0.123 | [0.118, 0.128] | lower |
| Height acc. | 0.847 | [0.829, 0.861] | higher |
| Res. err. | 0.186 | [0.177, 0.196] | lower |
| Use acc. (text only) | 0.896 | [0.882, 0.909] | higher |
| Hit rate (FAR and cov. within 10%) | 0.102 | [0.090, 0.116] | higher |
| Boundary (WD of height difference) | 0.138 | [0.107, 0.208] | lower |
| Street wall (WD) | 0.055 | [0.048, 0.061] | lower |
| Street wall vs neighbour (WD) | 0.068 | [0.062, 0.072] | lower |
| Footprint (mean normalised WD) | 0.155 | [0.138, 0.179] | lower |
|   region area | 0.092 | [0.080, 0.104] | lower |
|   region convexity | 0.085 | [0.072, 0.102] | lower |
|   nearest-region distance | 0.170 | [0.151, 0.199] | lower |
|   regions per ha | 0.273 | [0.234, 0.327] | lower |
| Diversity | nan | [nan, nan] | - |
