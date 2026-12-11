# seed_nyc_baseline_test1000_gtpos_s3

1000 windows, 1817 target blocks, 1 sample(s) per window, 7227 block-neighbour pairs. 95% block-cluster bootstrap intervals (100 draws).

| Metric | Value | 95% CI | Better |
|---|---|---|---|
| FAR err. | 0.415 | [0.389, 0.446] | lower |
| FAR rel. err. (median) | 0.310 | [0.298, 0.323] | lower |
| Cov. err. | 0.124 | [0.119, 0.129] | lower |
| Height acc. | 0.850 | [0.833, 0.869] | higher |
| Res. err. | 0.182 | [0.172, 0.190] | lower |
| Use acc. (text only) | 0.894 | [0.881, 0.906] | higher |
| Hit rate (FAR and cov. within 10%) | 0.112 | [0.101, 0.125] | higher |
| Boundary (WD of height difference) | 0.121 | [0.094, 0.188] | lower |
| Street wall (WD) | 0.050 | [0.044, 0.054] | lower |
| Street wall vs neighbour (WD) | 0.072 | [0.066, 0.078] | lower |
| Footprint (mean normalised WD) | 0.162 | [0.143, 0.185] | lower |
|   region area | 0.096 | [0.082, 0.110] | lower |
|   region convexity | 0.087 | [0.074, 0.106] | lower |
|   nearest-region distance | 0.180 | [0.158, 0.205] | lower |
|   regions per ha | 0.287 | [0.237, 0.328] | lower |
| Diversity | nan | [nan, nan] | - |
