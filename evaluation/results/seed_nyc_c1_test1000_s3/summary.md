# seed_nyc_c1_test1000_s3

1000 windows, 1817 target blocks, 1 sample(s) per window, 7227 block-neighbour pairs. 95% block-cluster bootstrap intervals (100 draws).

| Metric | Value | 95% CI | Better |
|---|---|---|---|
| FAR err. | 0.397 | [0.371, 0.433] | lower |
| FAR rel. err. (median) | 0.275 | [0.264, 0.290] | lower |
| Cov. err. | 0.107 | [0.103, 0.112] | lower |
| Height acc. | 0.850 | [0.836, 0.869] | higher |
| Res. err. | 0.175 | [0.165, 0.183] | lower |
| Use acc. (text only) | 0.906 | [0.892, 0.922] | higher |
| Hit rate (FAR and cov. within 10%) | 0.116 | [0.103, 0.129] | higher |
| Boundary (WD of height difference) | 0.153 | [0.100, 0.253] | lower |
| Street wall (WD) | 0.058 | [0.053, 0.064] | lower |
| Street wall vs neighbour (WD) | 0.059 | [0.055, 0.064] | lower |
| Footprint (mean normalised WD) | 0.094 | [0.087, 0.108] | lower |
|   region area | 0.098 | [0.087, 0.111] | lower |
|   region convexity | 0.030 | [0.019, 0.055] | lower |
|   nearest-region distance | 0.068 | [0.057, 0.083] | lower |
|   regions per ha | 0.178 | [0.155, 0.219] | lower |
| Diversity | nan | [nan, nan] | - |
