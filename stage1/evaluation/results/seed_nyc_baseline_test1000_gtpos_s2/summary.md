# seed_nyc_baseline_test1000_gtpos_s2

1000 windows, 1817 target blocks, 1 sample(s) per window, 7227 block-neighbour pairs. 95% block-cluster bootstrap intervals (100 draws).

| Metric | Value | 95% CI | Better |
|---|---|---|---|
| FAR err. | 0.437 | [0.401, 0.467] | lower |
| FAR rel. err. (median) | 0.308 | [0.297, 0.323] | lower |
| Cov. err. | 0.125 | [0.120, 0.129] | lower |
| Height acc. | 0.837 | [0.821, 0.851] | higher |
| Res. err. | 0.185 | [0.175, 0.196] | lower |
| Use acc. (text only) | 0.889 | [0.875, 0.903] | higher |
| Hit rate (FAR and cov. within 10%) | 0.106 | [0.096, 0.116] | higher |
| Boundary (WD of height difference) | 0.137 | [0.101, 0.216] | lower |
| Street wall (WD) | 0.051 | [0.045, 0.057] | lower |
| Street wall vs neighbour (WD) | 0.072 | [0.067, 0.076] | lower |
| Footprint (mean normalised WD) | 0.154 | [0.134, 0.173] | lower |
|   region area | 0.089 | [0.075, 0.104] | lower |
|   region convexity | 0.084 | [0.068, 0.098] | lower |
|   nearest-region distance | 0.157 | [0.131, 0.180] | lower |
|   regions per ha | 0.284 | [0.240, 0.326] | lower |
| Diversity | nan | [nan, nan] | - |
