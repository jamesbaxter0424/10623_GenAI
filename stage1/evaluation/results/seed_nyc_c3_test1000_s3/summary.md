# seed_nyc_c3_test1000_s3

1000 windows, 1817 target blocks, 1 sample(s) per window, 7227 block-neighbour pairs. 95% block-cluster bootstrap intervals (100 draws).

| Metric | Value | 95% CI | Better |
|---|---|---|---|
| FAR err. | 0.357 | [0.327, 0.396] | lower |
| FAR rel. err. (median) | 0.217 | [0.208, 0.231] | lower |
| Cov. err. | 0.081 | [0.076, 0.085] | lower |
| Height acc. | 0.826 | [0.808, 0.840] | higher |
| Res. err. | 0.185 | [0.175, 0.193] | lower |
| Use acc. (text only) | 0.868 | [0.851, 0.881] | higher |
| Hit rate (FAR and cov. within 10%) | 0.152 | [0.135, 0.170] | higher |
| Boundary (WD of height difference) | 0.368 | [0.294, 0.479] | lower |
| Street wall (WD) | 0.032 | [0.026, 0.039] | lower |
| Street wall vs neighbour (WD) | 0.004 | [0.003, 0.006] | lower |
| Footprint (mean normalised WD) | 0.114 | [0.103, 0.131] | lower |
|   region area | 0.059 | [0.052, 0.072] | lower |
|   region convexity | 0.100 | [0.090, 0.113] | lower |
|   nearest-region distance | 0.123 | [0.104, 0.147] | lower |
|   regions per ha | 0.176 | [0.147, 0.216] | lower |
| Diversity | nan | [nan, nan] | - |
