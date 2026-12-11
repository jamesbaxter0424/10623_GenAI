# Change (3): real map outside the mask as input (Nov 25)

Cumulative: (3) = baseline + change (1) numeric nodes + context input (change (2) is not trained). 55 epochs on an A10G (12.2 h), 1,000 test
windows, true centres, 4 samples. Lower is better except where noted. Intervals: 95% block-cluster bootstrap.

| Metric | Liu, true centres | (1) | **(3)** | CityDreamer | GlobalMapper (random) |
|---|---|---|---|---|---|
| Coverage error | 0.123 | 0.108 | **0.083** | 0.151 | 0.147 |
| FAR error | 0.427 | 0.393 | **0.359** | 0.510 | 0.617 |
| FAR relative error (median) | 0.321 | 0.282 | **0.224** | 0.402 | 0.397 |
| Hit rate, higher better | 0.107 | 0.114 | **0.149** | 0.068 | 0.045 |
| Street wall vs neighbour (WD) | 0.070 | 0.058 | **0.005** | 0.029 | 0.084 |
| Street wall (WD) | 0.073 | 0.081 | **0.037** | 0.081 | 0.117 |
| C2ST accuracy, 0.5 = real-like | 0.869 | 0.951 | **0.608** | 0.942 | not run |
| Footprint | 0.159 | **0.092** | 0.112 | 0.126 | 0.231 |
| Height accuracy, higher better | 0.845 | **0.852** | 0.825 | 0.738 | 0.789 |
| Use accuracy, higher better | 0.892 | **0.901** | 0.868 | 0.812 | 0.810 |
| Residential error | 0.186 | **0.178** | 0.190 | 0.215 | 0.269 |
| Boundary height step (WD) | **0.133** | 0.140 | 0.370 | 0.092 | 0.824 |

Paired differences (3) - (1), all significant (95% interval excludes 0): FAR error -0.034, coverage error -0.025, hit rate +0.035 (better);
height accuracy -0.027, residential error +0.013 (worse). Against the baseline: FAR error -0.068, coverage -0.040, hit +0.042 (better), height -0.020 (worse),
residential error not significant.

**Main weakness: tall buildings.** Mean height class by requested height class (target H, generated H, per-block share correct):

| Requested class | blocks | (1): H, share correct | (3): H, share correct | real H |
|---|---|---|---|---|
| 1-2 floors | 1,636 | 1.94, 0.92 | 1.73, 0.97 | 1.84 |
| 3-5 floors | 338 | 2.99, 0.62 | 2.71, **0.25** | 3.49 |
| 6-12 floors | 78 | 4.88, 0.39 | 4.25, 0.35 | 6.80 |
| 13+ floors | 9 | 11.05, 0.31 | 4.80, **0.00** | 23.55 |

The mean height (generated 1.98, real 2.32) and the boundary height step (-0.42 floors on average, real -0.05) are both too low, mostly in
the less common tall classes. Possible causes, not tested: few tall blocks in the data, and the context being a stronger signal than the
requested height.

Caveats: the (3) diffusion loss is inside-mask only, so it is not comparable with (1). Street-wall continuity is measured against the real
neighbours, which the model sees as input, so a large gain there is expected by construction. C2ST empties everything outside the block before
the test, so it does not reward copying the surroundings. The class table has one row per window and target block (2,126 rows, 1,817 distinct blocks), averaged over the 4 samples.

Files: `aws/c3_pipeline.log`, `evaluation/results/nyc_c3_test1000/`. Stage-1 maps for stage 2: `stage2/out/stage1/nyc_c3.pkl` (local).

## Are the heights pulled toward the neighbours? (Nov 26, `context_pull.py`, CPU)

For every target block and sample: E = generated minus real mean floors, C = neighbour minus real mean floors (from `pairs.csv`).

| Model | Slope of E on C | Block >= 3 floors above neighbours (35) | 1-3 above (120) | About equal (1,762) | Neighbours taller (207) |
|---|---|---|---|---|---|
| Liu, true centres | 0.44 [0.29, 0.59] | -5.50 | -0.90 | +0.11 | +0.71 |
| (1) | 0.44 [0.31, 0.58] | -5.78 | -1.15 | +0.04 | +0.51 |
| (3) | **0.57** [0.40, 0.74] | **-8.14** | -1.58 | -0.19 | +0.43 |

Paired (3) - (1): slope +0.13 [0.05, 0.20]; blocks at least 3 floors above their neighbours -2.35 floors [-3.50, -1.31] (34 distinct blocks).
All three models are pulled toward the neighbours (they all see the neighbouring blocks in the graph, and regression to the mean adds to it); the
real context in (3) makes the pull significantly stronger and adds a general downward shift (-0.19 floors where the neighbours are equal).
The pull explains part of the tall-building weakness, not all of it: (1) already misses tall blocks by 5.8 floors.

## Classifier-free guidance at generation (Nov 26, validation only)

No retraining: (3) was trained with the graph condition dropped 10% of the time (context kept), so generation can mix the two predictions,
`logits = null + w * (cond - null)`; w = 1 is the plain model. 300 val windows (`val_subset.json`, seed 0) x 4 samples, true centres, existing
`nyc_c3/latest.tar`; script `control-3d-scene/scripts/run_c3_guidance_val.sh`, results `evaluation/results/nyc_c3_val300_w*`, logs in `guidance_val/`.
The val windows hold more tall blocks than test (69 of 509 target blocks at least 3 floors above their neighbours), so the absolute numbers are not comparable with test.

| w | Height acc. | Use acc. | FAR err. | Cov. err. | Res. err. | Boundary WD | Street wall WD | Footprint | C2ST | Patches / window (real 11.5) | Single cells (real 1.07) | Pull slope | >= 3 floors above neighbours |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.571 | 0.868 | 1.338 | 0.091 | 0.197 | 1.76 | 0.050 | 0.233 | 0.660 | 16.6 | 2.43 | 0.68 | -9.32 |
| 1.5 | 0.586 | 0.892 | 1.300 | 0.089 | 0.184 | 1.67 | 0.038 | 0.215 | 0.638 | 16.0 | 2.49 | 0.70 | -9.19 |
| 2.0 | 0.608 | 0.906 | 1.241 | 0.091 | 0.176 | 1.59 | 0.031 | 0.193 | 0.662 | 15.4 | 2.39 | 0.65 | -8.75 |
| 3.0 | **0.610** | **0.922** | **1.218** | 0.093 | **0.170** | **1.50** | **0.027** | **0.179** | **0.608** | **15.1** | **2.25** | 0.67 | -8.74 |
| 4.0 | 0.608 | 0.918 | 1.198 | 0.094 | 0.170 | 1.39 | 0.034 | 0.164 | 0.624 | 14.4 | 2.23 | 0.66 | -8.46 |
| 5.0 | 0.610 | 0.906 | 1.213 | 0.098 | 0.177 | 1.30 | 0.038 | 0.159 | 0.686 | 14.1 | 2.19 | 0.67 | -8.47 |

**Chosen: w = 3.** Height accuracy is flat from w = 2, use accuracy peaks at 3; from w = 4 the coverage error grows (building cells 808 and 825 against 774 real) and street wall and C2ST get worse at 5.

Paired w = 3 minus w = 1 (block bootstrap): height accuracy +0.039 [0.014, 0.064], use accuracy +0.053 [0.034, 0.074], FAR error -0.120 [-0.173, -0.072],
residential error -0.026 [-0.039, -0.013], coverage error +0.003 [-0.002, 0.008] (no change). Blocks at least 3 floors above their neighbours: +0.58 floors [0.20, 0.93].

Reading: guidance is a free gain on almost every measure, including realism and slightly fewer fragments, at twice the generation time. It does **not**
remove the pull toward the neighbours (slope unchanged, tall blocks still about 8.7 floors too low): the null condition keeps the context, so guidance
strengthens the graph against "context only" but the model's own tall-building knowledge is the limit. The test set was not used.

## Test with guidance w = 3 (Nov 26, scored once)

1,000 test windows x 4 samples, true centres, same checkpoint; script `control-3d-scene/scripts/run_c3_guidance_test.sh`, results
`evaluation/results/nyc_c3g3p0_test1000`, logs in `guidance_test/`.

| Metric | (1) | (3) | **(3) + guidance w = 3** |
|---|---|---|---|
| Coverage error | 0.108 | **0.083** | 0.094 |
| FAR error | 0.393 | **0.359** | 0.372 |
| Height accuracy, higher better | 0.852 | 0.825 | **0.855** |
| Use accuracy, higher better | 0.901 | 0.868 | **0.913** |
| Residential error | 0.178 | 0.190 | **0.165** |
| Hit rate, higher better | 0.114 | **0.149** | 0.146 |
| Boundary height step (WD) | **0.140** | 0.370 | 0.264 |
| Street wall (WD) | 0.081 | 0.037 | **0.025** |
| Street wall vs neighbour (WD) | 0.058 | **0.005** | 0.009 |
| Footprint | 0.092 | 0.112 | **0.069** |
| C2ST, 0.5 = real-like | 0.951 | **0.608** | 0.631 |
| Pull toward neighbours (slope) | **0.44** | 0.57 | 0.52 |
| Blocks >= 3 floors above neighbours (35) | **-5.78** | -8.14 | -7.28 |
| Building patches per window (real 25.6) | | 28.9 | **26.6** |
| Single-cell patches per window (real 2.16) | | 4.54 | **4.19** |

Paired, guidance minus (3): height accuracy +0.030 [0.020, 0.040], residential error -0.024 [-0.032, -0.016] (better);
coverage error +0.011 [0.008, 0.014], FAR error +0.013 [0.001, 0.026] (slightly worse: building cells 585 against 554 real); hit rate n.s.
Paired, guidance minus (1): coverage -0.015, FAR -0.021, residential -0.011, hit +0.032 (all better); height accuracy +0.003 [-0.011, 0.017] (same).
Pull vs (1): slope +0.08 [0.00, 0.16], tall blocks -1.50 floors [-2.97, -0.27] (was +0.13 and -2.35 without guidance).

Reading: guidance recovers most of the height loss caused by the context (height accuracy back to the level of (1)) and keeps
most of what the context brought (coverage, FAR, street wall, realism still better than (1)), at a small cost in coverage and FAR against plain (3).
