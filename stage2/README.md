# Stage 2: from the 4 m map to individual buildings

Stage 1 generates a 4 m map of each target block (street, open space, and eight building classes = use x height class).
Stage 2 turns that map into **buildings: one polygon and one height each**.

In the 4 m map the walls between attached houses are invisible. Measured on a sample of training blocks from all five
boroughs: the median building is 6.3 m wide (1.6 cells), 59% of the buildings touch a neighbour, and 81% of the touching
pairs have the same class, so the map shows no boundary between them. Our method, **wall-distance raster diffusion**,
draws each pixel's distance to its own building's wall at 1 m and splits the block with a watershed on that distance
(report, Section 4.3).

## Final model and results

Raster diffusion with block targets and no extra wall weight (`rd_wall0p0`), trained in three steps on one A10G:
`rd_full` (raster diffusion, 2.6 h) -> `rd_num` (+ the six block targets, 6.0 h) -> `rd_wall0p0` (wall weight 1x, 2.6 h).
Test1000 (1,000 test blocks, 4 samples each), mean score, lower is better (report Table 2):

| Method | Real map | Stage-1 (2) | Stage-1 (3), final | Result folders |
|---|---|---|---|---|
| GlobalMapper + map | 0.338 | 0.535 | 0.488 | `results/globalmapper_*` |
| Rule split | 0.215 | 0.390 | 0.346 | `results/rule_*` |
| Raster diffusion (`rd_full`) | 0.188 | 0.459 | 0.391 | `results/diffusion_{oracle,nyc_c3,nyc_c3g3p0}` |
| + block targets, wall weight 1x (**final**) | **0.097** | **0.296** | **0.257** | `results/diffusion_rd_wall0p0_*` |

Over the four samples scored separately: 0.097 ± 0.001 (real map), 0.257 ± 0.005 (stage-1 (3)).

## Where things are

| What | Where |
|---|---|
| Our method (raster diffusion) | `raster_diffusion/`: `targets.py` (training maps, wall weight), `model.py` (U-Net, block targets), `numbers.py` (the six targets), `train.py`, `sampling.py` (DDIM), `instances.py` (watershed split), `generate.py` |
| Evaluation (mean score and its eight errors) | `common/metrics.py`, `common/evaluate.py`; output `results/<name>/summary.md` |
| Baseline: rule split | `common/rule_split.py` |
| Baseline: GlobalMapper + map (Chenyue) | `globalmapper_map/` (uses the stage-1 GlobalMapper code in `../stage1/baselines/globalmapper_nyc/`) |
| Set diffusion (Daehong) | `set_diffusion/`: a third representation tried in gates A-B and a full run on val200 (`results/sd_*`); not in the report |
| Shared data code | `common/make_data.py`, `common/splits.py`, `common/dataset.py`, `common/geometry.py`, `common/noise.py` (synthetic map noise) |
| Stage-1 maps as input | `common/stage1_input.py` -> `out/stage1/<name>.pkl` |
| Data, checkpoints, predictions | `data/` and `out/`: local only, not in git (`SHA256SUMS*.txt` list the data files) |
| Tests | `tests/` (`python -m pytest -q`: 25 passed) |
| Design records (gates, options, figure scripts) | `../archive/progress/stage2_design/` |

**Result folder names** (`results/<method>_<input>`). Input: `oracle` = real map, `nyc_c3` = stage-1 maps of row (2)
(no guidance), `nyc_c3g3p0` = stage-1 maps of row (3) (guidance w = 3, the final pipeline). Method: `diffusion` = `rd_full`;
`diffusion_num` = `rd_num` (+ block targets, wall weight 5x); `diffusion_num_s1` = `rd_num` fine-tuned on stage-1 maps
(option 1, not used); `diffusion_rd_wall{2p0,1p0,0p0}` = wall weight 3x / 2x / 1x (`w_wall` = 2.0 / 1.0 / 0.0; `rd_num` has
4.0 = 5x). `seed_*_s{0-3}`: each of the four samples scored alone. `*_val200`: validation runs. `real_test1000`: the
real buildings scored against themselves (every error 0).

## Setup

1. Install torch >= 2.5 for your CUDA, then `pip install -r stage2/requirements.txt` (shapely must be >= 2.1).
2. Build the data from the NYC pipeline (`../dataset/`, about 3 minutes): `cd stage2 && python -m common.make_data`.
   Check it with `sha256sum -c SHA256SUMS.txt` (GlobalMapper files: `SHA256SUMS_globalmapper.txt`).
3. Run everything **from the folder `stage2/`**. Check the installation (CPU, a few seconds):

```bash
cd stage2
python -m pytest -q                                          # 25 passed
python -m common.evaluate --real --name check --boot 0       # real buildings: every error 0, map IoU 0.999
```

## Reproduce the final model

```bash
# NYC_DATA = dataset/data/processed/city (the default); STAGE2_OUT = where checkpoints go (default out/)
bash raster_diffusion/run.sh C                               # rd_full: raster diffusion, until val200 stops improving
python -m raster_diffusion.train --name rd_num --subset train \
  --set numbers=true init=out/rd_full/best.pt lr=0.0001 patience=8
python -m raster_diffusion.train --name rd_wall0p0 --subset train \
  --set numbers=true init=out/rd_num/best.pt w_wall=0.0 lr=0.0001 patience=8 max_steps=60000 max_hours=4.0

# test1000 on the real map and on stage-1 maps (stage-1 maps: see "Stage-1 maps as input" below)
python -m raster_diffusion.generate --ckpt out/rd_wall0p0/best.pt --core 0.75 --out out/rd_wall0p0/test1000_oracle.jsonl
python -m common.evaluate --pred out/rd_wall0p0/test1000_oracle.jsonl --name diffusion_rd_wall0p0_oracle
python -m raster_diffusion.generate --ckpt out/rd_wall0p0/best.pt --core 0.75 --input out/stage1/nyc_c3g3p0.pkl \
  --out out/rd_wall0p0/test1000_nyc_c3g3p0.jsonl
python -m common.evaluate --pred out/rd_wall0p0/test1000_nyc_c3g3p0.jsonl --name diffusion_rd_wall0p0_nyc_c3g3p0 \
  --input out/stage1/nyc_c3g3p0.pkl
```

The run scripts used on AWS are in `../archive/progress/stage2_design/option*/`.

---

## Development log (Nov 24 - Dec 4, kept as written at the time)

Chenyue's and Daehong's methods were **baselines** for the comparison with raster diffusion: train them properly, do not
tune them endlessly. Each folder has a README with the commands, the expected numbers and what to send back
([globalmapper_map/README.md](globalmapper_map/README.md), [set_diffusion/README.md](set_diffusion/README.md)).
Everything shared (data, metrics, output format) is described in [common/README.md](common/README.md). The data could
also be copied from James' shared folder (`both/data/` to `stage2/data/`, 353 MB) instead of being rebuilt.

## Order of work: three gates

| Gate | Data | Question | If it fails |
|---|---|---|---|
| A | `overfit8`, 8 blocks | is the code able to learn? | fix the code |
| B | `pilot2000`, 2,000 blocks | better than the rule baseline on val200 in at least one distribution metric? | stop, report it |
| C | `train`, 22,519 blocks | final model | stops when val200 no longer improves, at most 12 h |

`bash <folder>/run.sh A`, `... B`, `... C` run one stage. Without an argument the script only prints the list of stages; `ALL` runs
the training stages but never the test. James has run A and B for all methods, so Chenyue and Daehong start at C.

**Fairness rules**

- Same blocks, same input maps, same scoring for everybody: never edit `common/`, `data/` or the lists in `splits.json`.
- Choose checkpoints and settings on `val200` only. Score `test1000` **once**, at the end.
- Methods are trained until their own validation score stops improving (20,000 steps without improvement; raster 12,500), with
  the same 12 h cap. The step caps (GlobalMapper 200,000, set 300,000, raster 100,000) should not be reached first. Report steps, hours and
  GPU (all in `DONE.txt`). Do not compare methods at equal epochs: their epochs cost different amounts.
- Every number is reported twice: with the **real** map as input (the method itself) and with the **stage-1** maps
  (the whole pipeline).

## Stage-1 maps as input

```bash
python -m common.stage1_input --pred_dir <generated>/nyc_c3_test1000 --out out/stage1/nyc_c3.pkl
STAGE1="nyc_c3" bash raster_diffusion/run.sh TEST            # same for the other two folders
```

## Raster diffusion, option 2: the six block numbers (Nov 26–27, trained)

**Result.** Fine-tuned from `rd_full/best.pt` on the A10G for 6.0 h (51,582 steps, stopped by the time cap while still improving);
best val200 0.137 (rd_full 0.153). Test1000 (`results/diffusion_num_*`, checkpoint `out/rd_num/best.pt`, sha256 4f91d20d…):

| Input map | Model | Mean score | Count error | Area WD | Width WD | Height WD | Height step WD | Touching error | Map IoU | Buildings (real 31,874) |
|---|---|---|---|---|---|---|---|---|---|---|
| Real map | Raster | 0.188 | 0.455 | 0.275 | 0.152 | 0.076 | 0.214 | 0.216 | 0.885 | 39,192 |
| Real map | Raster + numbers | **0.166** | **0.402** | **0.259** | **0.140** | **0.071** | **0.171** | **0.187** | **0.901** | 38,324 |
| Stage-1 (3) + guidance | Raster | 0.391 | **1.679** | **0.456** | **0.187** | 0.093 | 0.251 | 0.311 | 0.846 | 47,324 |
| Stage-1 (3) + guidance | Raster + numbers | **0.388** | 1.719 | 0.460 | 0.189 | **0.051** | **0.240** | **0.301** | **0.854** | 47,286 |

With the real map every measure improves. With stage-1 maps the height error almost halves (0.093 → 0.051, better than the old
model on the real map): the numbers correct heights that stage 1 drew too low (the height class then agrees less with the stage-1 map,
0.871 → 0.818, as intended). The number of buildings does not change, so the mean score barely moves; that is the job of option 1.

**Option 1 on top (Nov 27): fine-tuning on real stage-1 maps did not help.** Stage 1 (3) + guidance drew 4,000 training windows
(7,528 training blocks; `raster_diffusion/stage1_train.py`), the raster model + numbers was fine-tuned with them (probability 0.5,
otherwise the real map with synthetic noise) and checkpoints were chosen on stage-1 maps of 192 val200 blocks. Val: start 0.454,
best 0.442 at step 7,500, stopped after 8 validations without improvement (27,500 steps, 3.2 h). Test1000:

| Input map | Model | Mean score | Count error | Area WD | Width WD | Height WD | Height step WD | Map IoU | Buildings |
|---|---|---|---|---|---|---|---|---|---|
| Real map | Raster + numbers | **0.166** | **0.402** | **0.259** | **0.140** | 0.071 | **0.171** | **0.901** | 38,324 |
| Real map | + stage-1 fine-tuning | 0.198 | 0.481 | 0.340 | 0.163 | **0.057** | 0.203 | 0.869 | 40,072 |
| Stage-1 (3) + guidance | Raster + numbers | **0.388** | 1.719 | **0.460** | **0.189** | **0.051** | **0.240** | **0.854** | 47,286 |
| Stage-1 (3) + guidance | + stage-1 fine-tuning | 0.406 | **1.492** | 0.566 | 0.268 | 0.057 | 0.261 | 0.689 | 48,682 |

The model learns to draw buildings where stage 1 put none (the real buildings are there), so it follows the map less
(IoU 0.854 → 0.689) and splits even more. **Raster + numbers (`out/rd_num/best.pt`) stays the final stage-2 model.**
Logs and scripts in `../archive/progress/stage2_design/option1/`.

Figures of the best pipeline (stage 1 (3) + guidance → raster + numbers) against the original one on 7 test blocks:
`../archive/progress/stage2_design/test1000/fig3_best_pipeline_2d.png` and `fig4_best_pipeline_3d.png` (script `fig_best_pipeline.py`, CPU).
Without guidance: `fig6_noguidance_pipeline_2d.png`, `fig7_noguidance_pipeline_3d.png`; every option per block: `options/block_<row>.png`
(`fig_options.py`); 12 random blocks with buildings under 60 m2 in red: `fig8_final_random_blocks.png`; the 4 samples of 3 blocks:
`fig9_final_four_samples.png` (`fig_samples.py`).

**Option "wall weight" (Nov 28): the extra splits come from the loss, not from stage 1.** On the real map, raster + numbers splits
4,381 real buildings into 6,789 extra pieces (2,739 pieces lie outside real buildings, 1,043 real buildings are merged). The distance
channel had 5x loss weight within 1.5 m of a wall (`w_wall: 4.0`), so missing a wall cost much more than drawing a false one.
Fine-tuned from `rd_num/best.pt` with `w_wall=1.0` (2x) for 2.9 h (25,000 steps, stopped by patience; best val200 0.091 against 0.137).
Checkpoint `out/rd_wall1p0/best.pt`; script `../archive/progress/stage2_design/option_wall/rd_wall.sh`. Test1000:

| Input map | Method | Mean score | Count error | Area WD | Width WD | Length WD | Height WD | Height step WD | Touching error | Map IoU | Buildings (real 31,874) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Real map | Rule | 0.215 | 0.329 | 0.118 | 0.394 | — | 0.086 | 0.379 | 0.269 | 0.858 | 32,396 |
| Real map | Raster + numbers | 0.166 | 0.402 | 0.259 | 0.140 | 0.143 | 0.071 | 0.171 | 0.187 | 0.901 | 38,324 |
| Real map | **+ wall weight 2x** | **0.110** | **0.216** | **0.095** | **0.140** | **0.054** | **0.053** | **0.135** | **0.150** | **0.911** | 34,068 |
| Stage-1 (3) + guidance | Rule | 0.346 | **1.126** | **0.210** | 0.402 | — | 0.172 | 0.356 | 0.330 | 0.830 | 36,390 |
| Stage-1 (3) + guidance | Raster + numbers | 0.388 | 1.719 | 0.460 | 0.189 | — | **0.051** | 0.240 | 0.301 | 0.854 | 47,286 |
| Stage-1 (3) + guidance | **+ wall weight 2x** | **0.288** | 1.231 | 0.265 | **0.116** | 0.176 | 0.066 | **0.214** | **0.276** | **0.862** | 40,424 |

With the real map it beats the rule on every measure; with the stage-1 maps it now beats the rule on the mean score (0.288 vs 0.346)
but still not on count and area. On the real map, false splits halve (6,789 → 3,560 extra pieces) while merged real buildings rise
(1,043 → 1,621): rows of very narrow houses are now sometimes merged. **This is now the final stage-2 model.** Figures:
`fig10/11_wall_real_map*.png`, `fig12/13_wall_stage1_map*.png`; every option per block in `options/` (`fig_wall.py`, `fig_options.py`).
The block outlines in the earlier figures were drawn upside down; fixed Nov 29 in all figure scripts and the figures redrawn.

**Wall-weight sweep and seeds (Dec 3–4): no extra wall weight is best; `rd_wall0p0` is now the final stage-2 model.**
Same fine-tune as `rd_wall1p0` (from `rd_num/best.pt`, lr 1e-4, patience 8) with `w_wall=0.0` (1x, no extra weight) and
`w_wall=2.0` (3x); script `~/stage2_test/exp_dec2.sh` on the A10G. 1x stopped after 2.6 h (best at step 20,000), 3x after 2.9 h.
Every step down is better on val200 and on test1000, so the choice is made on validation:

| Wall weight | val200 | Real map | Stage-1 (3) + guidance | Buildings, real map (real 31,874) |
|---|---|---|---|---|
| 5x (`rd_num`) | 0.137 | 0.166 | 0.388 | 38,324 |
| 3x (`rd_wall2p0`) | 0.105 | 0.128 | 0.322 | 35,666 |
| 2x (`rd_wall1p0`) | 0.091 | 0.110 | 0.288 | 34,068 |
| **1x (`rd_wall0p0`)** | **0.080** | **0.097** | **0.257** | 31,969 |

| Input map | Wall weight | Mean score | Count error | Area WD | Width WD | Length WD | Height WD | Height step WD | Touching error | Map IoU | Buildings |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Real map | 3x | 0.128 | 0.281 | 0.152 | 0.129 | 0.078 | 0.053 | 0.158 | 0.163 | 0.910 | 35,666 |
| Real map | **1x** | **0.097** | **0.163** | **0.022** | 0.173 | **0.046** | 0.053 | 0.136 | **0.140** | **0.913** | 31,969 |
| Stage-1 (3) + guidance | 3x | 0.322 | 1.379 | 0.341 | 0.138 | 0.221 | 0.059 | 0.239 | 0.283 | 0.862 | 43,084 |
| Stage-1 (3) + guidance | **1x** | **0.257** | **1.060** | **0.167** | 0.134 | **0.132** | 0.062 | 0.225 | **0.269** | **0.864** | 36,950 |

1x is now better than the rule on the stage-1 maps on count (1.060 vs 1.126) and area (0.167 vs 0.210) as well. The one
measure that gets worse is width WD on the real map (0.140 → 0.173): with no extra wall loss some narrow row houses are merged.
2x on stage-1 maps without guidance (`nyc_c3`): 0.338 (42,437 buildings); 1x on the same maps is in `diffusion_rd_wall0p0_nyc_c3`.

Seeds: each of the 4 samples per block scored alone (`seed_rd_wall{0p0,1p0}_{oracle,nyc_c3g3p0}_s{0-3}`, script
`~/stage2_test/split_seeds.py`). 1x: 0.097 ± 0.001 on the real map, 0.257 ± 0.005 with guidance (2x: 0.110 ± 0.001, 0.288 ± 0.004).
Figures redrawn with 1x: `stage2_compare.png`, `stage2_dist.png` (block 10706: 9 buildings, real 10), `final3d_*.png` (local only, `../figures/` and `../archive/poster/`).

Where the extra buildings come from (test1000, sample 0): widths match the real ones (median 6.0 m vs 6.2 m; under 4 m 8.0% vs 6.8%),
but buildings under 60 m2 are 42% of the output against 24% of the real buildings, at the same total area. So the excess is small
pieces (rear parts split off, row ends, stage-1 specks), not narrow ones.


Stage 1 gets six numbers per block (coverage, FAR, median floors, residential share, area, unreliable flag); stage 2 so far
only saw the map that stage 1 drew. With `--set numbers=true` the raster model also gets them (`raster_diffusion/numbers.py`,
same formula as stage 1, read from `blocks.parquet` of `NYC_DATA`). They are added to the time embedding through a small
MLP whose last layer starts at zero, so fine-tuning with `--set init=out/rd_full/best.pt` starts exactly at the current model
(checked: same 38 buildings on a val200 block). Old checkpoints load unchanged (`numbers` defaults to false). Tests: 24 pass.

```bash
NYC_DATA=<city> python -m raster_diffusion.train --name rd_num --subset train   --set numbers=true init=out/rd_full/best.pt lr=0.0001 patience=8
```

## Inference flow (raster diffusion, as run for test1000)

| Step | Command | Output | Time (A10G) |
|---|---|---|---|
| 1. Stage-1 maps to blocks | `python -m common.stage1_input --pred_dir <generated>/nyc_c3_test1000 --out out/stage1/nyc_c3.pkl` | one 4 m map per test block | seconds |
| 2. Generate buildings | `python -m raster_diffusion.generate --ckpt out/rd_full/best.pt --core 0.75 [--input out/stage1/nyc_c3.pkl] --out <pred>.jsonl` | one line per block: polygon (WKT) + height per building | about 58 min per 1,000 blocks |
| 3. Score | `python -m common.evaluate --pred <pred>.jsonl --name <name> [--input out/stage1/nyc_c3.pkl]` | `results/<name>/summary.md` | about 2 min |
| 4. Figures | `python ../archive/progress/stage2_design/test1000/fig_test1000.py` (CPU) | `../archive/progress/stage2_design/test1000/fig1_blocks_2d.png`, `fig2_blocks_3d.png` | under 1 min |

Inside step 2, per block: crop and rotate the block to its long axis at 1 m, build the 12-channel condition, run DDIM 50 steps
to get the building mask, distance to own wall and height, take seeds where the distance is at least 0.75 m, grow them with
a watershed into one polygon per building, and give each building the median predicted height. Without `--input` the real
map is used. Coordinates are local to the block window; city coordinates: `X = 562176 + 4*c0 + x`, `Y = 4530688 - 4*r0 - y` (EPSG:32618).

## Final table

```bash
python -m common.rule_split --subset test1000 --out out/rule/test1000_oracle.jsonl
python -m common.evaluate --pred out/rule/test1000_oracle.jsonl --name rule_oracle
python -m common.evaluate --compare rule_oracle diffusion_oracle globalmapper_oracle set_oracle
```

## What has been checked (Nov 24)

On an AWS g5.xlarge (A10G); figures and results in `../archive/progress/stage2_design/` (raw logs stay local). Scores are the mean validation score, lower is better.

| Check | Result |
|---|---|
| Rule baseline on val200 | 0.202 |
| Raster diffusion, gate A | **0.055** (need 0.10): pass. Ceiling of the representation on val200: 0.027 |
| GlobalMapper + map, gate A | **0.177** (need 0.22): pass. Ceiling (encode and decode real val200 blocks): 0.174 |
| Set diffusion, gate A | **0.072** (need 0.15): pass. Ceiling (real buildings as rectangles, val200): 0.065 |
| Speed, training steps on `train` | raster 0.37 s/step (batch 16), set 0.11 s/step (batch 64) |

Gate A only shows that 8 blocks can be memorised; it says nothing about new blocks.

Gate B (Nov 25, 2,000 blocks, val200, real map; full table in `../archive/progress/stage2_design/gateB/RESULTS.md`):

| Method | Mean score | Better than the rule in | Remark |
|---|---|---|---|
| Rule baseline | 0.202 | | |
| Raster diffusion | **0.167** | 3 of 5 | too many buildings |
| Set diffusion | 0.175 (first version 0.216) | 4 of 5 | the first version diverged after 23,000 steps; the fix ran 60,000 steps without diverging |
| GlobalMapper + map | 0.363 (gaussian head 0.366) | 1 of 5 | weak: follows the map poorly (IoU 0.39), score flat from step 6,000 |

Gate C: raster diffusion done (Nov 26), best val200 score 0.153 at step 40,000, stopped at step 60,000 after 8 validations
without improvement (GH200 1.70 h, then A10G 0.89 h). GlobalMapper + map and set diffusion: running with Chenyue and Daehong.

Test1000 (Nov 26, A10G, 1,000 blocks, `results/{diffusion,rule}_{oracle,nyc_c3}`, `results/real_test1000`; raster split threshold `--core 0.75`, chosen on val200):

| Input map | Method | Mean score | Count error | Area WD | Width WD | Height WD | Height step WD | Touching error | Map IoU | Buildings (real 31,874) |
|---|---|---|---|---|---|---|---|---|---|---|
| Real map | Rule | 0.215 | **0.329** | **0.118** | 0.394 | 0.086 | 0.379 | 0.269 | 0.858 | 32,396 |
| Real map | Raster diffusion | **0.188** | 0.455 | 0.275 | **0.152** | **0.076** | **0.214** | **0.216** | **0.885** | 39,192 |
| Stage-1 (3) map | Rule | **0.390** | **1.497** | **0.236** | 0.396 | 0.172 | 0.323 | 0.319 | 0.825 | 38,535 |
| Stage-1 (3) map | Raster diffusion | 0.459 | 2.127 | 0.504 | **0.228** | **0.108** | **0.232** | **0.302** | **0.832** | 49,443 |

With the real map, raster diffusion beats the rule on the mean score and on width, height, height step and touching.
With stage-1 maps it loses on the mean score: it splits the noisier map into too many small buildings (median 46 per block
against 29 real), which drives up count and area errors. Width, height and touching stay better than the rule. The training
noise (`common/noise.py`) is hand-set and does not cover the errors of the stage-1 maps well enough.

With the stage-1 (3) maps generated with classifier-free guidance w = 3 (`out/stage1/nyc_c3g3p0.pkl`, Nov 26, same checkpoints):

| Input map | Method | Mean score | Count error | Area WD | Width WD | Height WD | Height step WD | Touching error | Map IoU | Buildings (real 31,874) |
|---|---|---|---|---|---|---|---|---|---|---|
| Stage-1 (3) + guidance | Rule | **0.346** | **1.126** | **0.210** | 0.402 | 0.172 | 0.356 | 0.330 | 0.830 | 36,390 |
| Stage-1 (3) + guidance | Raster diffusion | 0.391 | 1.679 | 0.456 | **0.187** | **0.093** | **0.251** | **0.311** | **0.846** | 47,324 |

Both methods improve with the better maps (raster .459 → .391, rule .390 → .346); raster still splits too finely, so the gap to the rule stays.

## GlobalMapper + map, test1000 (baseline, Chenyue; Dec 4)

Chenyue's final model (`gm_full/best.pt`, 97,500 steps, 2.2 h on an A100, best val200 score 0.296, temperature 1.0 chosen
on val200), 4 samples per block, trimmed. Real map and stage-1 (3) without guidance were run by Chenyue (Nov 27); stage-1 (3)
with guidance (w = 3) was added on Dec 4 with the same weights and settings (AWS A10G, `globalmapper_map.generate --temperature 1.0
--input out/stage1/nyc_c3g3p0.pkl`). Results: `results/globalmapper_{oracle,oracle_raw,nyc_c3,nyc_c3g3p0}`; predictions in
`out/gm_full/` (not in git).

| Input map | Mean score | Count error | Area WD | Width WD | Height WD | Height step WD | Touching error | Map IoU | Buildings (real 31,874) |
|---|---|---|---|---|---|---|---|---|---|
| Real map | 0.338 | 0.259 | 0.253 | 0.135 | 0.151 | 1.072 | 0.261 | 0.425 | 32,956 |
| Stage-1 (3) map | 0.535 | 1.403 | 0.410 | 0.203 | 0.304 | 1.069 | 0.292 | 0.401 | 39,658 |
| Stage-1 (3) + guidance | 0.488 | 1.094 | 0.373 | 0.174 | 0.288 | 1.087 | 0.295 | 0.408 | 37,576 |

Guidance helps GlobalMapper too (.535 → .488), but it stays the weakest method on every input (with guidance: rule .346, raster
diffusion with wall weight 1x .257). It follows the map poorly (IoU about 0.41 against 0.83-0.86) and its heights are far off;
the frozen decoder caps it at about 0.18 even with perfect latent codes. Without trimming (`globalmapper_oracle_raw`) the real-map
score is 0.277 but buildings overlap (overlap 0.096).
