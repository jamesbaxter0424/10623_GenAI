# Generating Urban Massing in Context from Text and Block Graphs

10-x23 Generative AI course project (Daehong Kim, James Fu, Chenyue Shen).

Given a real 512 m tile of New York City with 1–4 adjacent blocks masked out and a short request, we generate 2.5D building maps for the masked blocks that meet per-block targets (coverage, FAR, height, use) and fit the surrounding city. A language model turns the request into a table of targets, and a graph-conditioned discrete diffusion model adapted from Liu et al. (ICCV 2025) generates the map.

This file is the progress log of the baseline (the original Liu model on NYC data): status, steps, problems and open items. It is updated after every step.

## Repository layout

| Folder | Contents |
|---|---|
| `control-3d-scene/` | Model code. **Adapted from [Liu et al., control-3d-scene](https://github.com/yuhengliu02/control-3d-scene)** (commit `9437101`, MIT License, see `control-3d-scene/LICENSE`). The first commit of this repository imports their code unmodified; all later changes to this folder are ours, so `git diff 4b33356 -- control-3d-scene` lists them. |
| `nyc-massing-data/` | NYC data pipeline (Daehong). The built data (`data/`, about 2 GB) is not in the repository; run the pipeline to rebuild it. |
| `latex/` | Not tracked here. The proposal (`main.tex`) and midway executive summary (`midway.tex`) live in the team's Overleaf project; locally `latex/` is a git clone of that project. |
| `stage2/` | Stage 2: from the 4 m map to individual buildings with heights. Three experiments (raster diffusion, GlobalMapper + map, set diffusion), shared data / metrics / rule baseline. Start at `stage2/README.md` |
| `progress/` | Figures and logs of each step |

## Current status

**Baseline first results are in (Nov 18, 12:08 ET)**: 55 training epochs, 1 hour of localization post-training, generation and scoring on the first 200 test samples. Main finding: **localization is the weakest part**. With true block centers, cell accuracy is 0.42; with the model's own predicted centers it drops to 0.32, and 35% of the masked area is drawn as street. See Step 5.

| Step | Contents | Status |
|---|---|---|
| 0 | AWS environment, data upload, code setup | ✅ Done |
| 1 | Adapter (NYC data → Liu format) + check figures | ✅ Done |
| 2 | Test run, GPU memory and speed | ✅ Done |
| 3 | Overfit 8 tiles | ✅ Done, passed |
| 4 | Full training (12 h) + localization post-training (1 h) | ✅ Done |
| 5 | Test generation (200 samples × 4) + midway figures | ✅ Scores and figures done; midway draft written |
| 8–9 | CityDreamer: zero-shot prep, then retrained on NYC and evaluated on 1,000 windows | ✅ Done (Nov 22) |
| 10 | Change (1): numeric node attributes + street-facing graph; trained 12 h, tested on 1,000 windows, overfitting check on 1,000 training windows | ✅ Done (Nov 23) |
| 11 | GlobalMapper check of Chenyue's run (branch `feature/globalmapper-baseline`, merged locally Nov 23; weights in `globalmapper/`, Git LFS). Also merged: `llm/`, a Qwen3-8B request pilot (40 of 40 requests parsed back; same model generates and parses) | ✅ Checked (training records only) |
| 12 | GlobalMapper retrained on NYC with the official code (James): conversion, 250 epochs / 5.5 h, tested on 1,000 windows in 3 latent modes. Paper-metric replication (Table 2) still open | ✅ Done (Nov 24) |
| 13 | Change (3): real map outside the mask as input; 55 epochs on AWS (12.2 h), tested on 1,000 windows (`progress/step13_change3/RESULTS.md`). Street-wall continuity, coverage and FAR improve; height classes 3+ floors and the boundary height step get worse. Nov 26: the generated heights are pulled toward the neighbours significantly more than in (1) (slope 0.57 vs 0.44; blocks 3+ floors above their neighbours drawn 2.35 floors lower than (1)) | ✅ Done (Nov 25) |
| 14 | Stage 2 code (`stage2/`): data, per-building metrics, rule baseline, three experiments; gate A passed by all three (raster 0.055, GlobalMapper + map 0.177, set 0.072; `progress/stage2_design/`). Gate B (2,000 blocks, `progress/stage2_design/gateB/RESULTS.md`): raster 0.167, set 0.175 (after a fix; the first version diverged), GlobalMapper + map 0.363, rule 0.202; raster and set beat the rule on the mean score. GlobalMapper + map and set diffusion are kept as baselines. Raster gate C done (Nov 26): best val200 score 0.153 at step 40,000, stopped after 8 validations without improvement at step 60,000 (GH200 1.70 h + A10G 0.89 h; `progress/stage2_design/gateB/fig6_raster_full_progress.png`). Test1000 (Nov 26, core 0.75): with the real map raster 0.188 vs rule 0.215; with the stage-1 (3) maps raster 0.459 vs rule 0.390, because raster draws too many buildings on noisy maps (49,443 vs 31,874 real). Hand-over READMEs are ready. GlobalMapper + map and set diffusion gate C with teammates | Gates A, B done (Nov 25); raster C and test1000 done (Nov 26) |
| 15 | Dec 3–4 runs: stage-2 wall weight swept 5x/3x/2x/1x (1x, no extra weight, best on val and test: real map .097, stage-1 + guidance .257; **`rd_wall0p0` is now the final stage-2 model**, see `stage2/README.md`); 4 seeds scored separately for stage 1 (Base, (1), (3), (3)+guidance: std ≤ .010 on every metric) and stage 2 (1x: .097 ± .001 / .257 ± .005); stage-2 2x on stage-1 maps without guidance .338. Results `stage2/results/{diffusion_rd_wall*,seed_rd_wall*}`, `evaluation/results/seed_*` | ✅ Done |
| — | Final report first draft (`latex/Final Report.tex`, sections follow the final rubric; red `\todo{}` marks what is missing) | ✅ Draft (Nov 22) |

**Results**: `progress/step5_baseline/`, `progress/step9_citydreamer_nyc/`, `progress/step10_change1/`, `progress/step12_globalmapper_nyc/`. AWS is shut down.

---

## Quick reference

### Locations

| Location | Contents |
|---|---|
| Laptop `nyc-massing-data/` | Daehong's data pipeline (not modified) |
| Laptop `control-3d-scene/` | Model code (Liu's code + our changes) |
| AWS `~/genai-final/control-3d-scene/` | Same code, used for training |
| AWS `~/genai-final/data/city/` | NYC data (cls / block / water .npy and parquet files) |
| AWS `~/genai-final/checkpoints/` | Training checkpoints |
| AWS `~/genai-final/logs/` | Training logs (text) |
| AWS `~/genai-final/generated/` | Generated results |

### Training health check

`tools/nyc_watch.py` checks a running training every 30 minutes and appends one line to [progress/watch_log.txt](progress/watch_log.txt). It checks for error messages, NaN, whether the tmux session is alive, whether the log has stopped updating for 15 minutes, loss spikes, gradient spikes, and less than 5 GB of free disk. Any of these raises an alert.

Manual check:
```bash
ssh a4-gpu "source ~/miniconda3/etc/profile.d/conda.sh && conda activate genai-final && cd ~/genai-final/control-3d-scene && python tools/nyc_watch.py ~/genai-final/logs/step4_baseline.log"
```

### Common commands (on the laptop)

`a4-gpu` is an alias in `~/.ssh/config`.

```bash
# connect to AWS
ssh a4-gpu

# watch the running training (detach: Ctrl+B, release, then D; training keeps running)
ssh -t a4-gpu tmux attach -t train

# list tmux sessions
ssh a4-gpu tmux ls

# last 30 lines of a log without entering tmux
ssh a4-gpu tail -n 30 ~/genai-final/logs/<name>.log

# loss curves: keep this connection open, then open http://localhost:6006 in a browser
ssh -L 6006:localhost:6006 a4-gpu "source ~/miniconda3/etc/profile.d/conda.sh && conda activate genai-final && tensorboard --logdir ~/genai-final/checkpoints --port 6006"
```

Code is synced to AWS through this repository (push here, pull on AWS).

Activate the environment on AWS:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate genai-final
```

---

## Step log

### Step 0: environment, data, code (done Nov 17)

**What was done**
- **Code**: Liu's repository (`yuhengliu02/control-3d-scene`, commit `9437101`) was imported unmodified as the first commit; our changes follow as separate commits.
- **Conda environment `genai-final`** (AWS only): Python 3.10, PyTorch 2.5.1 + CUDA 12.4, torch_geometric 2.8.1, torch_scatter and Liu's other requirements, plus pyarrow (parquet) and matplotlib (figures). Setup script: AWS `~/genai-final/setup_env.sh`.
- **Data**: the 9 files from `data/processed/city/` needed for training (873 MB) were uploaded and all checksums matched.

**Checks**
- PyTorch sees the A10G and GPU computation works.
- Liu's 2D model builds in the new environment with **59.0M parameters** (128×128, 10 classes).

**AWS machine**: g5.xlarge, A10G 23 GB, 4 vCPUs, 15 GB RAM, Ubuntu 26.04.

### Step 1: adapter (done Nov 17)

**What was done** (commit `f73cbd7`)

| File | New / changed | Purpose |
|---|---|---|
| `datasets/nyc_dataset.py` | new | Adapter: turns one NYC 512 m tile into Liu's graph format |
| `configs/nyc_train.yaml` | new | Full training config |
| `configs/nyc_posttrain_loc.yaml` | new | Localization post-training config |
| `configs/nyc_infer.yaml` | new | Test generation config |
| `utils/nyc_vis.py` | new | Figures (same colors as Daehong's QA figures) |
| `tools/nyc_tools.py` | new | Fixed test subset and check figures |
| `datasets/data.py` | small change | `dataset: nyc` switch |
| `datasets/scene_graph_dataset.py` | small change | Batches also carry the target mask |
| `models/sg_to_bev.py` | small change | Option to sample with true block centers (diagnostic, see below) |
| `generate.py` | small change | NYC mode: 4 samples per tile, saved with the real map and mask as `.npz`, plus comparison figures |
| `train.py` | small change | Wall-clock budget `max_hours`, keep only the newest 2 checkpoints, one log line per print |

**What each block (node) gives the model (27 numbers)**
- **Class (1 of 10)**: residential or non-residential × 4 height classes; empty blocks are "open"; the same ids as the map classes
- **Coarse position (17 numbers)**: Liu's 4×4 partition code, kept as is
- **Exact center**: one cell of the 128×128 grid, used only in training (as in Liu)
- **Edges**: each block connects to its 4 nearest blocks
- **Deliberately not given**: FAR and other numbers, block shape, the surrounding buildings (these are our three changes)

**Which Liu settings changed**

Only what the data requires: classes 11 → 10, node input 34 → 27, map 64 → 128 cells; and one machine limit: data workers 8 → 3. Learning rate, diffusion steps, loss weights and GNN size are **as in Liu**.

**Check figure**: [progress/step1_adapter_check.png](progress/step1_adapter_check.png)

![adapter check](progress/step1_adapter_check.png)

- Dots sit at block centers and their color matches the buildings in the block (e.g. the dark-blue tall block in the first tile); edges connect nearby blocks; magenta outlines are the target blocks. ✅
- Blocks per tile: median 26 (min 12, max 56); edges per tile: median 61.
- Node classes: residential 1–2 floors is the most common (56%); residential and non-residential 13+ are each about 1%.

**Fixed test subset**: `~/genai-final/data/city/test_subset.json`, the 19,380 test samples shuffled with a fixed seed. Every model uses the first n (the midway uses the first 200, with 77/50/47/26 samples of 1/2/3/4 target blocks). **Daehong's evaluation should use the same list.**

**Graph check (Nov 18, after James noticed odd patterns in the check figure)**

500 training tiles, 12,968 nodes:

| What we saw | Cause | Share | Action |
|---|---|---|---|
| Many dots crowded on the tile edge | The block is only partly inside the 512 m tile, and the dot is the center of the visible part | 57.5% of nodes are cut; 6.2% show fewer than 20 cells (about 320 m²) | **Fixed (Nov 18)**: blocks with fewer than 20 visible cells are dropped. Target blocks are always kept (samples keep at least 48 m of context around them, so they are always fully inside) |
| Long edges crossing other blocks | kNN uses straight-line distance between centers and ignores whether blocks face each other across a street. Near the tile edge or next to parks, the 4 nearest can be far away | 4.3% of edges are longer than 200 m (median 118 m) | Kept. **This is a known weakness of the baseline**; change 1 switches to street-facing edges |
| Some dots have more than 4 edges | If A picks B among its 4 nearest but B does not pick A, the edge is still added (both directions) | mean 4.7, max 9 | Expected |
| A chain of dots along an arc (tile 40846) | Brooklyn tax block 3-08914 is split by small streets into pieces a–h, each a narrow block with a row of 10–17 houses | — | Expected, these are real blocks |
| Dots outside their block | The center of an L- or U-shaped block falls outside it | 0.7% | Kept |

**After dropping edge slivers** (same 500 tiles):

| | Before | After |
|---|---|---|
| Nodes per tile | 25.9 | **24.3** |
| Nodes with fewer than 20 visible cells | 6.2% | **0** |
| Target blocks dropped by mistake | — | **none (1122 / 1122 kept)** |
| Edges longer than 200 m | 4.3% | 5.1% (with fewer edge dots, the 4 nearest are slightly farther) |

New check figure: [progress/step1_adapter_check_filter20.png](progress/step1_adapter_check_filter20.png) (the same 8 tiles, each with 1–2 fewer edge dots).

**Diagnostic mode**: with `use_gt_positions: true`, generation uses the true block centers and skips localization. Comparing it with normal generation separates errors from misplaced blocks and errors from what is drawn.

### Step 2: test run and speed (done Nov 17)

50 real training steps on real data (`tools/nyc_bench.py`):

| Item | Result |
|---|---|
| Time per step (batch 16) | **0.226 s** |
| One epoch of training data | **13.1 min** |
| Share of time waiting for data | 1% (4 CPUs are enough) |
| Peak GPU memory | **5.2 GB** / 23 GB |
| Loss | 17.9 → 7.4, decreasing, no NaN ✅ |
| Generating one map (100 steps) | 0.47 s |

**Decision**: keep Liu's batch size of 16. Memory allows more, but changing it would change Liu's training settings and the baseline would no longer be the original.

### Step 3: overfit 8 tiles (done Nov 17, ✅ passed)

**Procedure** (`scripts/run_overfit.sh`, log AWS `~/genai-final/logs/step3_overfit.log`):
1. Train on 8 training tiles for 80 epochs (4,000 steps, about 9 minutes)
2. Post-train localization for 40 epochs (about 2 minutes)
3. Generate the same 8 tiles, 4 samples each, with true centers and with the model's predicted centers

**Loss**

| | Epoch 1 | Epoch 40 | Epoch 80 |
|---|---|---|---|
| diffusion | 5.51 | 0.15 | **0.03** |
| localization | 7.37 | 0.04 | — |

**Results inside the mask**

| Metric | True centers | Predicted centers |
|---|---|---|
| Cell accuracy | **100%** | **92.7%** |
| Building / not accuracy | 100% | 96.4% |
| Building coverage error | 0.000 | 0.016 |
| Dominant height class accuracy | 100% | 89% |
| Difference between the 4 samples | 0% | 14% |

**Conclusion**: with true centers the model reproduces all 8 tiles **exactly**, so the whole path data → graph → model → sampling → saving is wired correctly. With predicted centers it sometimes moves a whole block elsewhere, so the 4 samples differ. This is the original Liu behavior: sampling draws positions with Gumbel noise (tau = 2).

![overfit sample 3](progress/step3_overfit_sample3.png)
![overfit sample 5](progress/step3_overfit_sample5.png)

> Panels: real map | masked (white is the masked area) | 4 generated samples. Magenta outlines are the target blocks. These 8 tiles happen to be in Lower Manhattan.

### Step 4: full training (done Nov 18)

**Result (run 3)**: Nov 18, 03:55–15:55 UTC, the full 12 hours, **55 epochs**.
- Diffusion loss: 6.0 in epoch 1 → 4.6 in epoch 5 → 4.25 in epoch 40 → 4.20 in epoch 55. Almost flat after epoch 40, i.e. converged.
- That is about 0.26 nats per cell; random guessing is 2.30, so about 1/9 of it (the loss is summed over the 16 maps of a batch and divided by the number of cells, see `models/diffusion.py:160`).
- Gradient norm stayed around 1.1 with no spikes; every 30-minute health check was OK.
- Localization: finished 16:55 UTC after 37 epochs. Loss 8.76 → 7.07, still decreasing at the end, so **the 1-hour budget was not enough** (random guessing is ln(16384) = 9.70).
- Checkpoints: `checkpoints/nyc_baseline/epoch50.tar`, `epoch55.tar`, `latest.tar`; `checkpoints/nyc_baseline_loc/latest.tar`.

**Training runs**

`scripts/run_baseline.sh` runs, in order:

| Stage | Contents | Time | Output (AWS) |
|---|---|---|---|
| 4a | Main training on all 55,813 training tiles | 12 h budget, about 55 epochs | `checkpoints/nyc_baseline/` |
| 4b | Localization post-training | 1 h budget | `checkpoints/nyc_baseline_loc/` |
| 5 | First 200 samples of the fixed test subset, 4 samples each, with predicted and with true centers | about 15 min | `generated/nyc_baseline_test200*/` |
| 5 | Quick metrics | 1 min | `generated/nyc_baseline_test200_metrics.txt` |

- A checkpoint every 5 epochs; only the newest 2 plus `latest.tar` are kept, about 2 GB.
- **If the run stops**: `ssh a4-gpu`, then `tmux new -s train "RESUME=1 bash ~/genai-final/control-3d-scene/scripts/run_baseline.sh 2>&1 | tee -a ~/genai-final/logs/step4_baseline.log"` resumes from the last checkpoint. Note that the time budget restarts from zero.

**Run 1 (Nov 18, 03:21–03:38 UTC, stopped)**: Liu's original settings (learning rate 0.004, no gradient clipping). Epoch 1 was normal and diffusion fell to about 5.1, but at steps 600–700 of epoch 2 it jumped to about 15.8 and was still 7.5 at step 1,200. Log kept: `logs/step4_baseline_run1_lr004_noclip.log`.

**Run 2 (Nov 18, 03:43–03:53 UTC, stopped)**: stopped to drop edge slivers, before any checkpoint; log in `logs/step4_baseline_run2_clip_nofilter.log`. One setting changed: `clip_norm: 1.0` (gradient clipping, which limits how far one step can move the weights). Learning rate and all other settings are as in Liu. The training log was also changed:
- Each line shows **the mean of the last 100 steps** instead of the running mean of the epoch, so spikes are visible
- A `grad_norm` column (gradient norm before clipping); a sudden jump means unstable training

At the start: diffusion 13.0 → 7.7 (first 300 steps), grad_norm 18 → 5.8.

**Run 3 (from Nov 18, 03:55 UTC, the final run)**: same as run 2 plus `min_visible_cells: 20` to drop edge slivers (#10). At the start: diffusion 13.2 → 8.9, grad_norm 16.9 → 7.0 (first 200 steps).

**What each number in the log means**

```
epoch 2/1000 iter 600/3488 | total: …, diffusion: …, recon: …, seg: …, grad_norm: … | 0.26 h
```

| Field | Meaning | How to read it |
|---|---|---|
| `epoch` | Epoch number (one epoch = all 55,813 tiles once). 1000 is only an upper limit; training stops at 12 h | |
| `iter` | Step within the epoch (16 tiles per step, 3,488 steps per epoch) | |
| `total` | Total loss = 0.6 × diffusion + 0.2 × recon + 0.2 × seg | lower is better |
| `diffusion` | How well the model recovers the real map from a noised one | **most important**, should keep falling |
| `recon` | Whether the GNN can tell which blocks are connected (random ≈ 1.39) | staying near 0.9 is normal |
| `seg` | Whether the GNN keeps each block's class (random over 10 classes ≈ 2.3) | falls quickly to near 0 |
| `grad_norm` | Size of the update before clipping | a sudden jump = unstable |
| `0.26 h` | Training time so far | stops at 12 h |

### Step 5: test generation and scores (done Nov 18)

First 200 samples of the fixed test subset (`test_subset.json`), 4 samples each, **scored only inside the target blocks**; brackets are 95% confidence intervals. Two settings:
- **Predicted centers**: the official baseline; the model predicts each block's position.
- **True centers**: diagnostic; the model is given each block's true center, which separates localization errors from drawing errors.

| Metric | Meaning | Predicted centers (official) | True centers (diagnostic) |
|---|---|---|---|
| cell_acc | Share of cells with the exact class (10 classes) | **0.317** [0.301, 0.333] | 0.417 [0.402, 0.432] |
| bldg_acc | Building / not building correct | 0.554 [0.539, 0.568] | 0.594 [0.584, 0.603] |
| cov_err | Building coverage error (lower is better) | 0.278 [0.262, 0.296] | 0.118 [0.107, 0.130] |
| hclass_acc | Dominant height class correct | 0.760 [0.715, 0.804] | 0.861 [0.824, 0.897] |
| use_acc | Dominant use (residential / not) correct | 0.782 [0.739, 0.825] | 0.863 [0.821, 0.901] |
| diversity | Share of cells that differ between the 4 samples of one input | 0.610 | 0.536 |
| street_in_mask | Share of target cells drawn as street (real: 0) | **0.350** | 0.107 |

Full output: `progress/step5_baseline/nyc_baseline_test200_metrics.txt`. Figures of the first 24 samples: `progress/step5_baseline/pred_pos/` (predicted centers) and `progress/step5_baseline/gt_pos/` (true centers); the same file name in both folders shows the same sample.

#### Figure 1: training curves

![loss curves](progress/step5_baseline/step5_loss_curves.png)

- **Left (main model)**: the biggest drop is from epoch 1 to 2, then a slow decline that is almost flat after epoch 40; more training would help little at this setting.
- **Right (localization)**: the dashed line is random guessing (9.70). The loss reaches 7.07 and **is still falling at the end**; the 1-hour budget cut it off. This is why localization is the weakest part.

#### Figure 2: score comparison

![metrics](progress/step5_baseline/step5_metrics.png)

Orange is the official result (predicted centers), blue the diagnostic (true centers), black bars are 95% confidence intervals. **The gap between orange and blue is the cost of localization errors.** It is largest in the two rightmost groups: coverage error 0.28 vs 0.12, and street in the mask 0.35 vs 0.11.

#### Figure 3: generated examples

Each figure, left to right: **real map | input (white = masked target blocks, magenta outline) | 4 generated samples**. The title's `cell acc.` is the mean cell accuracy of the 4 samples inside the outline. Colors: gray = street, light green = open, blues = residential (darker = taller), oranges = non-residential (darker = taller).

> Note: the baseline does not see the surrounding map and **draws the whole tile itself**, so differences outside the magenta outline are expected. Look inside the outline and at the overall street direction and grid.

**Example 1: `43146`, Queens row houses (2 target blocks, both labeled residential 3–5 floors), the clearest case of the localization problem**

Predicted centers (official): accuracy inside the outline 0.25

![43146 pred](progress/step5_baseline/pred_pos/43146.png)

True centers (diagnostic): accuracy inside the outline 0.50

![43146 gt](progress/step5_baseline/gt_pos/43146.png)

- Top: misplaced blocks turn the streets into large gray areas and curved roads; in some samples the outline is almost all street (sample 3).
- Bottom: the same model with true centers immediately draws the diagonal street grid and rows of 3–5 floor row houses (mid blue), very close to the real map. **The model can draw; it fails on position.**

**Example 2: `16148`, low-density Queens (target block labeled non-residential 1–2 floors), the same problem**

Predicted centers: 0.22 inside the outline

![16148 pred](progress/step5_baseline/pred_pos/16148.png)

True centers: 0.31 inside the outline

![16148 gt](progress/step5_baseline/gt_pos/16148.png)

- Samples 1–3 on top show a large gray area in the middle, the hole left by misplaced blocks.
- The bottom streets look normal, but the non-residential buildings (light orange) inside the real outline are not drawn; most samples leave it open. This is an example of **one label not describing a block** (D7).

**Example 3: `59415` (Brooklyn) and `79698` (Queens), the best case with true centers (regular 1–2 floor residential)**

![59415 gt](progress/step5_baseline/gt_pos/59415.png)

![79698 gt](progress/step5_baseline/gt_pos/79698.png)

- Street direction, block size and the density of 1–2 floor houses (light blue) are right; accuracy inside the outline is 0.45–0.50.
- The 4 samples arrange buildings differently but plausibly, so the model is **diverse** rather than memorizing.
- In `79698`, samples 2 and 4 put non-residential buildings (orange) inside the outline, an example of a wrong use class.

**Example 4: `5626` (Bronx) and `9498` (Brooklyn), common failures**

![5626 gt](progress/step5_baseline/gt_pos/5626.png)

![9498 gt](progress/step5_baseline/gt_pos/9498.png)

- `5626`: the lower half of the real map is a large park (light green), but the model scatters buildings over it. The park is one node in the graph with a class and a center but no size, so **the model does not know block size or shape**. Change 2 (polygon allocation) addresses this.
- `9498`: too few buildings inside the outline; samples 3 and 4 are almost empty. The real block has a 6–12 floor building (dark blue) in its upper left that none of the 4 samples draws. The single label (residential 1–2 floors) hides the few tall buildings (D7); the numeric attributes of change 1 should help.

**Conclusions from the figures and scores**
1. **Localization is the weakest part.** Misplaced blocks shift the streets of the whole tile, often leaving large gray areas or curved roads (`43146.png`, `16148.png`). 35% of the masked area becomes street, and coverage error is 2.4× that with true centers.
2. **With true centers the drawing is reasonable.** Street direction, block grid and row houses are right (clear in `gt_pos/43146.png`). Dominant height class and use are about 86% correct.
3. **Exact detail cannot match.** The baseline only knows each block's class and approximate position, not the real building shapes, so exact cell accuracy is low (0.42). This is expected and is what changes 1–3 target.
4. **The baseline does not see the surroundings.** It generates the whole 512 m tile, inventing the context, so it does not join the real surroundings. Change 3 (context input) addresses this.
5. **Numbers for tall blocks are unreliable** (D3): only 4 target blocks of 13+ floors in the first 200 samples.

**Possible improvements (without making the baseline unfair)**
- Localization trained for only 1 hour and was still improving. It could train longer, but every model must get the same time; decide with the team before changes 1–3.
- The midway report shows both results: predicted centers as the official baseline, true centers to show where the bottleneck is.

### Step 6: evaluation code (done Nov 19, on the laptop)

Code in `evaluation/`; definitions and references of every metric in `evaluation/README.md`. All models share it; the input is one `.npz` per test window (`gen`, `gt`, `mask`), the format the baseline already writes.

| Group | Metrics |
|---|---|
| Condition | Cov. err., FAR err. (plus median relative error), Height acc. (area-weighted median, empty blocks excluded), Res. err. (floor-area residential share), hit rate; use accuracy in the text only |
| Surroundings | Boundary (WD of height difference to facing blocks), Street wall (WD of street wall ratio), street wall vs neighbour |
| Realism | CNN two-sample test on the block alone (`c2st.py`, conda env `genai`), Footprint (WD of four region measures) |
| Diversity | pairwise cell disagreement of the 4 samples |
| Statistics | block-cluster bootstrap, paired model comparison (`--compare`) |

**Checks**: all 16 checks of `tests/test_metrics.py` pass (the real map gives 0 / 1; raised heights, removed buildings and shuffled cells move each metric the right way). CNN test: real vs real 0.50, real vs shuffled 0.88.

**Oracle row (real map, first 1,000 test windows, 1,817 target blocks, `evaluation/results/oracle/`)**

| Metric | Value [95% CI] |
|---|---|
| FAR err. | 0.131 [0.116, 0.148] (median relative error 9.2%) |
| Cov. err. | 0.012 [0.011, 0.013] |
| Height acc. | 0.996 |
| Res. err. | 0.070 [0.067, 0.074] (use accuracy 96.9%) |
| Hit rate | **0.56** (even the real map, see below) |
| Boundary, Street wall, Footprint | 0 |
| CNN acc. | 0.50 |

**Findings**
- **The FAR floor is 0.13, not the 0.22 of the data audit**: 0.22 averaged all valid blocks, while the first 1,000 test windows are more low-rise. The oracle row of the midway Table 2 should use the measured values.
- **A ±10% hit rate is strict for FAR**: even the real map meets it for only 56% of blocks because four height classes are coarse. **Decision (Nov 19): keep ±10% and read it against the oracle's 56%.**
- The oracle row of midway Table 2 now uses the measured values (0.13 / 0.01 / 1.00 / 0.07 / 0 / 0 / 50% / 0), pushed to Overleaf.
- Fitted floors per height class: 1.53 / 3.42 / 7.13 / 25.08.

### Step 7: final evaluation of the baseline on 1,000 test windows (done Nov 20)

On AWS, the existing checkpoints generated the first 1,000 test windows × 4 samples (predicted and true centers, about 31 min each), followed by the evaluation and CNN test (about 17 min). Script `control-3d-scene/scripts/run_eval1000.sh`, log `progress/step7_eval1000.log`, results `evaluation/results/nyc_baseline_test1000*/`. **The instance was stopped afterwards.**

| Metric | Liu (predicted centers) | Liu + true centers | Oracle (real map) |
|---|---|---|---|
| FAR err. ↓ | 0.733 [0.697, 0.775] | 0.427 [0.401, 0.458] | 0.131 |
| FAR median relative error ↓ | 68.5% | 32.1% | 9.2% |
| Cov. err. ↓ | 0.273 | 0.123 | 0.012 |
| Height acc. ↑ | 0.725 | 0.845 | 0.996 |
| Res. err. ↓ | 0.245 | 0.186 | 0.070 |
| Use accuracy (text only) | 79.8% | 89.2% | 96.9% |
| Hit rate ↑ | **2.8%** | 10.7% | 56.0% |
| Boundary ↓ | 0.210 | 0.133 | 0 |
| Street wall ↓ | 0.106 | 0.073 | 0 |
| Street wall vs neighbour ↓ | 0.057 | 0.070 | 0 |
| Footprint ↓ | 0.223 | 0.159 | 0 |
| Diversity | 0.596 | 0.529 | — |
| CNN acc. (→ 50%) | **96.4%** (90.9–98.4%) | 86.9% (74.8–98.5%) | 50% |

**Paired comparison** (true − predicted centers, same 1,817 blocks): FAR error −0.31, coverage error −0.15, height accuracy +0.12, residential-share error −0.06, hit rate +0.08; **all intervals exclude 0**.

**Reading**
- **Targets are almost never met**: only 2.8% of blocks meet FAR and coverage within ±10% with predicted centers, 10.7% with true centers (56% for the real map). The baseline knows classes but not numbers, which change 1 addresses.
- **Localization is the largest single problem**: every condition metric improves significantly with true centers.
- **Generated blocks are easy to spot**: the CNN separates them 96% of the time (87% with true centers). The CNN varies a lot across the 5 splits (75–98%); more windows or repeats should stabilise it.
- Street wall vs neighbour is slightly worse with true centers (0.070 vs 0.057); a small gap, to be revisited with change 3.

The two Liu rows of midway Table 2 are filled and the Baseline results paragraph has a summary sentence, pushed to Overleaf.

**Midway scope (Nov 20)**: the retrieval baseline and the no-GNN ablation are **removed from the midway plan for now** (Table 2, introduction, related work, methods, Q4, timeline). The research questions are Q1–Q3; if short of time, (1) and (3) are trained first.

**Midway baseline section (Nov 20)**: Table 1 now shows the 1,000-window metrics that do not fit in Table 2 (FAR relative error, hit rate, use accuracy, street wall vs. neighbour, CNN) with a real-map column, replacing the old 200-sample table. The baseline paragraph explains the under- and over-building and adds a fourth reason the numbers are correct (the evaluation reproduces the oracle); compute is now 16.5 GPU-hours (about $17). Finding: with learned centers target blocks are 16% built (real 42%); with true centers 39%, but street edges are overbuilt (25% vs. 21%), which is why street wall vs. neighbour gets worse. **The text now fills exactly four pages with no slack**, so filling the TODOs needs matching cuts.

**Main baseline is now Liu with true centers (Nov 20)**: block positions and outlines are inputs of our task, and the learned localization is no better than guessing (loss 7.07 vs. ln 1024 = 6.93). The baseline therefore places nodes at their true centers at sampling; the trained model is unchanged (training already used true centers). The release with learned centers stays as a **reference row** ("Liu, as released"), showing the cost of learning a known position and motivating change (2). Consequences:
- Table 2 rows are "Liu, as released (reference)" and "Liu, true centers (baseline)"; (1)–(3) are **cumulative on the baseline**. Table 1 columns are swapped.
- **Change (1) samples with true centers and needs no localization head** (about 1 GPU-hour saved per model).
- Result folders keep their names: `evaluation/results/nyc_baseline_test1000_gtpos` is the baseline, `nyc_baseline_test1000` the reference.
- The text still fits in four pages.

**Midway AI-use section shortened (Nov 20)**: James makes the design decisions; the AI implements and suggests, and James reviews before adopting. Checks are (1) reviewing AI proposals (e.g. true centers, dropping Out-Block, a literature basis for each metric) and (2) testing the code (plots on the real map, 8-tile overfit, reproducing the oracle row). The duplicate true-center example was removed from Human work. About two lines of slack.

**Midway cuts (Nov 20)**: Chenyue's new GlobalMapper section (table and figure for one block, #1824) and LLM request pilot put the text about one page over. GlobalMapper is now one sentence at the end of Planned experiments (replacing "replication numbers will sit next to the published ones"); the LLM pilot is one sentence in the Requests paragraph; Chenyue's AI use is one sentence; the compute paragraph covers both AWS and Colab; `\linenumbers` removed. `fig/GlobalMapper_Baseline_Generation.png` stays in Overleaf, unused. Later: the baseline details table moved into Experiments (main table is now Table 1, details Table 2); the baseline approach paragraph lost about two lines; the credits paragraph was shortened; **all red TODO markers were removed** (Daehong's human work, Daehong's AI use and instance uptime were dropped unfilled). Local and Overleaf layouts differ a lot; page count is judged on Overleaf.

**Response to proposal feedback (Nov 20)**: grader 1 found the port of Liu and the fairness of the comparison underspecified, and the changes "mostly adapting the pipeline". (a) The baseline paragraph now states what it sees (every block as a node, the targets' use and height class) and does not see (numeric targets, the map of the surroundings), and that changes (1) and (3) add exactly these, so each row of Table 1 measures one added input; (b) the main-method paragraph opens with the three changes as three hypotheses (categorical nodes cannot carry density, learned placement discards known geometry, a model blind to its surroundings cannot continue street walls or height transitions); (c) the AI-use paragraphs are shorter and "50 requests a week" became "a random sample". The requested **model figure** is left for the final report; the **template** issue is skipped for now.

### Step 8: CityDreamer baseline, preparation (Nov 20, in progress)

**Why**: COHO's code is not released. CityDreamer (CVPR 2024) releases code and weights, generates semantic and height maps (a grid like ours) and **sees the surroundings** when it fills a region, so it is a "context but no targets" baseline. We use the **released weights without training** (zero-shot).

**Input**: only the real map of the window with the target blocks masked; no text, targets, graph or land use.
1. Our 4 m map -> its layout: height field (metres) + one-hot of six classes, 9 x 9 px per cell (0.444 m/px, close to its 0.45 m).
2. The VQGAN encodes it into tokens (16 px, about 7 m).
3. Tokens touching a target block are masked; the sampler fills them from the surroundings (32 steps, as in its inference).
4. Back to our 4 m grid inside the target blocks only; the real map elsewhere; saved in the evaluation format.

**Checked in the code**:
- Heights are in **metres** (OSM building heights).
- Masked filling is **built in**; CityDreamer extends cities this way.
- Untagged ground is trained as **road**, so it cannot tell open ground from road; non-building cells inside a block become **open**.
- **No land use**: generated buildings are written as residential; **Res. err. and Use acc. are n/a**; the CNN test uses `--collapse_use`.
- The authors' demo ships **New York** height and segmentation maps, so the pre-training data likely include New York and may cover our test districts. This can only flatter the baseline; to be stated in the report.
- The checkpoint stores multi-GPU names (`module.`) and the release loads with `strict=False`, which would silently skip weights; we strip the prefix and load strictly.

**Done**:
- Code in [baselines/citydreamer/](baselines/citydreamer/): `run_citydreamer.py` (conversion, masked sampling, back-conversion, saving, figures, resumable), `setup_citydreamer.sh`, `README.md`.
- `evaluation/c2st.py`: new `--collapse_use`.
- AWS: CityDreamer (commit `b3acc0a`) in `~/genai-final/third_party/CityDreamer`; conda env `citydreamer` (clone of `genai-final` plus easydict).
- Conversion self-test: exact round trip on the first 20 test windows, on the laptop and on AWS.

**Blocked**: `LayoutGen.pth` is only on the authors' download page, which needs a **browser verification step**; it cannot be fetched by script (Hugging Face has only the 3D rendering weights). Place it at `~/genai-final/checkpoints/citydreamer/LayoutGen.pth` on AWS.

**Next (GPU)**: strict weight loading and encode/decode check, then two windows with figures and timing, then decide on the 1,000 windows.

**Later decision (Nov 21)**: the zero-shot model was trained on different data, so it is not a fair comparison; we **retrain CityDreamer from scratch on NYC** instead (the same standard as for GlobalMapper). The zero-shot code stays in `baselines/citydreamer/` but is not pursued; retraining does not need the gated checkpoint.

### Step 9: CityDreamer retrained on NYC (Nov 21–22, done)

Code in [baselines/citydreamer_nyc/](baselines/citydreamer_nyc/), separate from the zero-shot version. It is the **"context, no targets"** baseline.

**Same as our models**: the Liu baseline's training windows (55,813), our 10-class 4 m maps (no conversion; land use kept, so every column of Table 1 can be filled), the same 1,000 test windows and evaluation, and the **same 12 GPU-hour training budget** (VQGAN 4 h + sampler 8 h).

**Kept from CityDreamer**: model code unmodified; 512-word codebook; sampler 24 x 512, 256 steps; its losses and optimisers (VQGAN: Adam, lr = 4.5e-6 x batch; sampler: Adam 2e-4, 7,500-step warm-up, reweighted ELBO, batch 10); random flips; inference with 32 steps, known tokens fixed and masked tokens filled.

**Changes (to be stated in the report)**: 7 -> 10 input/output channels; 512 -> 128 resolution; channel factors `[1,1,2,2,4]` -> `[2,2,4]` (x4 downsampling, the same 32 x 32 tokens and attention level); no height L1 or smoothness loss (no height channel); VQGAN batch 2 -> 16 (32 did not fit); bf16 autocast (codebook lookup in float32); 1,000 epochs -> 4 + 8 hours.

**Measured on the A10G**: VQGAN 0.76 s/step (batch 16, 19 GB); sampler 0.58 s/step; generation 4.5 s per window (4 samples). The whole pipeline (both stages, unconditional samples, target filling, outside of the targets unchanged) was first run end to end on a small model.

**Full run** (`run_pipeline.sh`, tmux `cdnyc`, started Nov 21 21:32 UTC, about 13 hours):
1. VQGAN memorises 8 windows, reconstruction >= 0.95 (gate)
2. VQGAN 4 h; validation reconstruction >= 0.85 (gate; otherwise x2 downsampling)
3. Sampler memorises 8 windows
4. Sampler 8 h
5. Figures on validation windows only: unconditional samples and filled target blocks

**Result (finished Nov 22 10:07 UTC, no errors; AWS shut down)**:
- Gate 1: reconstruction 1.00; gate 2: validation reconstruction **91.8%** (building cells 89.1%), passed.
- Sampler 8 h, 49,406 steps; validation rw_elbo 0.815 -> **0.669**, still falling slowly at the end.
- Unconditional samples: **streets form a curved network, not NYC's grid**; building class proportions look plausible.
- Target filling: the surroundings stay unchanged; the filled blocks roughly match the heights and uses around them; the 4 samples differ.
- Figures and logs in [progress/step9_citydreamer_nyc/](progress/step9_citydreamer_nyc/); checkpoints on AWS in `~/genai-final/checkpoints/citydreamer_nyc/`.

**Test (Nov 22, `run_test.sh`; 1,000 windows x 4 samples, 55 min; AWS shut down after)**. Results in `evaluation/results/citydreamer_nyc_test1000` and `..._recon_test1000`; figures in `progress/step9_citydreamer_nyc/test_viz/`.

| Metric | Liu, true centers | CityDreamer (NYC) | VQGAN recon. (ceiling) |
|---|---|---|---|
| FAR rel. err. (median) | **.321** | .402 | .113 |
| Cov. err. | **.123** | .151 | .021 |
| Height acc. | **.845** | .738 | .984 |
| Use acc. | **.892** | .812 | .965 |
| Hit rate | **.107** | .068 | .467 |
| Boundary (WD) | .133 | **.092** | .021 |
| Street wall vs neighbour | .070 | **.029** | .002 |
| Footprint (WD) | .159 | **.126** | .087 |
| Diversity | .529 | .570 | 0 |
| CNN acc. | 87% | 94% | 93% |

Reading: seeing the surroundings helps **continuity with the neighbours** (street wall, boundary, footprint), but without the targets CityDreamer **misses the requested density** (worse FAR, coverage, height, use than Liu). The CNN test is not usable for this model: even the reconstruction of the real map is detected 93% of the time, so the CNN picks up the VQGAN decoder's texture, not the layout.

### Step 10: change (1), numeric node attributes + street-facing graph (Nov 22–23, done)

**What changes** (on top of the true-center baseline, everything else identical): each node gets 6 numbers after the 27 baseline features (coverage, log1p FAR, log1p(median floors)/2, residential share, log10(area)/5, an "unreliable" flag; invalid blocks are zeroed and flagged), and the 4-nearest-neighbour edges are replaced by **street-facing edges** from `edges.parquet` with 2 edge features (facing length / 100 m, capped at 500 m; street width / 30 m). GATConv uses `edge_dim=2`. Loss, optimiser, 12 h budget, condition dropout and position masking are unchanged. Code: `datasets/nyc_dataset.py` (`numeric=True, graph="street"`), `models/gnn.py`, `configs/nyc_train_c1.yaml`, `configs/nyc_infer_c1.yaml`, `scripts/run_change1.sh`; pre-training check `tools/nyc_c1_check.py` (baseline input unchanged; no NaN; 5.7% of nodes flagged unreliable; median edges per window 57 kNN vs 42 street; 22 of 48,439 nodes without a street edge).

**Run** (`run_change1.sh`, tmux `c1`, Nov 22 21:26 – Nov 23 10:17 UTC): overfit gate cell accuracy 0.999; 12 h training, 55 epochs; test generation 31 min; evaluation 10 min.

**Training loss** (diffusion term, epoch mean): below the baseline at every epoch, by about 0.05 early and 0.035 late; final 4.170 vs 4.204. Both curves were still falling slowly (about 0.01 per hour) when the 12 h budget ended.

**Test, 1,000 windows x 4 samples, true centers** (`evaluation/results/nyc_c1_test1000`):

| Metric | Baseline (true centers) | Change (1) | Paired difference (95% CI) |
|---|---|---|---|
| FAR err. (mean) | .427 | **.393** | -.035 [-.050, -.018] significant |
| FAR rel. err. (median) | .321 | **.282** | |
| Cov. err. | .123 | **.108** | -.015 [-.018, -.012] significant |
| Height acc. | .845 | .852 | +.008 [-.004, +.019] n.s. |
| Res. err. | .186 | **.178** | -.009 [-.015, -.002] significant |
| Use acc. | .892 | .901 | |
| Hit rate | .107 | .114 | +.007 [-.003, +.017] n.s. |
| Boundary (WD) | .133 | .140 | |
| Street wall vs neighbour | .070 | **.058** | |
| Footprint (WD) | .159 | **.092** | |
| Diversity | .529 | .495 | |
| CNN acc. (-> 0.5) | .869 [.748, .985] | .951 [.926, .965] | |

**By target height class** (median FAR rel. err. / height acc.; n = target blocks over 4 samples):

| Class | n | Baseline | Change (1) |
|---|---|---|---|
| 1–2 floors | 1,636 | .309 / .898 | **.262 / .925** |
| 3–5 floors | 338 | .340 / .672 | **.318** / .623 |
| 6–12 floors | 78 | **.345 / .535** | .418 / .388 |
| 13+ floors | 9 | .449 / .250 | .598 / .306 |

Reading:
- The numbers help where they were expected to: **FAR, coverage and residential share are significantly better**, mostly in low-rise blocks (77% of targets). Height accuracy and hit rate did not change significantly.
- **Footprint shapes and street wall vs neighbour improved** although the change adds no map information; the facing edges and the density numbers seem to place buildings more realistically.
- **Tall blocks got worse** (6–12 floors: height acc. .535 -> .388). Only 78 block-samples (about 20 blocks), so this is uncertain, but the direction matters for Manhattan-type blocks.
- **The CNN separates change (1) from real maps more easily** (95% vs 87%; the baseline's interval is wide). Not explained yet; diversity also fell slightly.

**Overfitting check** (`run_c1_traineval.sh`, 1,000 training windows, same ordering rule as the test set, 40 min; `evaluation/results/nyc_c1_train1000`): within each height class the training windows score only slightly better than the test windows (median FAR rel. err. 1–2 floors .244 vs .262; 3–5 floors .298 vs .318; 6–12 floors .428 vs .418). Overall numbers differ more because the training sample has more tall blocks (10% vs 4% of targets at 6+ floors), so they are not comparable directly. **No sign of strong overfitting.** `evaluate.py` gained a `--split` option (default `test`) for this check.

Results, logs and 24 test figures in [progress/step10_change1/](progress/step10_change1/). AWS shut down Nov 23 10:58 UTC.

### Step 11: check of Chenyue's GlobalMapper run (Nov 23)

Sources: Chenyue's branch (merged, `globalmapper/`), the official repo [Arking1995/GlobalMapper](https://github.com/Arking1995/GlobalMapper) (`train_gnn.yaml`, `train.py`, `graph_trainer.py`, `model.py`, `test.py`) and the paper ([He & Aliaga, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/He_GlobalMapper_Arbitrary-Shaped_Urban_Layout_Generation_ICCV_2023_paper.html), Sec. 4, Tables 1–2). The branch holds weights, config and logs, **not the code or any generated layouts**, so the checks below are on the training records only.

![GlobalMapper training curves (Chenyue)](globalmapper/training/training_progress.png)

**Training vs the paper**

| | Paper | Chenyue (Nov 23) |
|---|---|---|
| Data | 119,236 blocks from 28 North American cities (incl. NYC), 80/20 | released 10K sample, 8,000 / 2,000 |
| Config | lr 0.001; loss weights geometry 4.0, categories 1.0, KL 0.5 | identical to the repo's `train_gnn.yaml` (batch 200, latent 512, 30 x 4 template) |
| Training length | "typically converges in 10^5 iterations (9 h on one A5000)" | 50 epochs x 40 batches = **2,000 iterations (2% of the paper)** |
| Learning rate | 0.001 | 0.001 -> 0.0003 at epoch 14 -> 0.00009 at epoch 19 (see below) |

- **The curves are flattening but the run is short.** Validation existence accuracy 0.836 -> 0.975 (+0.001 over the last 10 epochs); validation geometry loss (position + size, summed) 11,937 -> 2,419, still falling about 1% per 5 epochs.
- **The learning-rate drops come from the official code, not from a mistake by Chenyue.** `graph_trainer.py` calls `scheduler.step()` every batch, so the MultiStepLR milestones 600 and 800 (meant as 60% and 80% of 1,000 epochs) are reached after 600 and 800 *batches*. With 40 batches per epoch that is epochs 15 and 20, which matches the log. Any run of the released code behaves the same; the replication should state it.
- **Train and validation accuracy are computed differently in the official code**: training thresholds sigmoid(logit) at 0.5, validation thresholds the raw logit at 0.5 (a probability of about 0.62). The two curves should not be compared directly.
- **No height.** The released model has heads for existence, position, size, shape type (6) and IoU only; `height_weight: 4.0` in the config is not used anywhere. In the paper, the per-building features are existence, center (x, y), **(w, h) = width and height of the building's 2D oriented bounding box** (a plan dimension, not a vertical height), shape type and occupancy ratio (Sec. 3.1); vertical height is added only in one Chicago example (Sec. 4.4, "we trained building height from [27] as additional building features"). **A NYC baseline from this model has no height**, so the height columns of Table 1 cannot be filled from it.

**Sampling at test time (the issue Chenyue noted)**

- `test.py` defaults to `is_reconstruct = True`: each validation block is **encoded** and decoded again (z from the block's own posterior). That is reconstruction, not generation.
- With `is_reconstruct = False` it samples z from a Gaussian fitted to encoded latents (`val_least_loss_geo_sample_stats`, a file the script never writes), not from N(0, I). The paper (Sec. 3.2) states the prior is a standard Gaussian, so this is a departure in the released code.
- Chenyue's README says she used "empirical posterior-mean latent sampling". Whether that means each block's own posterior mean (reconstruction) or one Gaussian over all blocks (generation) is **not clear** without her notebook. This decides which paper table her numbers can be compared with:

| Paper table | Protocol | GlobalMapper | Fits which sampling |
|---|---|---|---|
| Table 2 (ablations) | one-to-one on 1,000 validation blocks | Overlap 1.06%, Out-Block 1.25%, Pos-E 3.10%, Cov-E 0.36% | reconstruction (each block's own latent) |
| Table 1 (main) | 1,000 generated vs 1,000 real layouts, set-to-set | L-Sim 22.45, Overlap 1.42%, Out-Block 0.89%, FID 14.94, WD(bbox) 1.45, WD(count) 0.06 | generation (sampled latent) |

**Verdict**: whether the run reaches the paper's accuracy **cannot be told yet**: no paper metric has been computed, and the branch has no generated layouts. With 2% of the paper's iterations and 8% of its data, a gap is expected.

**What is needed for the replication (§1.7)**, in order:
1. Chenyue's GlobalMapper code or notebook, and which latent she used.
2. Run Table 2's protocol on 1,000 validation blocks in reconstruction mode and compute Overlap, Out-Block, Pos-E and Cov-E. These four need no FID or rendering, and Table 2 states the protocol precisely, so this is the most direct comparison.
3. If time allows: Table 1 (generation; L-Sim, Overlap, Out-Block, WD). FID needs the paper's rendering, so it can be left out with a note.
4. Optional: train longer. 10^5 iterations on the 10K sample is about 2,500 epochs (about 9 h on an A5000 per the paper).

**For the NYC baseline**: besides converting NYC blocks and rasterising to 4 m, GlobalMapper gives footprints without heights or use. It can fill the realism columns (footprint, boundary, street wall), not the height or use columns.

### Step 12: GlobalMapper retrained on NYC with the official code (Nov 23, done)

James took GlobalMapper over from Chenyue. Code in [baselines/globalmapper_nyc/](baselines/globalmapper_nyc/); the official repository is cloned unmodified on AWS (`third_party/GlobalMapper`) and imported by our scripts. It is the **"layout model, no targets, no height"** baseline (group B).

**Conversion of NYC blocks to the official format** (`prep_nyc.py`; the format is not documented, so it was read off the released processed graphs with `reverse_format.py`):
- One graph per block, 30 x 4 template (120 slots). The release's canonical transform (medial axis of the block, outline simplified by 0.5 m for speed); for about 1% of blocks whose axis is not a single line, a straight axis through the minimum rotated rectangle is used instead.
- Buildings go to slots by side of the axis (rows 0/1; rows 2/3 for the inner buildings when a side has more than 30) and nearest position bin. Features as in the release: existence, position, size of the oriented bounding box, shape type (6 classes, from the ratio of area to bounding box and the number of reflex corners), occupancy ratio; 64 x 64 block mask and block scale as the condition. Standardised with training-split statistics.
- Blocks with more than 120 buildings are dropped: train 22,237 of 22,519 blocks, validation 1,440 of 1,445, test 7,299 of 7,385 (as for our other models, NYC train / validation / test splits).
- Round trip (convert, then the release's inverse transform, then draw on the 4 m grid): coverage error 0.002 against the real map.
- Bug in the release: `get_k_angle` is called but never defined (patched in our wrapper).

**Training** (`train_nyc.py`, `run_pipeline.sh`): official model, losses, loss weights, optimiser (Adam, lr 0.001), batch 200 and transforms. Changes: our splits; stop after 250 epochs or 12 h; compatibility shims only (`networkx.read_gpickle`, `np.float`, no tensorboard). Overfit gate on 8 blocks first (geometry loss 2,955,510 -> 13.2, existence accuracy 0.993, passed).
- 250 epochs in **5.5 h** (Nov 23 19:06 – Nov 24 00:36 UTC), about 28,000 iterations (28% of the paper's 10^5).
- As in Step 11, the release steps the scheduler per batch, so the learning rate fell to 3e-4 at epoch 5 and 9e-5 at epoch 7 and stayed there.
- Validation geometry loss 17,851 -> 1,994 and still falling (2,227 -> 1,994 over the last 50 epochs); validation existence accuracy 0.987. Training loss is about 4x below validation at the end (3.0k vs 12.4k), so the model fits the training blocks more closely, but validation was still improving. Best checkpoint (lowest validation loss) at epoch 243; weights on AWS in `~/genai-final/checkpoints/globalmapper_nyc/`.
- **First two attempts wasted about 2.5 h with the GPU idle**: the release's dataset re-scans the whole data folder on every `len()` call (8.6 min per epoch). Found with `py-spy`; fixed by caching the count (1.3 min per epoch). Logs `gm_pipeline_run1_slow.log`, `gm_pipeline_run2_slow.log` on AWS.

![GlobalMapper NYC training curves](progress/step12_globalmapper_nyc/training_curves.png)

**Generation** (`gen_nyc.py`) on the same 1,000 test windows x 4 samples. Each target block is decoded with its own block mask; rectangles go back through the release's inverse transform, are shrunk to the predicted occupancy, and drawn on the real map inside the target block (parts outside the block are cut). Three ways to choose the latent:
- **random**: the release's `test.py` generation mode, z from a Gaussian fitted to encoded validation blocks.
- **prior**: the paper's sparse-prior generation (Sec. 4.4, not in the release): z = distance-weighted mean of the encodings of the 5 nearest non-target blocks in the window, plus noise with half the latent std (the paper gives no noise scale). This is how GlobalMapper can use the surroundings.
- **recon** (reference only, not a baseline): the real target block's own encoding. It shows what the model's representation can do when it knows the answer.

10 of 2,126 target blocks had no graph (more than 120 buildings) and were left empty. About 35 buildings per block per sample. 2 minutes per mode.

**Test, 1,000 windows x 4 samples.** GlobalMapper draws every building as one class (no height, no use), so FAR, height, use, hit rate and boundary are **not meaningful for it** and are left out. Only the class-free columns:

| Metric (lower is better) | Liu, true centers | Change (1) | CityDreamer (NYC) | GM random | GM prior | GM recon (reference) |
|---|---|---|---|---|---|---|
| Cov. err. | .123 | **.108** | .151 | .147 | .133 | .062 |
| Street wall (WD) | **.073** | .081 | .081 | .117 | .131 | .064 |
| Street wall vs neighbour | .070 | .058 | **.029** | .084 | .059 | .014 |
| Footprint (WD) | .159 | **.092** | .126 | .231 | .214 | .137 |
|   region area | **.092** | .098 | .102 | .117 | .145 | .123 |
|   region convexity | .086 | **.027** | .133 | .192 | .126 | .069 |
|   nearest-region distance | .171 | **.068** | .085 | .197 | .124 | .071 |
|   regions per ha | .288 | **.177** | .185 | .415 | .463 | .283 |
| Diversity (-) | .529 | .495 | .570 | .384 | .267 | .064 |

Paired difference prior - random: coverage error -.014 [-.018, -.009], significant. Results in `evaluation/results/globalmapper_nyc_{random,prior,recon}_test1000`; logs, generation counts and figure in [progress/step12_globalmapper_nyc/](progress/step12_globalmapper_nyc/).

![GlobalMapper NYC test examples](progress/step12_globalmapper_nyc/test_examples.png)

Reading:
- **Generated GlobalMapper layouts are the weakest on every class-free column** except coverage, where they are close to CityDreamer. The figure shows why: the model scatters many small separate rectangles, while NYC blocks are rows of attached buildings that merge into long strips on the 4 m grid. Regions per hectare and nearest-region distance are off the most.
- **The sparse prior helps a little**: coverage and street wall vs neighbour get better than random (taking the neighbours' style), with less diversity.
- **The representation is not the limit; choosing the latent is.** With the block's own encoding (recon), coverage error falls to .062 and street wall vs neighbour to .014, better than every generative model. This supports the planned stage 2 (group C): condition GlobalMapper on the stage-1 coarse map of the target block, which carries much of what recon gets from the true block, and add a height head.
- **Not checked against the paper's own metrics** (Overlap, Out-Block, Pos-E, Cov-E of Table 2). That replication on the released 10K sample is still open.

AWS shut down Nov 24 01:12 UTC.

### Step 13: change (3), the real map outside the mask as input (Nov 25–26, done)

Full tables in [progress/step13_change3/RESULTS.md](progress/step13_change3/RESULTS.md).

**Finding for the report: context against the user's request.** Adding the real surroundings improves the overall measures (coverage error .108 → .083, FAR error .393 → .359,
street wall vs neighbour .058 → .005, C2ST .951 → .608, i.e. more realistic). The price is that **the user's height request is overridden by the surroundings**:
the generated heights follow the neighbours more strongly than in (1) (slope 0.57 vs 0.44, difference +0.13 [0.05, 0.20]), and blocks at least 3 floors
taller than their neighbours are drawn 8.1 floors too low, 2.35 floors [1.31, 3.50] lower than (1). This is a trade-off between the context condition and the
user's condition. Part of the tall-building error is shared by all models ((1) already misses those blocks by 5.8 floors: few tall blocks in the data, and
neighbour nodes in every graph); the context makes it worse by about 40%. Analysis: `progress/step13_change3/context_pull.py` (CPU, reads `pairs.csv`).
Possible fixes, not tried (they need stage 1 retrained): drop the context at random during training, or weight the node condition more at generation
(classifier-free guidance). On the stage-2 side, passing the six block numbers (including median floors) to stage 2 as well would let it correct heights that stage 1 drew too low.

**Classifier-free guidance, no retraining (Nov 26, 300 validation windows only).** (3) was trained with the graph condition dropped 10% of the time,
so generation can push toward the graph: `logits = null + w (cond - null)`. From w = 1 to w = 3: height accuracy .571 → .610, use accuracy .868 → .922,
FAR error 1.338 → 1.218, street wall .050 → .027, C2ST .660 → .608, slightly fewer fragments; coverage unchanged (all paired differences significant except coverage).
The pull toward the neighbours stays (slope 0.68 → 0.67; tall blocks still about 8.7 floors too low). Generation takes twice as long. Table in RESULTS.md;
code `models/diffusion.py` (`guidance`), tests `control-3d-scene/tests/test_guidance.py`. w = 4 and 5 were also tried; **w = 3 chosen** (beyond it coverage, street wall and C2ST get worse). **Test with w = 3 (Nov 26, scored once):** height accuracy .825 → .855 (same as (1)), use .868 → .913, residential error .190 → .165,
footprint .112 → .069, street wall .037 → .025, fewer fragments (26.6 patches per window, real 25.6, was 28.9); coverage .083 → .094 and
FAR .359 → .372 slightly worse; C2ST .608 → .631. The pull toward the neighbours shrinks (tall blocks 8.1 → 7.3 floors too low).
Stage 2 on these maps: raster diffusion .459 → .391 (49,443 → 47,324 buildings), rule split .390 → .346. Full table in RESULTS.md.

---

## Data audit (Nov 18)

Script: `tools/nyc_data_audit.py`. Full output on AWS in `~/genai-final/logs/data_audit.txt`. Ordered by impact on the project:

| # | Finding | Numbers | Impact | Suggestion | Owner |
|---|---|---|---|---|---|
| D1 | **The 10-class map cannot give exact FAR**: only 4 height classes, so 6 and 12 floors look the same | Even the **real map** gives a median FAR error of 13% (MAE 0.29); MAE 3.6 for 13+ blocks | Generated FAR error has a floor that no model can go below; without knowing it, the model looks worse than it is | Add a "real map" row to the evaluation table. Fit floors per height class on training data (result: 1.5 / 3.4 / 7 / 24 floors) | Daehong (evaluation) |
| D2 | **Test tiles overlap heavily** | Each location is covered by about 28 tiles; the 19,380 test tiles equal about 700 non-overlapping tiles | A bootstrap over tiles gives intervals that are **too narrow** | Bootstrap clustered by block (only 10 test districts, too few to cluster by district). **Impact (Nov 18): small.** The first 200 samples have 415 distinct target blocks out of 422, and only 22 pairs of tiles overlap by more than half; the first 1,500 have 2,520 distinct out of 3,213. Overlap in training acts as random cropping. All models use the same samples, so rankings are unaffected | Daehong (evaluation) |
| D3 | **Almost no tall buildings in the test set** | Only **4** target blocks of 13+ floors and 26 of 6–12 floors in the first 200 samples; 168 (0.4%) of 13+ in the whole test set | Height class accuracy on tall blocks is meaningless with 4 samples | Build a separate tall-block test subset and report it apart, or redo the split | Team |
| D4 | **The 4 m grid merges adjacent buildings** | 33 buildings per block become 11 connected regions on the map; 3–5 floor row houses merge 4 to 1 on average; in 23% of blocks 5 or more buildings merge into one region | Building size and spacing measures count regions, not buildings, so they cannot be compared directly with GlobalMapper's numbers computed on real footprints | Use the **same grid method** for real and generated maps; call them "building regions" in the report. **Impact (Nov 18): small.** Of the proposal's metrics, only building size / spacing distributions are affected; condition error, Out-Block, boundary continuity, the CNN real/fake test and diversity are per cell and unaffected. Comparison between models stays fair | Daehong, Chenyue |
| D5 | **No overfitting check during training** | 55 epochs × about 29 tiles per location, so each place is seen over a thousand times | Liu's code has no validation loss during training | Compute validation loss of each checkpoint after training and pick the best (can be added to Step 5) | James |
| D6 | **FAR in Queens and Staten Island is about 25% above PLUTO** | Median far_fp / PLUTO: QN 1.23, SI 1.26, about 1.0 elsewhere; 40% of QN and SI blocks differ by more than 30% | No effect on the generator, which learns far_fp consistent with the map. For the language step, a user's "FAR 1.0" in the official sense would be off by over 20% in these boroughs | Daehong to check the cause (pitched roofs counted as an extra floor, garages included); or state in the report that FAR is computed from footprints | Daehong |
| D7 | **One class label does not describe a block** | Only 68% of building cells in a block match its label; in 17% of blocks fewer than half do; 14% of cells are taller than the label | A built-in limit of the baseline, and **concrete motivation for change 1** | Use as motivation in the report | — |
| D8 | **5.5% of context blocks failed the validity checks** | Causes include FAR disagreeing with PLUTO, water, construction, too large or too small | Small for the baseline. In change 1 these blocks would carry **possibly wrong numbers** as context | In change 1, add an "unreliable" flag or mask their numbers | James (change 1) |
| D9 | **Water is drawn as street** | 6% of training tiles are more than 10% water; 4% of "street" cells are water | Small, but metrics such as "buildings on streets" should exclude water | Exclude water with `water.npy` in evaluation | Daehong |
| D10 | **No Staten Island in the validation set** | Staten Island has only 3 districts; one went to test, none left for validation | Staten Island is not represented when tuning on validation | Discuss together with a re-split | Team |

Two other known points:
- Daehong's `dataset.py` maps the empty-block height class -1 to 0 (same as 1–2 floors). Change 1 must handle this when using `node_attr`; our adapter already handles it separately.
- Validation is denser and test sparser (see open decisions).

---

## Problems

| # | Problem | Status | Handling |
|---|---|---|---|
| 1 | Only 23 GB free disk on AWS | ✅ Solved | Deleted an old course folder (42 GB); **58 GB** free after environment and data |
| 2 | Laptop GPU has only 6 GB, not enough for training | ✅ Solved | Use the AWS A10G |
| 3 | AWS has only 4 CPUs | ⚠️ Note | Data workers reduced from Liu's 8 to 3; measured in Step 2, not a bottleneck |
| 4 | Each checkpoint is about 0.7 GB | ⚠️ Note | Liu saves every 100 epochs; we keep only the newest few to save disk |
| 5 | The AWS IP changes after a stop/start | ⚠️ Note | Update `HostName` of `a4-gpu` in the laptop's `~/.ssh/config` |
| 6 | The instance is billed while running | ⚠️ Note | About $1 per hour; stop it in the AWS console when not in use |
| 7 | Water is labeled "street" (class 0) on the map | ⚠️ Data | No effect on the baseline (water is never masked), but street statistics include water. Discuss with Daehong whether to add a class |
| 8 | Liu's position code quirk: the top-left cell uses slot 0 and slot 1 is never used | ℹ️ Kept | Liu's original code; the baseline stays faithful to it |
| 9 | Liu's learning rate 0.004 made the loss spike in epoch 2 (diffusion from about 5 to about 16) | ✅ Handled | Gradient clipping `clip_norm: 1.0` (an existing option in Liu's code, off by default), retrained. **All three changes use the same setting** for a fair comparison; the report states that this is the only training setting that differs from Liu |
| 10 | The graph in the check figure looked odd (dots on the tile edge, long edges across blocks, an arc of dots) | ✅ Checked, not a bug; edge slivers dropped | Statistics on 500 tiles, see "Graph check" under Step 1. Blocks cut by the tile edge down to a small corner carry the whole block's class (and, in change 1, the whole block's FAR), which is misleading, so **blocks with fewer than 20 visible cells (320 m²) are dropped** (`min_visible_cells: 20`) and training was restarted (run 3). **All three changes use this setting too** |

---

## Open decisions and to-do

### Team decisions

- [ ] **Baseline edges**: each block connects to its 4 nearest blocks (agreed by James). Street-facing edges are part of change 1 and cannot be used in the baseline. Waiting for team confirmation.
- [ ] **Re-split the data?** (ask Daehong): validation drew many tall districts (median FAR 1.57) while test is almost all low-rise (only 0.4% 13+), so scores across splits are not comparable.
- [ ] **Size of the final test set** (ask Daehong): all 19,380 samples × 4 take about 11 hours per model, 55 hours for 5 models. Suggest a fixed 1,000–2,000 samples, also used by the evaluation code.
- [ ] **Output format for evaluation** (ask Daehong): how generated results should be saved so his code can read them directly.
- [ ] **Finer height classes? (D1)**: 4 classes limit how exactly FAR can be controlled. A change must be decided **before change 1 starts on Nov 21**, since the baseline would be retrained on the new map. Suggestion: keep 4 classes and report the real-map error floor.
- [ ] **The 4 `[TEAM DECISION]`s**: mixed use, garages and buildings under construction, whether to exclude FAR mismatches, split fractions.
- [ ] **Update the proposal numbers**: block counts and correlations should use the full-city values; confirm how the link rate of 1.000 is computed.

### Next (Steps 4–5)

- [x] No spike at step 600 of epoch 2 (where run 1 spiked): in run 3, diffusion stayed at 4.9–5.1 and grad_norm at 1.0–1.4 over steps 500–1,600 of epoch 2 ✅
- [x] First checkpoint OK (Nov 18, 05:00 UTC, epoch 5): 0.69 GB per checkpoint, 56 GB free; about 13 minutes per epoch as estimated. Diffusion over the first 5 epochs: 6.0 → 4.6 ✅
- [x] Full training finished (Nov 18, 15:55 UTC, 55 epochs) ✅
- [x] Localization, generation and scoring finished (17:08 UTC); scores and figures copied to the laptop ✅
- [x] Midway draft: `latex/midway.tex` (the proposal `main.tex` is unchanged). New figure `latex/fig/baseline_samples.pdf` (43146, 59415, 5626, both settings) and a spare `latex/fig/baseline_metrics.pdf`. Red TODOs are for Daehong and Chenyue; compile on Overleaf to check the 4-page limit ✅ (Nov 18)
- [ ] (Optional) Validation loss to confirm no memorization (D5), a few minutes
- [ ] Decide with the team how long localization trains for every model (currently 1 hour, not converged)
- [ ] Fix checkpoint name sorting in `nyc_watch.py` (shows epoch5 instead of the newest; display only)
- [ ] **The instance is idle; stop it when not in use** (54 GB free)

---

## Compute (A10G)

> Measured in Step 2; the estimates and measurements are close.

| Item | Estimate | Measured |
|---|---|---|
| Environment setup | 20–30 min | **about 10 min** |
| Data upload (873 MB) | a few minutes | **2 min** |
| One training step (batch 16) | 0.2–0.3 s | **0.226 s** |
| One epoch (55,813 tiles) | about 13 min (8–25 min) | **13.1 min** |
| Full training | 12 h, about 50 epochs | 12 h ≈ **55 epochs** |
| Localization post-training | 30 min – 1 h | **1 h (budget), 37 epochs, not fully converged** |
| One generated map (100 steps) | about 0.5 s | **0.47 s** |
| 200 samples × 4 | about 10 min | **6.3 min** (per setting) |
| Whole baseline pipeline | about 13.5 h | **13 h 13 min** (03:55–17:08 UTC) |

**GPU time for the whole project**: about 75–80 hours (4 models × 12 h of training + test generation + debugging margin), about $80.
