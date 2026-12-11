# Block by Block: Graph-Conditioned Diffusion for Urban Massing in Context

10-623 Generative AI course project, Carnegie Mellon University: Daehong Kim, James Fu, Chenyue Shen.

Redevelopment often plans several adjacent city blocks together, each with its own targets for coverage, floor area
ratio (FAR), height and use, while the neighbourhood around them stays fixed. Given a real 512 m window of New York City
with 1-4 adjacent blocks masked out and a target table per block, we generate building massing for the masked blocks
in two stages:

- **Stage 1** fills a 4 m class map (street, open ground, residential / non-residential x four height classes) inside
  the target blocks. It uses the architecture of the scene-graph diffusion model of Liu et al. (ICCV 2025) and adds
  (1) block targets on a street-facing block graph, (2) the real map around the blocks as input and (3) classifier-free
  guidance on the graph.
- **Stage 2** splits that map into individual buildings with heights. A raster diffusion model draws each building's
  distance to its own wall at 1 m, and a watershed on that distance separates attached row houses.

The final report is the reference for methods and results; this file maps it to the code.

## Results

Stage 1, first 1,000 test windows (1,817 target blocks, 4 samples each; report Table 1):

| Model | FAR err. | Cov. err. | Height acc. | Boundary | Street wall | CNN acc. (50% best) | Results folder (`stage1/evaluation/results/`) |
|---|---|---|---|---|---|---|---|
| Real map (oracle) | 0.131 | 0.012 | 0.996 | 0 | 0 | 50% | `oracle` |
| GlobalMapper, NYC (sparse prior) | n/a | 0.133 | n/a | 0.836 | 0.059 | 72% (footprint only) | `globalmapper_nyc_prior_test1000`, `fp_globalmapper_nyc_prior_test1000` |
| CityDreamer, NYC | 0.510 | 0.151 | 0.738 | 0.092 | 0.029 | n/a | `citydreamer_nyc_test1000` |
| Liu, as released | 0.733 | 0.273 | 0.725 | 0.210 | 0.057 | 96% | `nyc_baseline_test1000` |
| Base: Liu, true centers | 0.427 | 0.123 | 0.845 | 0.133 | 0.070 | 87% | `nyc_baseline_test1000_gtpos` |
| (1) + targets, street graph | 0.393 | 0.108 | 0.852 | 0.140 | 0.058 | 95% | `nyc_c1_test1000` |
| (2) + real context | 0.359 | 0.083 | 0.825 | 0.370 | 0.005 | 61% | `nyc_c3_test1000` |
| **(3) + guidance w = 3 (final)** | 0.372 | 0.094 | 0.855 | 0.264 | 0.009 | 63% | `nyc_c3g3p0_test1000` |

Stage 2, mean score on 1,000 test blocks (lower is better; report Table 2):

| Method | Real map | Stage-1 (2) maps | Stage-1 (3) maps |
|---|---|---|---|
| GlobalMapper + map | 0.338 | 0.535 | 0.488 |
| Rule split | 0.215 | 0.390 | 0.346 |
| Raster diffusion | 0.188 | 0.459 | 0.391 |
| **+ block targets, wall weight 1x (final)** | **0.097** | **0.296** | **0.257** |

Result folders and the wall-weight sweep: [stage2/README.md](stage2/README.md).

**Names in code and logs.** Stage-1 step (1) is `c1`, step (2) is `c3` (the planned change (2) was not trained) and
step (3) is `c3g3p0` (`c3` sampled with guidance w = 3.0). `nyc_baseline` is Liu's model; `_gtpos` means true block
centers. In `stage1/evaluation/results/`, `seed_*_s{0-3}` scores each sample alone, `fp_*` is the footprint-only CNN test
(building or not) and `nyc_c3_val300_w*` is the guidance sweep on 300 validation windows. Stage 2: `rd_full` is the first
raster model, `rd_num` adds block targets and `rd_wall0p0` (wall weight 1x) is the final model.

## Repository layout

| Folder | Contents | Written by |
|---|---|---|
| `dataset/` | NYC data pipeline: download, footprint-lot linking, blocks and targets, 4 m rasterization, windows and splits ([README](dataset/README.md)) | Daehong |
| `stage1/control-3d-scene/` | Stage-1 model. Code of [Liu et al.](https://github.com/yuhengliu02/control-3d-scene) (commit `9437101`, MIT License), imported unmodified in commit `4b33356`; `git diff -M --stat 4b33356 HEAD -- control-3d-scene stage1/control-3d-scene` lists our changes. NYC configs in `configs/nyc_*.yaml`, run scripts in `scripts/` | Liu et al.; changes James |
| `stage1/evaluation/` | Stage-1 metrics for every model ([README](stage1/evaluation/README.md)); scores in `results/` | James |
| `stage1/baselines/citydreamer_nyc/` | CityDreamer retrained on NYC ([README](stage1/baselines/citydreamer_nyc/README.md)); `citydreamer/` is the zero-shot attempt with the released weights | James |
| `stage1/baselines/globalmapper_nyc/` | GlobalMapper retrained on NYC with the official code (conversion, training, generation) | James |
| `stage1/baselines/globalmapper_replication/` | GlobalMapper reproduced on its released 10K-block dataset; weights in Git LFS | Chenyue |
| `stage2/` | Stage 2: raster diffusion (ours), rule split, GlobalMapper + map, shared data and metrics ([README](stage2/README.md)) | James; `globalmapper_map/` Chenyue; `set_diffusion/` Daehong |
| `docs/research_log.md` | Step-by-step research log (Nov 16 - Dec 4), kept as written | James |
| `archive/` | Progress records of each step (figures, metrics, logs) and the LLM request pilot (`llm_pilot/`, not used in the final system) | all |

## Reproduce

Hardware: one AWS g5.xlarge (NVIDIA A10G, 24 GB; 4 vCPUs; 16 GB RAM) unless noted. Stage-1 models train 12 h each;
stage 2 trains 2.6 + 6.0 + 2.6 h. Report Section 5.3 gives all times.

1. **Data** (`dataset/`, about 30 min, about 2 GB): `cd dataset && bash run_city.sh`. The default data path of the
   stage-1 evaluation and of stage 2 is `dataset/data/processed/city`; set `NYC_DATA` to use another one.
2. **Stage 1** (`stage1/control-3d-scene/`): `scripts/run_baseline.sh` (Liu base), `scripts/run_change1.sh` (step (1)),
   `scripts/run_change3_aws.sh` (step (2)), `scripts/run_c3_guidance_val.sh` (guidance sweep) and
   `scripts/run_c3_guidance_test.sh` (step (3) on test). The scripts were written for our AWS machine
   (`~/genai-final/...`); change the paths at their top.
3. **Stage-1 scores** (`stage1/evaluation/`): `python evaluate.py --pred_dir <generated>/Generated --name <name>` and
   `python c2st.py ...` (CNN test). Sanity checks: `python tests/test_metrics.py` (16 checks).
4. **Stage 2**: see [stage2/README.md](stage2/README.md) (data, tests, the three training steps of the final model, scoring).

Not in the repository: the built data, checkpoints and generated maps (too large), the report's LaTeX source (on
Overleaf), the report-figure scripts and the poster.

## Code from others

| Code | Source | License | Where |
|---|---|---|---|
| Scene-graph diffusion (Liu et al., ICCV 2025) | github.com/yuhengliu02/control-3d-scene, commit `9437101` | MIT | `stage1/control-3d-scene/` |
| CityDreamer (Xie et al., CVPR 2024) | github.com/hzxie/CityDreamer, commit `b3acc0a` | NTU S-Lab License 1.0 | cloned by `stage1/baselines/citydreamer/setup_citydreamer.sh` into `third_party/` (not in git); model files used unmodified |
| GlobalMapper (He et al., ICCV 2023) | github.com/Arking1995/GlobalMapper | see the repository | cloned separately (not in git); used by `stage1/baselines/globalmapper_nyc/` and `stage2/globalmapper_map/` |
