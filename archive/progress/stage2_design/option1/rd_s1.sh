#!/bin/bash
# Option 1 on top of option 2: fine-tune rd_num with real stage-1 (3) + guidance maps of 7,528 training blocks (p 0.5),
# checkpoints chosen on stage-1 maps of val200 blocks. Then test1000 on the stage-1 guidance maps and the real map.
# Code from ~/stage2_dev2. Shuts down 20 min after the end.
L=$HOME/stage2_test/logs_s1; mkdir -p $L
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $L/queue.txt; }
stage() { local n=$1; shift; say "START $n"; "$@" > $L/$n.log 2>&1; say "END $n exit $?"; }
sudo shutdown -c 2>/dev/null
source ~/miniconda3/etc/profile.d/conda.sh && conda activate genai-final
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
CK=/home/ubuntu/genai-final/checkpoints; GEN=/home/ubuntu/genai-final/generated
export NYC_DATA=/home/ubuntu/genai-final/data/city STAGE2_DATA=$HOME/stage2_test/stage2/data STAGE2_OUT=$HOME/stage2_test/out_rd
D=$HOME/stage2_dev2/stage2; O=$STAGE2_OUT; P=$HOME/stage2_test/venv/bin/python
# 1. stage-1 maps of the val200 blocks (checkpoint selection)
cd ~/genai-final/control-3d-scene
stage gen_val python launch.py -c configs/nyc_infer_c3_aws.yaml -n nyc_c3g3p0_val200 --resume_path $CK/nyc_c3/latest.tar \
  --infer_split val --infer_subset $D/out/stage1/val200_windows.json --infer_n 1000 \
  --use_gt_positions true --guidance 3.0 --samples_per_input 1 --png_n 0
cd $D
stage cut_val $P -m raster_diffusion.stage1_train cut --subset val200 --windows out/stage1/val200_windows.json \
  --pred_dir $GEN/nyc_c3g3p0_val200 --out $O/stage1/val200_c3g3p0.pkl
# 2. reference: rd_num scored the same way (stage-1 val maps, training-time validation settings)
stage ref $P -c "
from common import train_utils as T
from common.metrics import score_predictions
from common.records import load, stage1_maps
from raster_diffusion.model import build
from raster_diffusion.sampling import block_seed, predict
dev = T.device()
for name in ('rd_full', 'rd_num'):
    m, cfg = T.load_best('$O/' + name + '/best.pt', build, dev)
    maps = stage1_maps('$O/stage1/val200_c3g3p0.pkl')
    va = [r for r in load('val200')[:cfg['val_blocks']] if r['row'] in maps]
    res = score_predictions(va, lambda r, x, s: predict(m, r, x, cfg, cfg['sample_steps'], block_seed(r['row'], s), dev), maps=maps)
    print('REF', name, len(va), 'blocks', {k: round(float(v), 4) for k, v in res.items() if k in ('score', 'count_err', 'wd_area', 'wd_height', 'buildings_pred', 'buildings_real')})
"
# 3. fine-tune
stage train $P -m raster_diffusion.train --name rd_num_s1 --subset train \
  --set numbers=true init=$O/rd_num/best.pt stage1_train=$O/stage1/train_c3g3p0.pkl p_stage1=0.5 \
  val_maps=$O/stage1/val200_c3g3p0.pkl lr=0.0001 patience=8 max_steps=60000 max_hours=5.0 workers=3
# 4. test once
S1=$O/stage1/nyc_c3g3p0.pkl
stage gen_c3g $P -m raster_diffusion.generate --ckpt $O/rd_num_s1/best.pt --core 0.75 --input $S1 --out $O/rd_num_s1/test1000_nyc_c3g3p0.jsonl
stage eval_c3g $P -m common.evaluate --pred $O/rd_num_s1/test1000_nyc_c3g3p0.jsonl --name diffusion_num_s1_nyc_c3g3p0 --input $S1
stage gen_oracle $P -m raster_diffusion.generate --ckpt $O/rd_num_s1/best.pt --core 0.75 --out $O/rd_num_s1/test1000_oracle.jsonl
stage eval_oracle $P -m common.evaluate --pred $O/rd_num_s1/test1000_oracle.jsonl --name diffusion_num_s1_oracle
say RD_S1_ALL_DONE
sleep 1200; say "shutting down"; sudo shutdown -h now
