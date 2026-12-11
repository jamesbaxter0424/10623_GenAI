#!/bin/bash
# Option 1, step 1: stage-1 (3) + guidance w = 3 maps for 4,000 training windows (1 sample each), cut per training block,
# and a fragment check against the test maps. Queued after rd_num.sh. Training is NOT started here.
# Shuts down 40 min after the end unless cancelled (sudo shutdown -c) to start the training.
L=$HOME/stage2_test/logs_s1train; mkdir -p $L
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $L/queue.txt; }
stage() { local n=$1; shift; say "START $n"; "$@" > $L/$n.log 2>&1; say "END $n exit $?"; }
say "waiting for RD_NUM_ALL_DONE"
until grep -q "RD_NUM_ALL_DONE" $HOME/stage2_test/logs_num/queue.txt 2>/dev/null; do sleep 60; done
tmux kill-session -t num 2>/dev/null
sudo shutdown -c 2>/dev/null
say "rd_num done, starting"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate genai-final
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
CK=/home/ubuntu/genai-final/checkpoints; GEN=/home/ubuntu/genai-final/generated
export NYC_DATA=/home/ubuntu/genai-final/data/city
D=$HOME/stage2_dev2/stage2; NAME=nyc_c3g3p0_train4000
cd ~/genai-final/control-3d-scene
stage gen python launch.py -c configs/nyc_infer_c3_aws.yaml -n $NAME --resume_path $CK/nyc_c3/latest.tar \
  --infer_split train --infer_subset $D/out/stage1/train_windows.json --infer_n 4000 \
  --use_gt_positions true --guidance 3.0 --samples_per_input 1 --png_n 8
stage fragments python ~/genai-final/progress/step13_change3/fragments.py $GEN/$NAME $GEN/nyc_c3g3p0_test1000
export STAGE2_DATA=$HOME/stage2_test/stage2/data STAGE2_OUT=$HOME/stage2_test/out_rd
cd $D
stage cut $HOME/stage2_test/venv/bin/python -m raster_diffusion.stage1_train cut --windows out/stage1/train_windows.json \
  --pred_dir $GEN/$NAME --out $STAGE2_OUT/stage1/train_c3g3p0.pkl
say S1TRAIN_DONE
sudo shutdown -h +40
