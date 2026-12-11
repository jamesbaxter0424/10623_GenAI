#!/bin/bash
# Classifier-free guidance for change (3), chosen on validation windows only (test untouched).
# Existing checkpoint nyc_c3/latest.tar, 300 val windows x 4 samples, true centres, w in 1.0 1.5 2.0 3.0.
# Writes only generated/nyc_c3_val300_w*, evaluation/results/nyc_c3_val300_w*, logs_cfg/. Shuts down 20 min after the end.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate genai-final
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
CK=/home/ubuntu/genai-final/checkpoints
GEN=/home/ubuntu/genai-final/generated
export NYC_DATA=/home/ubuntu/genai-final/data/city
L=$HOME/genai-final/logs_cfg; mkdir -p $L
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $L/queue.txt; }
stage() { local n=$1; shift; say "START $n"; "$@" > $L/$n.log 2>&1; say "END $n exit $?"; }
N=${N:-300}
cd ~/genai-final/control-3d-scene
[ -f $NYC_DATA/val_subset.json ] || stage subset python tools/nyc_tools.py subset --root $NYC_DATA --out $NYC_DATA/val_subset.json --split val
for W in ${WS:-1.0 1.5 2.0 3.0}; do
  T=${W/./p}
  cd ~/genai-final/control-3d-scene
  stage gen_w$T python launch.py -c configs/nyc_infer_c3_aws.yaml -n nyc_c3_val${N}_w$T \
    --resume_path $CK/nyc_c3/latest.tar --infer_split val --infer_subset $NYC_DATA/val_subset.json \
    --infer_n $N --use_gt_positions true --guidance $W
  cd ~/genai-final/evaluation
  stage eval_w$T python evaluate.py --pred_dir $GEN/nyc_c3_val${N}_w$T --name nyc_c3_val${N}_w$T --split val --n $N
  stage c2st_w$T python c2st.py --pred_dir $GEN/nyc_c3_val${N}_w$T --name nyc_c3_val${N}_w$T --split val --n $N
done
stage fragments python ~/genai-final/progress/step13_change3/fragments.py $GEN/nyc_c3_val${N}_w*
cd ~/genai-final/progress/step13_change3
stage pull python context_pull.py $(for W in ${WS:-1.0 1.5 2.0 3.0}; do echo nyc_c3_val${N}_w${W/./p}; done)
say CFG_ALL_DONE
sleep 1200; say "shutting down"; sudo shutdown -h now
