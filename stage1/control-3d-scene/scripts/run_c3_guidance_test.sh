#!/bin/bash
# Change (3) + classifier-free guidance (W chosen on val300) on the 1,000 test windows x 4 samples, true centres,
# then the existing raster diffusion (core 0.75) and the rule split on those maps. Test scored once.
# Writes only generated/nyc_c3g*_test1000, evaluation/results/nyc_c3g*, stage2_test/out_rd/{stage1,rd_full,rule}/*c3g*,
# stage2_test/stage2/results/*c3g*, logs_c3g/. Shuts down 20 min after the end.
W=${W:?set W}; T=${W/./p}; NAME=nyc_c3g${T}_test1000
source ~/miniconda3/etc/profile.d/conda.sh && conda activate genai-final
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
CK=/home/ubuntu/genai-final/checkpoints
GEN=/home/ubuntu/genai-final/generated
export NYC_DATA=/home/ubuntu/genai-final/data/city
L=$HOME/genai-final/logs_c3g; mkdir -p $L
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $L/queue.txt; }
stage() { local n=$1; shift; say "START $n"; "$@" > $L/$n.log 2>&1; say "END $n exit $?"; }
say "W=$W"
cd ~/genai-final/control-3d-scene
stage gen python launch.py -c configs/nyc_infer_c3_aws.yaml -n $NAME \
  --resume_path $CK/nyc_c3/latest.tar --infer_n 1000 --use_gt_positions true --guidance $W
cd ~/genai-final/evaluation
stage eval python evaluate.py --pred_dir $GEN/$NAME --name $NAME
stage c2st python c2st.py --pred_dir $GEN/$NAME --name $NAME
stage cmp_c3 python evaluate.py --compare results/$NAME results/nyc_c3_test1000
stage cmp_c1 python evaluate.py --compare results/$NAME results/nyc_c1_test1000
stage fragments python ~/genai-final/progress/step13_change3/fragments.py $GEN/nyc_c3_test1000 $GEN/$NAME
cd ~/genai-final/progress/step13_change3
stage pull python context_pull.py nyc_c1_test1000 nyc_c3_test1000 $NAME
# stage 2 on the new maps
export STAGE2_DATA=$HOME/stage2_test/stage2/data STAGE2_OUT=$HOME/stage2_test/out_rd
P=$HOME/stage2_test/venv/bin/python; O=$STAGE2_OUT; S1=$O/stage1/nyc_c3g${T}.pkl
cd ~/stage2_test/stage2
stage s1_input $P -m common.stage1_input --pred_dir $GEN/$NAME --out $S1
stage rd_gen $P -m raster_diffusion.generate --ckpt $O/rd_full/best.pt --core 0.75 --input $S1 --out $O/rd_full/test1000_nyc_c3g${T}.jsonl
stage rd_eval $P -m common.evaluate --pred $O/rd_full/test1000_nyc_c3g${T}.jsonl --name diffusion_nyc_c3g${T} --input $S1
stage rule_gen $P -m common.rule_split --subset test1000 --input $S1 --out $O/rule/test1000_nyc_c3g${T}.jsonl
stage rule_eval $P -m common.evaluate --pred $O/rule/test1000_nyc_c3g${T}.jsonl --name rule_nyc_c3g${T} --input $S1
say C3G_ALL_DONE
[ "${NOSHUT:-0}" = 1 ] || { sleep 1200; say "shutting down"; sudo shutdown -h now; }
