#!/bin/bash
# Queued after c3g_test.sh: raster diffusion + option 2 (six block numbers), fine-tuned from rd_full/best.pt.
# Code from ~/stage2_dev (the run copy ~/stage2_test/stage2 is untouched); data and outputs as before.
# If the best val200 score beats rd_full (0.153) by at least 0.002, test1000 is generated and scored on the real map
# and on the stage-1 (3) + guidance maps. Then shuts down 20 min after the end.
L=$HOME/stage2_test/logs_num; mkdir -p $L
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $L/queue.txt; }
stage() { local n=$1; shift; say "START $n"; "$@" > $L/$n.log 2>&1; say "END $n exit $?"; }
say "waiting for C3G_ALL_DONE"
until grep -q "C3G_ALL_DONE" $HOME/genai-final/logs_c3g/queue.txt 2>/dev/null; do sleep 60; done
tmux kill-session -t c3g 2>/dev/null                       # it only sleeps before its shutdown now
sudo shutdown -c 2>/dev/null
say "c3g done, starting"
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
export NYC_DATA=$HOME/genai-final/data/city STAGE2_DATA=$HOME/stage2_test/stage2/data STAGE2_OUT=$HOME/stage2_test/out_rd
P=$HOME/stage2_test/venv/bin/python; O=$STAGE2_OUT
cd $HOME/stage2_dev/stage2
stage train $P -m raster_diffusion.train --name rd_num --subset train \
  --set numbers=true init=$O/rd_full/best.pt lr=0.0001 patience=8 max_steps=60000 max_hours=6.0 workers=3
BEST=$($P -c "import pandas as p; print(p.read_csv('$O/rd_num/val.csv')['score'].min())")
say "best val200 score $BEST (rd_full 0.153)"
if $P -c "import sys; sys.exit(0 if $BEST <= 0.151 else 1)"; then
  stage gen_oracle $P -m raster_diffusion.generate --ckpt $O/rd_num/best.pt --core 0.75 --out $O/rd_num/test1000_oracle.jsonl
  stage eval_oracle $P -m common.evaluate --pred $O/rd_num/test1000_oracle.jsonl --name diffusion_num_oracle
  S1=$O/stage1/nyc_c3g3p0.pkl
  stage gen_c3g $P -m raster_diffusion.generate --ckpt $O/rd_num/best.pt --core 0.75 --input $S1 --out $O/rd_num/test1000_nyc_c3g3p0.jsonl
  stage eval_c3g $P -m common.evaluate --pred $O/rd_num/test1000_nyc_c3g3p0.jsonl --name diffusion_num_nyc_c3g3p0 --input $S1
else
  say "no val improvement: test skipped"
fi
say RD_NUM_ALL_DONE
sleep 1200; say "shutting down"; sudo shutdown -h now
