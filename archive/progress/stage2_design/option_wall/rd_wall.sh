#!/bin/bash
# Option 1 (wall weight): raster + numbers fine-tuned from rd_num/best.pt with w_wall 4 -> ${WW:-1.0}
# (loss weight within 1.5 m of a wall 5x -> 2x). Checkpoints on val200 (real map), at most 4 h.
# Then test1000 on the real map and on stage-1 (3) + guidance maps. Code from ~/stage2_dev2. Shuts down 20 min after.
WW=${WW:-1.0}; NAME=rd_wall${WW/./p}
L=$HOME/stage2_test/logs_$NAME; mkdir -p $L
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $L/queue.txt; }
stage() { local n=$1; shift; say "START $n"; "$@" > $L/$n.log 2>&1; say "END $n exit $?"; }
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 NYC_DATA=$HOME/genai-final/data/city
export STAGE2_DATA=$HOME/stage2_test/stage2/data STAGE2_OUT=$HOME/stage2_test/out_rd
P=$HOME/stage2_test/venv/bin/python; O=$STAGE2_OUT; S1=$O/stage1/nyc_c3g3p0.pkl
cd $HOME/stage2_dev2/stage2
stage train $P -m raster_diffusion.train --name $NAME --subset train \
  --set numbers=true init=$O/rd_num/best.pt w_wall=$WW lr=0.0001 patience=8 max_steps=60000 max_hours=4.0 workers=3
stage gen_oracle $P -m raster_diffusion.generate --ckpt $O/$NAME/best.pt --core 0.75 --out $O/$NAME/test1000_oracle.jsonl
stage eval_oracle $P -m common.evaluate --pred $O/$NAME/test1000_oracle.jsonl --name diffusion_${NAME}_oracle
stage gen_c3g $P -m raster_diffusion.generate --ckpt $O/$NAME/best.pt --core 0.75 --input $S1 --out $O/$NAME/test1000_nyc_c3g3p0.jsonl
stage eval_c3g $P -m common.evaluate --pred $O/$NAME/test1000_nyc_c3g3p0.jsonl --name diffusion_${NAME}_nyc_c3g3p0 --input $S1
say WALL_ALL_DONE
sleep 1200; say "shutting down"; sudo shutdown -h now
