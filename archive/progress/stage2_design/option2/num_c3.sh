#!/bin/bash
# Raster + numbers (rd_num/best.pt) on the stage-1 (3) maps without guidance, test1000 x 4 samples. Shuts down 20 min after.
L=$HOME/stage2_test/logs_numc3; mkdir -p $L
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $L/queue.txt; }
stage() { local n=$1; shift; say "START $n"; "$@" > $L/$n.log 2>&1; say "END $n exit $?"; }
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 NYC_DATA=$HOME/genai-final/data/city
export STAGE2_DATA=$HOME/stage2_test/stage2/data STAGE2_OUT=$HOME/stage2_test/out_rd
P=$HOME/stage2_test/venv/bin/python; O=$STAGE2_OUT; S1=$O/stage1/nyc_c3.pkl
cd $HOME/stage2_dev2/stage2
stage gen $P -m raster_diffusion.generate --ckpt $O/rd_num/best.pt --core 0.75 --input $S1 --out $O/rd_num/test1000_nyc_c3.jsonl
stage eval $P -m common.evaluate --pred $O/rd_num/test1000_nyc_c3.jsonl --name diffusion_num_nyc_c3 --input $S1
say NUMC3_ALL_DONE
sleep 1200; say "shutting down"; sudo shutdown -h now
