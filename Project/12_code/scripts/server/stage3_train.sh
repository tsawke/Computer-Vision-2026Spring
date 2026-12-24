#!/bin/bash
# Stage 3 full baseline: train 30k -> render -> text-mask render -> official eval
# Usage: stage3_train.sh <scene> <port>
# [ADAPTED] train/render lines inlined verbatim from script/train_lerf.sh, plus
# --port <port> so parallel runs on one node cannot clash on the GUI socket (6009).
set -uxo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
cd ~/cs308/code/gaussian-grouping
S=$1; PORT=$2
echo "NODE: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"START_TRAIN %F %T"
python train.py -s data/lerf_mask/$S -r 1 -m output/lerf_mask/$S --config_file config/gaussian_dataset/train.json --train_split --port $PORT || exit 1
date +"END_TRAIN %F %T"
python render.py -m output/lerf_mask/$S --num_classes 256 --images images || exit 1
date +"END_RENDER %F %T"
python render_lerf_mask.py -m output/lerf_mask/$S --skip_train || exit 1
date +"END_TEXTMASK %F %T"
mkdir -p result/lerf_mask
rsync -a --delete output/lerf_mask/$S/test/ours_30000_text/test_mask/ result/lerf_mask/$S/ || exit 1
python script/eval_lerf_mask.py $S
date +"END_EVAL %F %T"
echo STAGE3_${S}_DONE
