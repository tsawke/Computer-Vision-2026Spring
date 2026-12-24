#!/bin/bash
# Stage 4 train: adapted script/train.sh (train.py line verbatim + --port to avoid 6009 clash)
# Usage: stage4_train.sh <dataset_name> <scale> <port>
set -uxo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
cd ~/cs308/code/gaussian-grouping
S=$1; SCALE=$2; PORT=$3
echo "NODE: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"START_TRAIN %F %T"
python train.py -s data/$S -r $SCALE -m output/$S --config_file config/gaussian_dataset/train.json --port $PORT || exit 1
date +"END_TRAIN %F %T"
python render.py -m output/$S --num_classes 256 || exit 1
date +"END_RENDER %F %T"
echo STAGE4TRAIN_DONE
