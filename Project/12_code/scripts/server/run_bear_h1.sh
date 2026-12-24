#!/bin/bash
set -euxo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
cd ~/cs308/code/gaussian-grouping
echo "NODE: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"START_BEAR_H1 %F %T"
python edit_object_removal.py -m output/bear --config_file config/object_removal/bear.json --skip_train
date +"END_BEAR_H1 %F %T"
echo BEAR_H1_DONE
