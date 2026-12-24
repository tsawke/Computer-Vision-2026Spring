#!/bin/bash
# Stage 4 removal: official script/edit_object_removal.sh
# Usage: stage4_removal.sh <output_subpath> <config_subpath>
set -uxo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
cd ~/cs308/code/gaussian-grouping
echo "NODE: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"START_REMOVAL %F %T"
bash script/edit_object_removal.sh $1 $2 || exit 1
date +"END_REMOVAL %F %T"
echo STAGE4REMOVAL_DONE
