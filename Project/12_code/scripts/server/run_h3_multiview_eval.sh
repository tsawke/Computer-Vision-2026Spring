#!/bin/bash
# Stage 5 / H3: evaluate multi-view object-ID aggregation on the declared failure subset.
set -euxo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
cd ~/cs308/code/gaussian-grouping
OUT_ROOT=output/h3_multiview_selection_eval
OUT_JSON=~/cs308/tmp/h3_multiview_selection_eval.json
echo "NODE: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"START_H3_MULTIVIEW %F %T"
PYTHONPATH=$PWD python ~/cs308/code/h3_multiview_selection_eval.py \
  --output-root "$OUT_ROOT" \
  --output-json "$OUT_JSON"
date +"END_H3_MULTIVIEW %F %T"
echo H3_MULTIVIEW_DONE
