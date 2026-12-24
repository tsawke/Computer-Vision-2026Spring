#!/bin/bash
# Stage 3 part 2: text-mask render -> rsync -> official eval.
# Training (30k) + render.py already completed on L40; render_lerf_mask.py died there
# on nvrtc sm_89 JIT -> rerun ONLY the remaining steps on 2080Ti (sm_75, smoke-proven).
# Usage: stage3_part2.sh <scene>
set -uxo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
cd ~/cs308/code/gaussian-grouping
S=$1
echo "NODE: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"START_TEXTMASK %F %T"
python render_lerf_mask.py -m output/lerf_mask/$S --skip_train || exit 1
date +"END_TEXTMASK %F %T"
mkdir -p result/lerf_mask
rsync -a --delete output/lerf_mask/$S/test/ours_30000_text/test_mask/ result/lerf_mask/$S/ || exit 1
python script/eval_lerf_mask.py $S
date +"END_EVAL %F %T"
echo STAGE3P2_${S}_DONE
