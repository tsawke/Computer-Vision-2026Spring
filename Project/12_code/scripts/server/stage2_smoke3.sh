#!/bin/bash
set -uo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping || exit 1
export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
cd ~/cs308/code/gaussian-grouping || exit 1
set -x
python render_lerf_mask.py -m output/lerf_mask/figurines_smoke --skip_train || exit 1
mkdir -p result/lerf_mask
rsync -a --delete output/lerf_mask/figurines_smoke/test/ours_1000_text/test_mask/ result/lerf_mask/figurines/ || exit 1
python script/eval_lerf_mask.py figurines || exit 1
echo SMOKE_DONE
