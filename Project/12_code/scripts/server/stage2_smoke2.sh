#!/bin/bash
set -uo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping || exit 1
export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
export HF_ENDPOINT=https://hf-mirror.com
cd ~/cs308/code/gaussian-grouping || exit 1
echo "NODE: $(hostname)"
set -x
python render.py -m output/lerf_mask/figurines_smoke --num_classes 256 --images images || exit 1
python render_lerf_mask.py -m output/lerf_mask/figurines_smoke --skip_train || exit 1
mkdir -p result/lerf_mask
rsync -a --delete output/lerf_mask/figurines_smoke/test/ours_1000_text/test_mask/ result/lerf_mask/figurines/ || exit 1
python script/eval_lerf_mask.py figurines || exit 1
echo SMOKE_DONE
