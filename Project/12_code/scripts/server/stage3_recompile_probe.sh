#!/bin/bash
# Rebuild CUDA extensions with multi-arch (covers 2080Ti sm_75, V100 7.0, A100 8.0,
# L40 sm_89 via 8.6+PTX JIT), then 1k-iter probe train on the allocated GPU.
set -uxo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6+PTX"
cd ~/cs308/code/gaussian-grouping
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install --no-cache-dir -v --force-reinstall --no-deps submodules/diff-gaussian-rasterization || exit 1
pip install --no-cache-dir -v --force-reinstall --no-deps submodules/simple-knn || exit 1
echo RECOMPILE_DONE
python train.py -s data/lerf_mask/figurines -r 1 -m output/lerf_mask/figurines_l40probe --config_file config/gaussian_dataset/train.json --train_split --iterations 1000 --port 6020 || exit 1
echo L40_PROBE_OK
