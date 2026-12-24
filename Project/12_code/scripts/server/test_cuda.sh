#!/bin/bash
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
python - <<PYEOF
import torch
print("avail:", torch.cuda.is_available())
x = torch.randn(2000, 2000).cuda()
print("TORCH_CUDA_OK", float((x @ x).sum()))
PYEOF
