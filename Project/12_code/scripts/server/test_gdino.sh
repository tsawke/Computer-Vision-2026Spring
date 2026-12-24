#!/bin/bash
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
python - <<PYEOF
import torch
from groundingdino import _C
import cv2
print("GDINO_C_OK", cv2.__version__)
PYEOF
