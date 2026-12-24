#!/bin/bash
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
cd ~/cs308/code/gaussian-grouping
python - <<PYEOF
import torch, torchvision, cv2
from groundingdino import _C
from scene import Scene
from ext.grounded_sam import grouned_sam_output
import supervision
print("FULL_IMPORTS_OK cv2=" + cv2.__version__ + " sv=" + supervision.__version__)
PYEOF
