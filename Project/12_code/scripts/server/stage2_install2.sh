#!/bin/bash
set -uo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping || exit 1
export TORCH_CUDA_ARCH_LIST="7.5"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
set -x
cd ~/cs308/code/gaussian-grouping
pip install submodules/diff-gaussian-rasterization || exit 1
pip install submodules/simple-knn || exit 1
cd Tracking-Anything-with-DEVA
pip install -e . || exit 1
[ -d Grounded-Segment-Anything ] || git clone https://github.com/hkchengrex/Grounded-Segment-Anything.git || exit 1
cd Grounded-Segment-Anything
export AM_I_DOCKER=False
export BUILD_WITH_CUDA=True
python -m pip install -e segment_anything || exit 1
python -m pip install -e GroundingDINO || exit 1
cd ~/cs308/code/gaussian-grouping
python -c "from diff_gaussian_rasterization import GaussianRasterizer; import simple_knn; import groundingdino; import segment_anything; print(\"IMPORTS_OK\")" || exit 1
echo STAGE2_INSTALL2_DONE
