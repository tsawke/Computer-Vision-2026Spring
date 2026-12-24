#!/bin/bash
set -uo pipefail
source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
set -x
conda create -n gaussian_grouping python=3.8 -y || exit 1
conda activate gaussian_grouping || exit 1
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch -y || exit 1
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple plyfile==0.8.1 tqdm scipy wandb opencv-python scikit-learn lpips || exit 1
conda install -c conda-forge cudatoolkit-dev=11.3 -y || exit 1
python -c "import torch; print(\"TORCH\", torch.__version__, torch.version.cuda, torch.backends.cudnn.version())" || exit 1
which nvcc && nvcc --version | tail -1
echo STAGE2_ENV_DONE
