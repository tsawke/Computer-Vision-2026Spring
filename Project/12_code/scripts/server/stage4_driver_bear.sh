#!/bin/bash
set -uxo pipefail
cd ~/cs308/code/gaussian-grouping/data
if [ ! -d bear ]; then
  curl -sSL -o bear.zip https://hf-mirror.com/mqye/Gaussian-Grouping/resolve/main/data/bear.zip || exit 1
  unzip -q bear.zip || exit 1; rm bear.zip
fi
echo "=== bear tree ==="; ls bear
srun -p a100 --qos=a100 --gres=gpu:1 --cpus-per-task=8 bash ~/cs308/code/stage4_train.sh bear 1 6012 || exit 1
srun -p rtx2080ti --qos=rtx2080ti -w gpu022 --gres=gpu:1 --cpus-per-task=8 bash ~/cs308/code/stage4_removal.sh output/bear config/object_removal/bear.json || exit 1
echo STAGE4_BEAR_DONE
