#!/bin/bash
set -uxo pipefail
cd ~/cs308/code/gaussian-grouping/data
mkdir -p mipnerf360 && cd mipnerf360
if [ ! -d kitchen ]; then
  curl -sSL -o kitchen.zip https://hf-mirror.com/mqye/Gaussian-Grouping/resolve/main/data/mipnerf360/kitchen.zip || exit 1
  unzip -q kitchen.zip || exit 1; rm kitchen.zip
fi
echo "=== kitchen tree ==="; ls kitchen
srun -p a100 --qos=a100 --gres=gpu:1 --cpus-per-task=8 bash ~/cs308/code/stage4_train.sh mipnerf360/kitchen 2 6013 || exit 1
# H1 audit: 11GB gpu022 OOMs at torch.softmax(logits3d, dim=0) during kitchen removal.
# Keep removal on a larger-memory node while reusing the existing checkpoint.
srun -p a100 --qos=a100 -w l40gpu001 --gres=gpu:1 --cpus-per-task=8 bash ~/cs308/code/stage4_removal.sh output/mipnerf360/kitchen config/object_removal/mipnerf360/kitchen.json || exit 1
echo STAGE4_KITCHEN_DONE
