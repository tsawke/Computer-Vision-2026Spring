#!/bin/bash
set -x
mkdir -p ~/cs308/data/lerf_mask && cd ~/cs308/data/lerf_mask
curl -sL -o figurines.zip "https://hf-mirror.com/mqye/Gaussian-Grouping/resolve/main/data/lerf_mask/figurines.zip" || exit 1
unzip -q -o figurines.zip && echo "UNZIP_OK" && ls
cd ~/cs308/code/gaussian-grouping/Tracking-Anything-with-DEVA || exit 1
bash scripts/download_models.sh
ls -lh saves/ 2>/dev/null
echo S2DATA_DONE
