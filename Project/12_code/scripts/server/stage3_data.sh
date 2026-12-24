#!/bin/bash
set -uxo pipefail
cd ~/cs308/code/gaussian-grouping/data/lerf_mask
for s in ramen teatime; do
  curl -sL -o $s.zip "https://hf-mirror.com/mqye/Gaussian-Grouping/resolve/main/data/lerf_mask/$s.zip" || exit 1
  unzip -q -o $s.zip || exit 1
done
for s in ramen teatime; do
  echo "== $s =="
  ls $s | head -10
  echo "object_mask:"; ls $s/object_mask 2>/dev/null | head -3
  echo "test_mask:"; ls $s/test_mask 2>/dev/null | head -3
done
echo STAGE3_DATA_DONE
