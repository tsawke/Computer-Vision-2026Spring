#!/bin/bash
# Stage 6 / H4: custom-scene conversion -> pseudo labels -> training.
set -euo pipefail

source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate gaussian_grouping
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export HF_ENDPOINT=https://hf-mirror.com
cd ~/cs308/code/gaussian-grouping

SCENE_NAME=${1:-custom_scene}
SCENE_DIR="data/${SCENE_NAME}"
INPUT_DIR="${SCENE_DIR}/input"
MIN_FRAMES=${MIN_FRAMES:-150}
RUN_PSEUDO_LABELS=${RUN_PSEUDO_LABELS:-1}
RUN_TRAIN=${RUN_TRAIN:-1}

if [ ! -d "$INPUT_DIR" ]; then
  echo "Missing input directory: $INPUT_DIR" >&2
  echo "Upload filtered frames first, e.g. rsync ... data/${SCENE_NAME}/input/" >&2
  exit 2
fi

FRAME_COUNT=$(find "$INPUT_DIR" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l | tr -d ' ')
echo "Custom-scene input directory: $INPUT_DIR"
echo "Detected $FRAME_COUNT frames (minimum required: $MIN_FRAMES)"

if [ "$FRAME_COUNT" -lt "$MIN_FRAMES" ]; then
  echo "Not enough frames for the declared H4 gate." >&2
  exit 3
fi

echo "START_STAGE6_CONVERT $(date '+%F %T')"
python convert.py -s "$SCENE_DIR"
echo "END_STAGE6_CONVERT $(date '+%F %T')"

echo "START_STAGE6_COLMAP_GATE $(date '+%F %T')"
python scripts/check_colmap_registration.py "$SCENE_DIR"
echo "END_STAGE6_COLMAP_GATE $(date '+%F %T')"

if [ "$RUN_PSEUDO_LABELS" != "1" ]; then
  echo "Skipping pseudo-label generation because RUN_PSEUDO_LABELS=$RUN_PSEUDO_LABELS"
  exit 0
fi

echo "START_STAGE6_PSEUDO $(date '+%F %T')"
bash script/prepare_pseudo_label.sh "$SCENE_NAME" 1
echo "END_STAGE6_PSEUDO $(date '+%F %T')"

if [ "$RUN_TRAIN" != "1" ]; then
  echo "Skipping training because RUN_TRAIN=$RUN_TRAIN"
  exit 0
fi

echo "START_STAGE6_TRAIN $(date '+%F %T')"
bash script/train.sh "$SCENE_NAME" 1
echo "END_STAGE6_TRAIN $(date '+%F %T')"

cat <<'EOF'
Custom-scene training finished.
Next manual step:
1. Inspect output/custom_scene/train/* for stable object IDs.
2. Copy a verified object-removal config, e.g. bear.json -> custom_scene.json.
3. Run the removal stage against output/custom_scene.
EOF
