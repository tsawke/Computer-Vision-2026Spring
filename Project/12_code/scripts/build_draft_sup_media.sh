#!/bin/bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT_DIR=${1:-"$ROOT_DIR/outputs/manual-20260614-h5deck/sup_src"}

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is required but was not found in PATH." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

make_clip() {
  local input_path=$1
  local output_path=$2
  local duration=${3:-5}

  if [ ! -f "$input_path" ]; then
    echo "Missing input image: $input_path" >&2
    exit 1
  fi

  ffmpeg -y -hide_banner -loglevel error \
    -loop 1 -framerate 30 -t "$duration" -i "$input_path" \
    -vf "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=white,format=yuv420p" \
    -c:v libx264 -profile:v high -pix_fmt yuv420p -movflags +faststart \
    "$output_path"
}

make_clip "$ROOT_DIR/figures/stage4/bear/bear_before_after_grid.png" \
  "$OUT_DIR/removal_before_after_bear.mp4"
make_clip "$ROOT_DIR/figures/stage4/bear_inpaint/bear_inpaint_before_after_grid.png" \
  "$OUT_DIR/inpaint_before_after_bear.mp4"
make_clip "$ROOT_DIR/figures/stage4/kitchen/kitchen_before_after_grid.png" \
  "$OUT_DIR/removal_before_after_kitchen.mp4"
make_clip "$ROOT_DIR/figures/stage5/h3_multiview/figurines_red_apple_union_all_views_grid.png" \
  "$OUT_DIR/segmentation_stage5_red_apple.mp4"
make_clip "$ROOT_DIR/figures/stage5/h3_multiview/teatime_cookies_union_all_views_grid.png" \
  "$OUT_DIR/segmentation_stage5_cookies.mp4"
make_clip "$ROOT_DIR/figures/stage5/h3_multiview/teatime_spoon_union_all_views_grid.png" \
  "$OUT_DIR/segmentation_stage5_spoon.mp4"
make_clip "$ROOT_DIR/figures/stage6/custom_scene_pipeline_trimmed.png" \
  "$OUT_DIR/custom_scene_status_workflow.mp4"

echo "Wrote draft supplementary media to $OUT_DIR"
