#!/bin/bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: smoke_test_colmap_registration.sh [--keep-temp]

Creates a synthetic custom-scene layout with ten input images plus a matching COLMAP
images.txt file and verifies that check_colmap_registration.py accepts it.
EOF
  exit 1
}

KEEP_TEMP=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --keep-temp)
      KEEP_TEMP=1
      shift
      ;;
    *)
      usage
      ;;
  esac
done

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TRACKED_STATUS=$(git -C "$ROOT_DIR" status --short --untracked-files=no)
if [ -n "$TRACKED_STATUS" ]; then
  echo "Error: tracked files are dirty. Commit or stash tracked changes before running the smoke test." >&2
  echo "$TRACKED_STATUS" >&2
  exit 2
fi

TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/cs308_smoke_colmap.XXXXXX")

cleanup() {
  local status=$?
  if [ "$KEEP_TEMP" -eq 1 ]; then
    echo "Kept temp workspace: $TMPDIR"
    return "$status"
  fi
  rm -rf "$TMPDIR"
  return "$status"
}
trap cleanup EXIT

SCENE_DIR="$TMPDIR/custom_scene"
INPUT_DIR="$SCENE_DIR/input"
SPARSE_DIR="$SCENE_DIR/sparse/0"
mkdir -p "$INPUT_DIR" "$SPARSE_DIR"

python3 - "$INPUT_DIR" "$SPARSE_DIR/images.txt" <<'PY'
from pathlib import Path
import sys

import numpy as np
from PIL import Image

input_dir = Path(sys.argv[1])
images_txt = Path(sys.argv[2])

lines = [
    "# Image list with two lines of data per image:",
    "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, IMAGE_NAME",
    "# POINTS2D[] as (X, Y, POINT3D_ID)",
]
for idx in range(10):
    name = f"{idx + 1:04d}.png"
    Image.fromarray(np.full((16, 16, 3), 120 + idx, dtype=np.uint8)).save(input_dir / name)
    lines.append(f"{idx + 1} 1 0 0 0 0 0 0 1 {name}")
    lines.append("")

images_txt.write_text("\n".join(lines) + "\n")
PY

OUTPUT=$(python3 "$ROOT_DIR/scripts/check_colmap_registration.py" "$SCENE_DIR")

python3 - "$OUTPUT" <<'PY'
import json
import sys

payload = json.loads(sys.argv[1])
if not payload["ready_for_pseudo_labels"]:
    raise SystemExit("expected synthetic COLMAP sample to pass registration gate")
if payload["metrics"]["registered_input_images"] != payload["metrics"]["input_image_count"]:
    raise SystemExit("expected all synthetic input images to be registered")
if payload["metrics"]["registration_ratio"] < 0.95:
    raise SystemExit("synthetic sample fell below registration threshold unexpectedly")
PY

echo "$OUTPUT"
echo "COLMAP registration smoke test passed."
echo "Temp workspace: $TMPDIR"
