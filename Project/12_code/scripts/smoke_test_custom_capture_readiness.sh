#!/bin/bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: smoke_test_custom_capture_readiness.sh [--keep-temp]

Creates a small synthetic filtered-frame directory plus matching custom_capture_report.json
and verifies that check_custom_capture_readiness.py accepts it when the thresholds are
configured for the synthetic sample.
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

TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/cs308_smoke_custom_capture.XXXXXX")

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

FRAMES_DIR="$TMPDIR/frames_sharp"
REPORT_JSON="$TMPDIR/custom_capture_report.json"
mkdir -p "$FRAMES_DIR"

python3 - "$FRAMES_DIR" "$REPORT_JSON" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

frames_dir = Path(sys.argv[1])
report_json = Path(sys.argv[2])

kept = []
for idx, level in enumerate((100, 103, 106, 109), start=1):
    array = np.full((32, 32, 3), level, dtype=np.uint8)
    name = f"{idx:04d}.png"
    Image.fromarray(array).save(frames_dir / name)
    kept.append({"file": name, "laplacian_variance": 120.0 + idx, "kept": True})

payload = {
    "input_dir": str(frames_dir.parent / "frames"),
    "output_dir": str(frames_dir),
    "threshold": 80.0,
    "total_frames": 4,
    "kept_frames": 4,
    "rejected_frames": 0,
    "min_score": 121.0,
    "median_score": 122.5,
    "mean_score": 122.5,
    "max_score": 124.0,
    "kept": kept,
    "rejected": [],
}
report_json.write_text(json.dumps(payload, indent=2) + "\n")
PY

OUTPUT=$(python3 "$ROOT_DIR/scripts/check_custom_capture_readiness.py" \
  "$FRAMES_DIR" \
  --report-json "$REPORT_JSON" \
  --min-frames 4 \
  --exposure-jump-threshold 5)

python3 - "$OUTPUT" <<'PY'
import json
import sys

payload = json.loads(sys.argv[1])
if not payload["ready_for_server_upload"]:
    raise SystemExit("expected synthetic custom-capture sample to pass readiness checks")
if payload["metrics"]["image_count"] != 4:
    raise SystemExit(f"expected 4 images, got {payload['metrics']['image_count']}")
if payload["metrics"]["adjacent_brightness_jump_max"] > 5:
    raise SystemExit("synthetic sample exceeded brightness-jump threshold unexpectedly")
PY

echo "$OUTPUT"
echo "Custom-capture readiness smoke test passed."
echo "Temp workspace: $TMPDIR"
