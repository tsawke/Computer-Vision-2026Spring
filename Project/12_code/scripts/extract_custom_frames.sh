#!/bin/bash
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 <input_video> <output_dir> [fps]" >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is required but was not found in PATH." >&2
  exit 2
fi

INPUT_VIDEO=$1
OUTPUT_DIR=$2
FPS=${3:-2}

if [ ! -f "$INPUT_VIDEO" ]; then
  echo "Input video not found: $INPUT_VIDEO" >&2
  exit 3
fi

mkdir -p "$OUTPUT_DIR"
ffmpeg -hide_banner -loglevel error -i "$INPUT_VIDEO" -vf "fps=${FPS}" "$OUTPUT_DIR/%04d.jpg"

COUNT=$(find "$OUTPUT_DIR" -maxdepth 1 -type f -iname '*.jpg' | wc -l | tr -d ' ')
echo "Extracted $COUNT frames to $OUTPUT_DIR at ${FPS} fps."
