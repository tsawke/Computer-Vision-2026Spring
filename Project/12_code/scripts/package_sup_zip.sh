#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 <group_id> [source_dir] [output_dir]" >&2
  exit 1
fi

GROUP_ID=$1
SOURCE_DIR=${2:-submission/sup_src}
OUTPUT_DIR=${3:-submission/dist}
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON:-}
if [ -z "$PYTHON_BIN" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=python3
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
  else
    echo "Python was not found. Set PYTHON=/path/to/python and rerun." >&2
    exit 127
  fi
fi
COMMIT_SHA="filesystem-snapshot"
if git -C "$ROOT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  COMMIT_SHA=$(git -C "$ROOT_DIR" rev-parse --short HEAD 2>/dev/null || printf 'filesystem-snapshot')
fi

if [[ "$SOURCE_DIR" = /* ]]; then
  SOURCE_ROOT="$SOURCE_DIR"
else
  SOURCE_ROOT="$ROOT_DIR/$SOURCE_DIR"
fi

if [[ "$OUTPUT_DIR" = /* ]]; then
  OUTPUT_ROOT="$OUTPUT_DIR"
else
  OUTPUT_ROOT="$ROOT_DIR/$OUTPUT_DIR"
fi

if [ ! -d "$SOURCE_ROOT" ]; then
  echo "Supplementary source directory not found: $SOURCE_ROOT" >&2
  exit 2
fi

if [ ! -f "$SOURCE_ROOT/README.txt" ]; then
  echo "Supplementary package must include README.txt in $SOURCE_ROOT" >&2
  exit 3
fi

mkdir -p "$OUTPUT_ROOT"
OUTPUT_ZIP="$OUTPUT_ROOT/${GROUP_ID}_sup.zip"
STAGE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/cs308_sup_stage.XXXXXX")
trap 'rm -rf "$STAGE_DIR"' EXIT

FILE_COUNT=$(find "$SOURCE_ROOT" -type f | wc -l | tr -d ' ')
echo "Packaging supplementary files from $SOURCE_ROOT ($FILE_COUNT files)"

cp -R "$SOURCE_ROOT"/. "$STAGE_DIR"/

"$PYTHON_BIN" - "$STAGE_DIR/README.txt" "$GROUP_ID" "$COMMIT_SHA" <<'PY'
from pathlib import Path
import sys

readme_path = Path(sys.argv[1])
group_id = sys.argv[2]
commit_sha = sys.argv[3]

text = readme_path.read_text(encoding="utf-8")
lines = text.splitlines()
patched = []
for line in lines:
    stripped = line.strip()
    if stripped.startswith("- Group ID:"):
        patched.append(f"   - Group ID: {group_id}")
    elif stripped.startswith("- Commit used for code package:"):
        patched.append(f"   - Commit used for code package: {commit_sha}")
    else:
        patched.append(line)

readme_path.write_text("\n".join(patched) + "\n", encoding="utf-8")
PY

(
  cd "$STAGE_DIR"
  zip -qr "$OUTPUT_ZIP" .
)

echo "Wrote $OUTPUT_ZIP"
