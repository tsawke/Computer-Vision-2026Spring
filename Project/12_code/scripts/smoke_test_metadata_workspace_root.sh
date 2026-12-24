#!/bin/bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: smoke_test_metadata_workspace_root.sh [--keep-temp]

Creates an isolated copied workspace, changes only the copied sample metadata group id to
`relgroup99`, rebuilds the copied report PDF, then verifies that
`scripts/apply_final_metadata.py` and `scripts/verify_applied_metadata.py` both resolve
the relative metadata path against `--workspace-root` instead of the caller's shell cwd.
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

TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/cs308_smoke_meta_root.XXXXXX")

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

mkdir -p "$TMPDIR/submission" "$TMPDIR/outputs" "$TMPDIR/figures"
cp "$ROOT_DIR/README.md" "$TMPDIR/README.md"
cp "$ROOT_DIR/contribution_log.md" "$TMPDIR/contribution_log.md"
rsync -a "$ROOT_DIR/submission/" "$TMPDIR/submission/"
rsync -a "$ROOT_DIR/figures/" "$TMPDIR/figures/"
rsync -a "$ROOT_DIR/outputs/manual-20260614-h5deck/" "$TMPDIR/outputs/manual-20260614-h5deck/"

python3 - "$TMPDIR/submission/final_metadata.example.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text())
payload["group_id"] = "relgroup99"
path.write_text(json.dumps(payload, indent=2) + "\n")
PY

python3 "$ROOT_DIR/scripts/apply_final_metadata.py" \
  submission/final_metadata.example.json \
  --workspace-root "$TMPDIR" \
  --rebuild-report-pdf

VERIFY_OUTPUT=$(python3 "$ROOT_DIR/scripts/verify_applied_metadata.py" \
  submission/final_metadata.example.json \
  --workspace-root "$TMPDIR")

grep -q "Group ID: relgroup99" "$TMPDIR/outputs/manual-20260614-h5deck/sup_src/README.txt"

echo "$VERIFY_OUTPUT"
echo "Workspace-root metadata smoke test passed."
echo "Temp workspace: $TMPDIR"
