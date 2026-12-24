#!/bin/bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: run_h5_smoke_suite.sh [--keep-temp]

Runs the tracked H5 smoke/regression checks from a clean tracked HEAD:
1. current-draft source-to-artifact rebuild + preflight
2. workspace-root metadata-path regression
3. strict sample-metadata final-assembly rehearsal
EOF
  exit 1
}

KEEP_TEMP_ARGS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --keep-temp)
      KEEP_TEMP_ARGS+=("$1")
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
  echo "Error: tracked files are dirty. Commit or stash tracked changes before running the smoke suite." >&2
  echo "$TRACKED_STATUS" >&2
  exit 2
fi

echo "== Current-Draft Readiness Smoke Test =="
bash "$ROOT_DIR/scripts/smoke_test_h5_draft_readiness.sh" "${KEEP_TEMP_ARGS[@]}"
echo

echo "== Workspace-Root Metadata Smoke Test =="
bash "$ROOT_DIR/scripts/smoke_test_metadata_workspace_root.sh" "${KEEP_TEMP_ARGS[@]}"
echo

echo "== Strict Final-Assembly Smoke Test =="
bash "$ROOT_DIR/scripts/smoke_test_final_assembly.sh" "${KEEP_TEMP_ARGS[@]}"
echo

echo "H5 smoke suite passed."
