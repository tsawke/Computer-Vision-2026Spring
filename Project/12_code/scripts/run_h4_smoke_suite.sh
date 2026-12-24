#!/bin/bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: run_h4_smoke_suite.sh [--keep-temp]

Runs the tracked H4 smoke/regression checks from a clean tracked HEAD:
1. local custom-capture readiness preflight
2. COLMAP registration gate
3. server-access probe helper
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

echo "== Custom-Capture Readiness Smoke Test =="
bash "$ROOT_DIR/scripts/smoke_test_custom_capture_readiness.sh" "${KEEP_TEMP_ARGS[@]}"
echo

echo "== COLMAP Registration Smoke Test =="
bash "$ROOT_DIR/scripts/smoke_test_colmap_registration.sh" "${KEEP_TEMP_ARGS[@]}"
echo

echo "== Server-Access Probe Smoke Test =="
bash "$ROOT_DIR/scripts/smoke_test_probe_server_access.sh" "${KEEP_TEMP_ARGS[@]}"
echo

echo "H4 smoke suite passed."
