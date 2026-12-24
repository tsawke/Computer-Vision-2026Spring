#!/bin/bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: smoke_test_h5_draft_readiness.sh [--keep-temp]

Creates an isolated git worktree from HEAD, copies the ignored H5 deck/supplementary
workspace into it, rebuilds the current draft report/deck/code/supplementary artifacts,
then runs `scripts/check_h5_draft_readiness.py` to prove the checked-in current draft can
be regenerated cleanly from source.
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

TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/cs308_smoke_h5_draft.XXXXXX")
BRANCH="smoke-h5-draft-$(date +%s)"
WORKTREE="$TMPDIR/repo"
CREATED_WORKTREE=0

cleanup() {
  local status=$?
  if [ "$KEEP_TEMP" -eq 1 ]; then
    echo "Kept temp worktree: $WORKTREE"
    echo "Temp branch: $BRANCH"
    return "$status"
  fi

  if [ "$CREATED_WORKTREE" -eq 1 ] && [ -d "$WORKTREE/.git" -o -f "$WORKTREE/.git" ]; then
    git -C "$ROOT_DIR" worktree remove -f "$WORKTREE" >/dev/null 2>&1 || true
  fi
  git -C "$ROOT_DIR" branch -D "$BRANCH" >/dev/null 2>&1 || true
  rm -rf "$TMPDIR"
  return "$status"
}
trap cleanup EXIT

git -C "$ROOT_DIR" worktree add -b "$BRANCH" "$WORKTREE" HEAD >/dev/null
CREATED_WORKTREE=1

mkdir -p "$WORKTREE/outputs"
rsync -a "$ROOT_DIR/outputs/manual-20260614-h5deck/" "$WORKTREE/outputs/manual-20260614-h5deck/"

bash "$WORKTREE/scripts/export_report_pdf.sh" \
  "$WORKTREE/submission/report_draft.md" \
  "$WORKTREE/submission/dist/draftgroup_final.pdf"

bash "$WORKTREE/scripts/rebuild_draft_deck.sh"

bash "$WORKTREE/scripts/package_sup_zip.sh" \
  draftgroup \
  "$WORKTREE/outputs/manual-20260614-h5deck/sup_src" \
  "$WORKTREE/submission/dist"

bash "$WORKTREE/scripts/package_code_zip.sh" draftgroup "$WORKTREE/submission/dist"

python3 "$WORKTREE/scripts/check_h5_draft_readiness.py"

echo "H5 draft readiness smoke test passed."
echo "Temp root: $TMPDIR"
echo "Draft artifacts checked under: $WORKTREE/submission/dist"
