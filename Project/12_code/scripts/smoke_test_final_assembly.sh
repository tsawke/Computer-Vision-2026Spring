#!/bin/bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: smoke_test_final_assembly.sh [--keep-temp]

Creates an isolated git worktree from HEAD, applies sample final metadata, commits the
tracked finalization edits on a temp branch, reruns metadata application so the staged
supplementary README commit matches the temp HEAD, then runs strict final assembly and
validation for sample group id `group42`.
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

TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/cs308_smoke_final.XXXXXX")
BRANCH="smoke-final-$(date +%s)"
WORKTREE="$TMPDIR/repo"
FINAL_OUT="$WORKTREE/submission/final_sample"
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

python3 "$WORKTREE/scripts/apply_final_metadata.py" \
  "$WORKTREE/submission/final_metadata.example.json" \
  --workspace-root "$WORKTREE" \
  --rebuild-report-pdf \
  --rebuild-deck

git -C "$WORKTREE" -c user.name='Codex Smoke Test' -c user.email='codex-smoke@example.invalid' add \
  README.md \
  submission/report_draft.md \
  submission/slides_draft.md \
  contribution_log.md

git -C "$WORKTREE" -c user.name='Codex Smoke Test' -c user.email='codex-smoke@example.invalid' commit \
  -m 'test: sample metadata finalize smoke' >/dev/null

python3 "$WORKTREE/scripts/apply_final_metadata.py" \
  "$WORKTREE/submission/final_metadata.example.json" \
  --workspace-root "$WORKTREE" \
  --rebuild-report-pdf \
  --rebuild-deck

python3 "$WORKTREE/scripts/verify_applied_metadata.py" \
  "$WORKTREE/submission/final_metadata.example.json" \
  --workspace-root "$WORKTREE"

bash "$WORKTREE/scripts/assemble_blackboard_deliverables.sh" \
  --metadata-json "$WORKTREE/submission/final_metadata.example.json" \
  group42 \
  "$WORKTREE/submission/dist/draftgroup_final.pdf" \
  "$WORKTREE/outputs/manual-20260614-h5deck/sup_src" \
  "$FINAL_OUT"

python3 "$WORKTREE/scripts/validate_submission.py" "$FINAL_OUT" group42

echo "Smoke test passed."
echo "Temp root: $TMPDIR"
echo "Final sample artifacts: $FINAL_OUT"
