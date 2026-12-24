#!/bin/bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: assemble_blackboard_deliverables.sh [--skip-audit] [--metadata-json path] <group_id> [report_pdf] [sup_source_dir] [output_dir]

Defaults:
  report_pdf     submission/dist/draftgroup_final.pdf
  sup_source_dir outputs/manual-20260614-h5deck/sup_src
  output_dir     submission/dist
EOF
  exit 1
}

SKIP_AUDIT=0
METADATA_JSON=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --skip-audit)
      SKIP_AUDIT=1
      shift
      ;;
    --metadata-json)
      if [ "$#" -lt 2 ]; then
        usage
      fi
      METADATA_JSON=$2
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -*)
      usage
      ;;
    *)
      break
      ;;
  esac
done

if [ "$#" -lt 1 ] || [ "$#" -gt 4 ]; then
  usage
fi

GROUP_ID=$1
REPORT_PDF=${2:-submission/dist/draftgroup_final.pdf}
SUP_SOURCE_DIR=${3:-outputs/manual-20260614-h5deck/sup_src}
OUTPUT_DIR=${4:-submission/dist}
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

resolve_path() {
  local value=$1
  if [[ "$value" = /* ]]; then
    printf '%s\n' "$value"
  else
    printf '%s/%s\n' "$ROOT_DIR" "$value"
  fi
}

REPORT_ROOT=$(resolve_path "$REPORT_PDF")
SUP_SOURCE_ROOT=$(resolve_path "$SUP_SOURCE_DIR")
OUTPUT_ROOT=$(resolve_path "$OUTPUT_DIR")
METADATA_ROOT=""
if [ -n "$METADATA_JSON" ]; then
  METADATA_ROOT=$(resolve_path "$METADATA_JSON")
fi
FINAL_REPORT="$OUTPUT_ROOT/${GROUP_ID}_final.pdf"
FINAL_SUP="$OUTPUT_ROOT/${GROUP_ID}_sup.zip"
FINAL_CODE="$OUTPUT_ROOT/${GROUP_ID}_code.zip"
MANIFEST_PATH="$OUTPUT_ROOT/${GROUP_ID}_deliverables_manifest.json"

if [ ! -f "$REPORT_ROOT" ]; then
  echo "Report PDF not found: $REPORT_ROOT" >&2
  exit 2
fi

if [ -n "$METADATA_ROOT" ] && [ ! -f "$METADATA_ROOT" ]; then
  echo "Metadata JSON not found: $METADATA_ROOT" >&2
  exit 2
fi

if [ -n "$METADATA_ROOT" ]; then
  "$PYTHON_BIN" "$ROOT_DIR/scripts/verify_applied_metadata.py" \
    "$METADATA_ROOT" \
    --workspace-root "$ROOT_DIR"
fi

"$PYTHON_BIN" "$ROOT_DIR/scripts/check_report_readiness.py" \
  "$ROOT_DIR/submission/report_draft.md"
"$PYTHON_BIN" "$ROOT_DIR/scripts/check_slide_readiness.py" \
  "$ROOT_DIR/submission/slides_draft.md" \
  --manifest-path "$ROOT_DIR/submission/dist/artifact-build-manifest.json" \
  --deck-pdf "$ROOT_DIR/submission/dist/cs308_gaussian_grouping_deck_draft.pdf"

mkdir -p "$OUTPUT_ROOT"
if [ "$REPORT_ROOT" != "$FINAL_REPORT" ]; then
  cp "$REPORT_ROOT" "$FINAL_REPORT"
fi

bash "$ROOT_DIR/scripts/package_sup_zip.sh" "$GROUP_ID" "$SUP_SOURCE_ROOT" "$OUTPUT_ROOT"
bash "$ROOT_DIR/scripts/package_code_zip.sh" "$GROUP_ID" "$OUTPUT_ROOT"

if [ "$SKIP_AUDIT" -eq 0 ]; then
  "$PYTHON_BIN" "$ROOT_DIR/scripts/audit_final_placeholders.py" \
    "$ROOT_DIR/README.md" \
    "$ROOT_DIR/submission/report_draft.md" \
    "$ROOT_DIR/submission/slides_draft.md" \
    "$FINAL_REPORT" \
    "$ROOT_DIR/submission/dist/cs308_gaussian_grouping_deck_draft.pdf" \
    "$FINAL_SUP"
fi

"$PYTHON_BIN" "$ROOT_DIR/scripts/validate_submission.py" "$OUTPUT_ROOT" "$GROUP_ID"

"$PYTHON_BIN" - "$MANIFEST_PATH" "$GROUP_ID" "$COMMIT_SHA" "$FINAL_REPORT" "$FINAL_SUP" "$FINAL_CODE" "$SKIP_AUDIT" <<'PY'
import json
import hashlib
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
group_id = sys.argv[2]
commit_sha = sys.argv[3]
report_path = Path(sys.argv[4])
sup_path = Path(sys.argv[5])
code_path = Path(sys.argv[6])
skip_audit = bool(int(sys.argv[7]))

def artifact(path: Path) -> dict:
    data = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }

payload = {
    "group_id": group_id,
    "commit": commit_sha,
    "skip_audit": skip_audit,
    "artifacts": {
        "report_pdf": artifact(report_path),
        "supplementary_zip": artifact(sup_path),
        "code_zip": artifact(code_path),
    },
}
manifest_path.write_text(json.dumps(payload, indent=2) + "\n")
print(f"Wrote {manifest_path}")
PY
