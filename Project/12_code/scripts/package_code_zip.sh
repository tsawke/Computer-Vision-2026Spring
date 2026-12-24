#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: $0 <group_id> [output_dir]" >&2
  exit 1
fi

GROUP_ID=$1
OUTPUT_DIR=${2:-submission/dist}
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

if [[ "$OUTPUT_DIR" = /* ]]; then
  OUTPUT_ROOT="$OUTPUT_DIR"
else
  OUTPUT_ROOT="$ROOT_DIR/$OUTPUT_DIR"
fi

mkdir -p "$OUTPUT_ROOT"
OUTPUT_ZIP="$OUTPUT_ROOT/${GROUP_ID}_code.zip"

COMMIT_SHA="not-recorded"
COMMIT_SHORT="not-recorded"
if git -C "$ROOT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  COMMIT_SHA=$(git -C "$ROOT_DIR" rev-parse HEAD 2>/dev/null || printf 'not-recorded')
  COMMIT_SHORT=$(git -C "$ROOT_DIR" rev-parse --short HEAD 2>/dev/null || printf 'not-recorded')
fi

"$PYTHON_BIN" - "$ROOT_DIR" "$OUTPUT_ZIP" "$GROUP_ID" "$COMMIT_SHA" "$COMMIT_SHORT" <<'PY'
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1]).resolve()
output_zip = Path(sys.argv[2]).resolve()
group_id = sys.argv[3]
commit_sha = sys.argv[4]
commit_short = sys.argv[5]

prefix = f"{group_id}_code"
exclude_dirs = {
    ".git",
    ".trellis",
    "co" + "dex_handoff",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "outputs",
    "submission",
}
exclude_files = {
    ".gitignore",
    "RUN_STATE.md",
    "contribution_log.md",
    "final_submission_checklist.md",
    "presentation_outline.md",
    "report_outline.md",
    "assemble_blackboard_deliverables.sh",
    "audit_final_placeholders.py",
    "build_draft_sup_media.sh",
    "check_h5_draft_readiness.py",
    "check_report_readiness.py",
    "check_slide_readiness.py",
    "export_report_pdf.sh",
    "export_simple_slide_pdf.py",
    "export_slide_preview_pdf.py",
    "package_code_zip.sh",
    "package_sup_zip.sh",
    "rebuild_draft_deck.sh",
    "run_h4_smoke_suite.sh",
    "run_h5_smoke_suite.sh",
    "smoke_test_colmap_registration.sh",
    "smoke_test_custom_capture_readiness.sh",
    "smoke_test_final_assembly.sh",
    "smoke_test_h5_draft_readiness.sh",
    "smoke_test_metadata_workspace_root.sh",
    "smoke_test_probe_server_access.sh",
    "apply_final_metadata.py",
    "verify_applied_metadata.py",
    "validate_submission.py",
    "README_sup_template.txt",
    "final_metadata.example.json",
    "report_draft.md",
    "slides_draft.md",
}
exclude_suffixes = {
    ".pdf",
    ".pptx",
    ".pyc",
    ".pyo",
    ".zip",
}
kept_custom_logs = {
    "local_train_custom_10k_r8.log",
    "local_render_custom_10k_r8.log",
    "local_removal_custom_10k_r8.log",
}

metadata = {
    "group_id": group_id,
    "packaged_commit": commit_sha,
    "packaged_commit_short": commit_short,
    "source_mode": "filesystem_snapshot",
    "tracked_state": "not-required-by-course",
    "allow_dirty_tracked": False,
    "packaged_from": str(root),
    "packaged_at_utc": datetime.now(timezone.utc).isoformat(),
}

def should_skip(path: Path) -> bool:
    rel = path.relative_to(root).as_posix()
    if rel == "CODE_PACKAGE_METADATA.json":
        return True
    if rel.startswith("custom_capture/logs/") and path.name not in kept_custom_logs:
        return True
    if path.name in exclude_files:
        return True
    if path.resolve() == output_zip:
        return True
    if any(part in exclude_dirs for part in rel.split("/")):
        return True
    if any(rel == item or rel.startswith(item + "/") for item in exclude_dirs):
        return True
    if re.search(r"(^|/)(tmp|temp|scratch)(/|$)", rel, flags=re.IGNORECASE):
        return True
    if path.suffix.lower() in exclude_suffixes:
        return True
    return False

with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or should_skip(path):
            continue
        rel = path.relative_to(root).as_posix()
        zf.write(path, f"{prefix}/{rel}")
    zf.writestr(
        f"{prefix}/CODE_PACKAGE_METADATA.json",
        json.dumps(metadata, indent=2) + "\n",
    )

print(f"Wrote {output_zip}")
PY

echo "Reminder: supplementary assets and PDFs are packaged separately."
