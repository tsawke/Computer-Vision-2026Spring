#!/bin/bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_DIR=${1:-"$ROOT_DIR/outputs/manual-20260614-h5deck/presentations/h5-slides-draft"}
PPTX_OUT=${2:-"$ROOT_DIR/submission/dist/cs308_gaussian_grouping_deck_draft.pptx"}
PDF_OUT=${3:-"$ROOT_DIR/submission/dist/cs308_gaussian_grouping_deck_draft.pdf"}
DIST_MANIFEST_OUT=${4:-"$ROOT_DIR/submission/dist/artifact-build-manifest.json"}

if [ ! -d "$WORKSPACE_DIR" ]; then
  echo "Presentation workspace not found: $WORKSPACE_DIR" >&2
  exit 2
fi

if [ -n "${PRESENTATIONS_SKILL_DIR:-}" ]; then
  SKILL_DIR="$PRESENTATIONS_SKILL_DIR"
else
  SKILL_DIR=$(find "$HOME/.codex/plugins/cache/openai-primary-runtime/presentations" -type d -path "*/skills/presentations" 2>/dev/null | sort | tail -n 1)
fi

if [ -z "${SKILL_DIR:-}" ] || [ ! -d "$SKILL_DIR" ]; then
  echo "Could not locate the Presentations skill directory. Set PRESENTATIONS_SKILL_DIR to override." >&2
  exit 3
fi

SLIDES_DIR="$WORKSPACE_DIR/slides"
PREVIEW_DIR="$WORKSPACE_DIR/preview"
LAYOUT_DIR="$WORKSPACE_DIR/layout/final"
CONTACT_SHEET="$WORKSPACE_DIR/qa/contact-sheet.png"
MANIFEST_OUT="$WORKSPACE_DIR/qa/build-manifest.json"
SLIDE_COUNT=$(find "$SLIDES_DIR" -maxdepth 1 -name 'slide-*.mjs' | wc -l | tr -d ' ')

mkdir -p "$PREVIEW_DIR" "$LAYOUT_DIR" "$(dirname "$PPTX_OUT")" "$(dirname "$PDF_OUT")" "$(dirname "$MANIFEST_OUT")" "$(dirname "$DIST_MANIFEST_OUT")"

node "$SKILL_DIR/scripts/build_artifact_deck.mjs" \
  --workspace "$WORKSPACE_DIR" \
  --slides-dir "$SLIDES_DIR" \
  --out "$PPTX_OUT" \
  --preview-dir "$PREVIEW_DIR" \
  --layout-dir "$LAYOUT_DIR" \
  --contact-sheet "$CONTACT_SHEET" \
  --slide-count "$SLIDE_COUNT" | tee "$MANIFEST_OUT"

cp "$MANIFEST_OUT" "$DIST_MANIFEST_OUT"
python3 "$ROOT_DIR/scripts/export_slide_preview_pdf.py" "$PREVIEW_DIR" "$PDF_OUT"

echo "Rebuilt draft deck:"
echo "  PPTX: $PPTX_OUT"
echo "  PDF:  $PDF_OUT"
echo "  Manifest: $DIST_MANIFEST_OUT"
