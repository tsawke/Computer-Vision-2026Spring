#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: bash scripts/export_report_pdf.sh <input_md> <output_pdf>" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_MD="$1"
OUTPUT_PDF="$2"

input_abs() {
  local path="$1"
  local dir
  dir="$(cd "$(dirname "$path")" && pwd)"
  printf '%s/%s\n' "$dir" "$(basename "$path")"
}

output_abs() {
  local path="$1"
  local dir
  mkdir -p "$(dirname "$path")"
  dir="$(cd "$(dirname "$path")" && pwd)"
  printf '%s/%s\n' "$dir" "$(basename "$path")"
}

INPUT_ABS="$(input_abs "$INPUT_MD")"
OUTPUT_ABS="$(output_abs "$OUTPUT_PDF")"
INPUT_DIR="$(dirname "$INPUT_ABS")"
CSS_PATH="$ROOT_DIR/submission/report_style.css"
TMP_HTML="$(mktemp "$INPUT_DIR/report-build.XXXXXX.html")"

cleanup() {
  rm -f "$TMP_HTML"
}

trap cleanup EXIT
mkdir -p "$(dirname "$OUTPUT_ABS")"

(
  cd "$INPUT_DIR"
  pandoc "$(basename "$INPUT_ABS")" \
    --from=gfm \
    --to=html5 \
    --standalone \
    --embed-resources \
    --css "$CSS_PATH" \
    --metadata pagetitle="CS308 Gaussian Grouping Final Report" \
    -o "$TMP_HTML"
)

if command -v weasyprint >/dev/null 2>&1; then
  weasyprint --stylesheet "$CSS_PATH" "$TMP_HTML" "$OUTPUT_ABS"
else
  CHROME_BIN="${CHROME_BIN:-}"
  if [ -z "$CHROME_BIN" ]; then
    for candidate in \
      "/c/Program Files/Google/Chrome/Application/chrome.exe" \
      "/c/Program Files (x86)/Google/Chrome/Application/chrome.exe" \
      "/c/Program Files/Microsoft/Edge/Application/msedge.exe" \
      "/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe" \
      "google-chrome" \
      "chromium" \
      "chromium-browser"; do
      if command -v "$candidate" >/dev/null 2>&1 || [ -x "$candidate" ]; then
        CHROME_BIN="$candidate"
        break
      fi
    done
  fi
  if [ -z "$CHROME_BIN" ]; then
    echo "Neither weasyprint nor a Chrome/Edge executable was found for PDF export." >&2
    exit 2
  fi
  CHROME_OUTPUT="$OUTPUT_ABS"
  CHROME_INPUT_URL="file:///$TMP_HTML"
  if command -v cygpath >/dev/null 2>&1; then
    CHROME_OUTPUT="$(cygpath -m "$OUTPUT_ABS")"
    CHROME_INPUT_URL="file:///$(cygpath -m "$TMP_HTML")"
  fi
  "$CHROME_BIN" \
    --headless=new \
    --disable-gpu \
    --no-pdf-header-footer \
    --print-to-pdf="$CHROME_OUTPUT" \
    "$CHROME_INPUT_URL"
fi
echo "Wrote $OUTPUT_ABS"
