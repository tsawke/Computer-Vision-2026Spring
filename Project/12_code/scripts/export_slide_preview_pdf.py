#!/usr/bin/env python3
"""Assemble rendered slide preview PNGs into a single PDF companion."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def natural_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    number = int(match.group(1)) if match else 10**9
    return number, path.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine slide preview PNGs into a page-per-slide PDF."
    )
    parser.add_argument("input_dir", help="Directory containing slide-XX.png images")
    parser.add_argument("output_pdf", help="Output PDF path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_pdf = Path(args.output_pdf).expanduser().resolve()

    if not input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {input_dir}")

    images = sorted(input_dir.glob("slide-*.png"), key=natural_key)
    if not images:
        raise SystemExit(f"No slide PNGs found in {input_dir}")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf = None
    page_count = 0
    for image_path in images:
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            width, height = rgb.size
            if pdf is None:
                pdf = canvas.Canvas(str(output_pdf), pagesize=(width, height))
            else:
                pdf.setPageSize((width, height))
            pdf.drawImage(ImageReader(rgb), 0, 0, width=width, height=height)
            pdf.showPage()
            page_count += 1

    assert pdf is not None
    pdf.save()
    print(f"Wrote {output_pdf} from {page_count} slide preview(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
