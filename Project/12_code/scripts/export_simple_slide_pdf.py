import argparse
import json
import re
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SLIDE_SIZE = (1600, 900)
MARGIN_X = 92
MARGIN_Y = 70
LINE_SPACING = 12


def load_font(size: int, bold: bool = False):
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def parse_slides(text: str):
    matches = list(re.finditer(r"^## Slide\s+(\d+)\s*(.*)$", text, flags=re.MULTILINE))
    slides = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        raw_title = match.group(2).strip(" -\u2013\u2014")
        if "\u2014" in raw_title:
            raw_title = raw_title.split("\u2014", 1)[1].strip()
        slides.append(
            {
                "number": int(match.group(1)),
                "title": raw_title or f"Slide {match.group(1)}",
                "body": text[start:end].strip(),
            }
        )
    return slides


def clean_line(line: str):
    line = line.strip()
    if not line:
        return ""
    line = re.sub(r"`([^`]+)`", r"\1", line)
    line = line.replace("鈥?", "-").replace("鈫?", "->").replace("脳", "x")
    line = line.replace("\u2014", "-").replace("\u2013", "-")
    line = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
    return line


def body_lines(body: str):
    out = []
    for raw in body.splitlines():
        line = clean_line(raw)
        if not line:
            out.append("")
            continue
        if line.endswith(":") and not line.startswith("-"):
            out.append(line)
        elif line.startswith("-"):
            out.append("  " + line)
        else:
            out.append(line)
    return out


def draw_wrapped(draw, xy, text, font, fill, width_chars, max_y):
    x, y = xy
    if not text:
        return y + font.size // 2
    wrapped = textwrap.wrap(text, width=width_chars) or [text]
    for line in wrapped:
        if y > max_y:
            return y
        draw.text((x, y), line, font=font, fill=fill)
        y += font.size + LINE_SPACING
    return y


def render_slide(slide, output_path: Path):
    image = Image.new("RGB", SLIDE_SIZE, (248, 250, 252))
    draw = ImageDraw.Draw(image)
    title_font = load_font(52, bold=True)
    section_font = load_font(31, bold=True)
    body_font = load_font(28)
    small_font = load_font(20)

    accent = (196, 43, 35)
    dark = (24, 33, 45)
    muted = (74, 85, 104)

    draw.rectangle((0, 0, SLIDE_SIZE[0], 18), fill=accent)
    draw.text((MARGIN_X, MARGIN_Y), slide["title"], font=title_font, fill=dark)
    draw.text((SLIDE_SIZE[0] - 180, MARGIN_Y + 12), f"{slide['number']:02d}", font=small_font, fill=muted)

    y = MARGIN_Y + 95
    for line in body_lines(slide["body"]):
        if y > SLIDE_SIZE[1] - 85:
            draw.text((MARGIN_X, y), "...", font=body_font, fill=muted)
            break
        if line and not line.startswith("  -") and line.endswith(":"):
            y += 10
            y = draw_wrapped(draw, (MARGIN_X, y), line, section_font, accent, 58, SLIDE_SIZE[1] - 85)
        else:
            fill = dark if line.strip().startswith("-") or line.startswith("  -") else muted
            y = draw_wrapped(draw, (MARGIN_X, y), line, body_font, fill, 78, SLIDE_SIZE[1] - 85)

    draw.text(
        (MARGIN_X, SLIDE_SIZE[1] - 48),
        "CS308 Topic 5 Group 12 - Gaussian Grouping",
        font=small_font,
        fill=muted,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return image


def make_contact_sheet(preview_paths, output_path: Path):
    thumbs = []
    for path in preview_paths:
        image = Image.open(path).convert("RGB")
        image.thumbnail((320, 180), Image.Resampling.LANCZOS)
        thumbs.append(image.copy())
    cols = 2
    rows = (len(thumbs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * 340 + 20, rows * 210 + 20), "white")
    for idx, thumb in enumerate(thumbs):
        x = 20 + (idx % cols) * 340
        y = 20 + (idx // cols) * 210
        canvas.paste(thumb, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main():
    parser = argparse.ArgumentParser(description="Render slides_draft.md to a simple PDF/manifest backup.")
    parser.add_argument("slides_md", type=Path)
    parser.add_argument("--output-pdf", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, required=True)
    parser.add_argument("--layout-dir", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    args = parser.parse_args()

    text = args.slides_md.read_text(encoding="utf-8")
    slides = parse_slides(text)
    if len(slides) != 10:
        raise SystemExit(f"Expected 10 slides, found {len(slides)}")

    preview_paths = []
    layout_results = []
    pil_images = []
    for slide in slides:
        preview_path = args.preview_dir / f"slide-{slide['number']:02d}.png"
        layout_path = args.layout_dir / f"slide-{slide['number']:02d}.png"
        image = render_slide(slide, preview_path)
        layout_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(layout_path)
        preview_paths.append(str(preview_path))
        layout_results.append({"slide": slide["number"], "layoutPath": str(layout_path), "ok": True})
        pil_images.append(image)

    args.output_pdf.parent.mkdir(parents=True, exist_ok=True)
    first, rest = pil_images[0], pil_images[1:]
    first.save(args.output_pdf, save_all=True, append_images=rest, resolution=144.0)
    make_contact_sheet([Path(path) for path in preview_paths], args.contact_sheet)

    manifest = {
        "slideCount": len(slides),
        "previewPaths": preview_paths,
        "layoutResults": layout_results,
        "slides": [{"index": item["number"], "title": item["title"]} for item in slides],
        "output": str(args.output_pdf),
        "contactSheet": str(args.contact_sheet),
    }
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
