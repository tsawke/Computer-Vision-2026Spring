import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}


def collect_images(frames_dir: Path):
    return sorted(
        path
        for path in frames_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS
    )


def sample_evenly(items, count):
    if len(items) <= count:
        return items
    if count <= 1:
        return [items[0]]
    indexes = [round(idx * (len(items) - 1) / (count - 1)) for idx in range(count)]
    return [items[idx] for idx in indexes]


def load_font(size=18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main():
    parser = argparse.ArgumentParser(
        description="Create a compact contact sheet for self-captured custom-scene frames."
    )
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("output_png", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--label", default="Self-captured custom scene")
    args = parser.parse_args()

    if not args.frames_dir.is_dir():
        raise SystemExit(f"Frames directory not found: {args.frames_dir}")

    images = collect_images(args.frames_dir)
    if not images:
        raise SystemExit(f"No image frames found in {args.frames_dir}")

    selected = sample_evenly(images, args.count)
    cols = max(1, args.cols)
    rows = math.ceil(len(selected) / cols)
    pad = 12
    title_h = 44
    label_h = 26
    font = load_font(18)
    small_font = load_font(14)

    thumbs = []
    for path in selected:
        with Image.open(path) as image:
            image = image.convert("RGB")
            scale = args.thumb_width / image.width
            thumb_h = max(1, round(image.height * scale))
            thumbs.append((path.name, image.resize((args.thumb_width, thumb_h), Image.Resampling.LANCZOS)))

    thumb_h = max(thumb.height for _, thumb in thumbs)
    canvas_w = cols * args.thumb_width + (cols + 1) * pad
    canvas_h = title_h + rows * (thumb_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), args.label, fill=(18, 38, 58), font=font)
    draw.text(
        (canvas_w - pad - 220, 15),
        f"{len(images)} frames, {len(selected)} shown",
        fill=(86, 101, 112),
        font=small_font,
    )

    for idx, (name, thumb) in enumerate(thumbs):
        row = idx // cols
        col = idx % cols
        x = pad + col * (args.thumb_width + pad)
        y = title_h + pad + row * (thumb_h + label_h + pad)
        canvas.paste(thumb, (x, y))
        draw.text((x, y + thumb_h + 5), name, fill=(40, 48, 56), font=small_font)

    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output_png)
    print(f"Wrote {args.output_png}")


if __name__ == "__main__":
    main()
