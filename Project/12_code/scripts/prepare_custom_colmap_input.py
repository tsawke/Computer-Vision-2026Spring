import argparse
import json
import shutil
from pathlib import Path

from PIL import Image


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}


def collect_images(input_dir: Path):
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS
    )


def resize_to_width(image: Image.Image, max_width: int) -> Image.Image:
    if image.width <= max_width:
        return image.copy()
    scale = max_width / image.width
    target_size = (max_width, max(1, round(image.height * scale)))
    return image.resize(target_size, Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare filtered self-captured frames as a reproducible COLMAP input directory."
    )
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--max-width", type=int, default=1920)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()

    if not args.frames_dir.is_dir():
        raise SystemExit(f"Frames directory not found: {args.frames_dir}")
    if args.max_width <= 0:
        raise SystemExit("--max-width must be positive")

    images = collect_images(args.frames_dir)
    if not images:
        raise SystemExit(f"No images found in {args.frames_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for old_image in collect_images(args.output_dir):
            old_image.unlink()

    records = []
    for image_path in images:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            prepared = resize_to_width(image, args.max_width)
            out_path = args.output_dir / f"{image_path.stem}.jpg"
            prepared.save(out_path, quality=args.quality, optimize=True)
            records.append(
                {
                    "file": out_path.name,
                    "source_size": [image.width, image.height],
                    "output_size": [prepared.width, prepared.height],
                    "resized": [image.width, image.height] != [prepared.width, prepared.height],
                }
            )

    summary = {
        "input_dir": str(args.frames_dir),
        "output_dir": str(args.output_dir),
        "max_width": args.max_width,
        "quality": args.quality,
        "frame_count": len(records),
        "source_size_counts": {},
        "output_size_counts": {},
        "frames": records,
    }
    for record in records:
        source_key = f"{record['source_size'][0]}x{record['source_size'][1]}"
        output_key = f"{record['output_size'][0]}x{record['output_size'][1]}"
        summary["source_size_counts"][source_key] = summary["source_size_counts"].get(source_key, 0) + 1
        summary["output_size_counts"][output_key] = summary["output_size_counts"].get(output_key, 0) + 1

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
