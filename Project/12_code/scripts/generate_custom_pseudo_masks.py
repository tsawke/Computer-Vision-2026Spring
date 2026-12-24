import argparse
import json
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = {
    0: "background/table",
    1: "red can",
    2: "gray mug",
}
OVERLAY_COLORS = {
    1: np.array([235, 45, 35], dtype=np.float32),
    2: np.array([42, 132, 210], dtype=np.float32),
}


def collect_images(input_dir: Path):
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS
    )


def clean_dir(directory: Path):
    if not directory.exists():
        return
    for path in directory.iterdir():
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)


def keep_components(
    mask: np.ndarray,
    min_area: int,
    max_components: Optional[int] = None,
    reject_border: bool = False,
    border_margin: int = 8,
):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    components = []
    height, width = mask.shape[:2]
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        comp_width = int(stats[label, cv2.CC_STAT_WIDTH])
        comp_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        touches_border = (
            left <= border_margin
            or top <= border_margin
            or left + comp_width >= width - border_margin
            or top + comp_height >= height - border_margin
        )
        if area >= min_area:
            if reject_border and touches_border:
                continue
            components.append((area, label))
    components.sort(reverse=True)
    if max_components is not None:
        components = components[:max_components]

    kept = np.zeros(mask.shape, dtype=np.uint8)
    for _, label in components:
        kept[labels == label] = 255
    return kept, [area for area, _ in components]


def generate_mask(image_bgr: np.ndarray, min_red_area: int, min_mug_area: int, include_mug: bool):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    red_1 = cv2.inRange(hsv, (0, 45, 45), (13, 255, 255))
    red_2 = cv2.inRange(hsv, (168, 45, 45), (179, 255, 255))
    red = cv2.bitwise_or(red_1, red_2)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    red, red_areas = keep_components(red, min_red_area, max_components=1, reject_border=True)

    label = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    mug_areas = []
    if include_mug:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        max_channel = rgb.max(axis=2)
        min_channel = rgb.min(axis=2)
        neutral = (
            (max_channel - min_channel < 48)
            & (max_channel > 45)
            & (max_channel < 185)
            & (hsv[:, :, 1] < 80)
        ).astype(np.uint8) * 255
        neutral[red > 0] = 0
        neutral = cv2.morphologyEx(neutral, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        neutral = cv2.morphologyEx(neutral, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
        mug, mug_areas = keep_components(neutral, min_mug_area, max_components=3)
        label[mug > 0] = 2
    label[red > 0] = 1
    return label, red_areas, mug_areas


def overlay_mask(image_rgb: np.ndarray, label: np.ndarray, alpha: float):
    out = image_rgb.astype(np.float32).copy()
    for class_id, color in OVERLAY_COLORS.items():
        mask = label == class_id
        out[mask] = (1.0 - alpha) * out[mask] + alpha * color
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(
        description="Generate deterministic pseudo object masks for the self-captured red-can/gray-mug scene."
    )
    parser.add_argument("images_dir", type=Path)
    parser.add_argument("mask_dir", type=Path)
    parser.add_argument("--overlay-dir", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--min-red-area", type=int, default=8000)
    parser.add_argument("--min-mug-area", type=int, default=2400)
    parser.add_argument(
        "--include-mug",
        action="store_true",
        help="Also attempt a gray-mug pseudo mask. Red-only is the default because it is more stable.",
    )
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if not args.images_dir.is_dir():
        raise SystemExit(f"Images directory not found: {args.images_dir}")

    images = collect_images(args.images_dir)
    if not images:
        raise SystemExit(f"No images found in {args.images_dir}")

    args.mask_dir.mkdir(parents=True, exist_ok=True)
    if args.overlay_dir is not None:
        args.overlay_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        clean_dir(args.mask_dir)
        if args.overlay_dir is not None:
            clean_dir(args.overlay_dir)

    records = []
    for image_path in images:
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise SystemExit(f"Could not read image: {image_path}")
        label, red_areas, mug_areas = generate_mask(
            image_bgr, args.min_red_area, args.min_mug_area, include_mug=args.include_mug
        )
        Image.fromarray(label, mode="L").save(args.mask_dir / f"{image_path.stem}.png")

        if args.overlay_dir is not None:
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            overlay = overlay_mask(image_rgb, label, args.alpha)
            Image.fromarray(overlay).save(args.overlay_dir / f"{image_path.stem}.jpg", quality=95)

        records.append(
            {
                "file": image_path.name,
                "red_pixels": int(np.sum(label == 1)),
                "mug_pixels": int(np.sum(label == 2)),
                "red_component_areas": red_areas,
                "mug_component_areas": mug_areas,
            }
        )

    red_present = sum(1 for item in records if item["red_pixels"] > 0)
    mug_present = sum(1 for item in records if item["mug_pixels"] > 0)
    classes = {key: value for key, value in CLASS_NAMES.items() if args.include_mug or key != 2}
    summary = {
        "images_dir": str(args.images_dir),
        "mask_dir": str(args.mask_dir),
        "overlay_dir": str(args.overlay_dir) if args.overlay_dir is not None else None,
        "frame_count": len(records),
        "classes": classes,
        "include_mug": args.include_mug,
        "red_present_frames": red_present,
        "mug_present_frames": mug_present,
        "red_present_ratio": round(red_present / len(records), 6),
        "mug_present_ratio": round(mug_present / len(records), 6),
        "min_red_area": args.min_red_area,
        "min_mug_area": args.min_mug_area,
        "frames": records,
    }

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
