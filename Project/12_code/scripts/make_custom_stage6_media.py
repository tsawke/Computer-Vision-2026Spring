import argparse
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}


def collect_images(directory: Path):
    return sorted(
        path
        for path in directory.iterdir()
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
    for name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def label_to_rgb(label: np.ndarray):
    out = np.full((*label.shape, 3), 245, dtype=np.uint8)
    out[label == 1] = np.array([235, 45, 35], dtype=np.uint8)
    return out


def overlay_red(image_rgb: np.ndarray, label: np.ndarray, alpha=0.55):
    out = image_rgb.astype(np.float32).copy()
    mask = label == 1
    color = np.array([255, 35, 35], dtype=np.float32)
    out[mask] = (1.0 - alpha) * out[mask] + alpha * color
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_rgb(image: Image.Image, width: int):
    scale = width / image.width
    height = max(1, round(image.height * scale))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def make_segmentation_grid(images, mask_dir: Path, output_png: Path, count: int, thumb_width: int):
    selected = sample_evenly(images, count)
    font = load_font(20)
    small = load_font(14)
    pad = 12
    title_h = 46
    label_h = 24
    cols = 3
    rows = len(selected)
    thumbs = []

    for image_path in selected:
        mask_path = mask_dir / f"{image_path.stem}.png"
        if not mask_path.is_file():
            raise SystemExit(f"Mask not found for {image_path.name}: {mask_path}")
        image = Image.open(image_path).convert("RGB")
        label = np.array(Image.open(mask_path).convert("L"))
        image_rgb = np.array(image)
        panels = [
            image,
            Image.fromarray(label_to_rgb(label)),
            Image.fromarray(overlay_red(image_rgb, label)),
        ]
        thumbs.append((image_path.name, [resize_rgb(panel, thumb_width) for panel in panels]))

    thumb_h = max(panel.height for _, panels in thumbs for panel in panels)
    canvas_w = cols * thumb_width + (cols + 1) * pad
    canvas_h = title_h + rows * (thumb_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), "Custom scene pseudo labels: red can target", fill=(20, 35, 50), font=font)
    for col, title in enumerate(["original", "red mask", "overlay"]):
        draw.text((pad + col * (thumb_width + pad), title_h - 18), title, fill=(70, 80, 90), font=small)

    for row, (name, panels) in enumerate(thumbs):
        y = title_h + pad + row * (thumb_h + label_h + pad)
        for col, panel in enumerate(panels):
            x = pad + col * (thumb_width + pad)
            canvas.paste(panel, (x, y))
            if col == 0:
                draw.text((x, y + thumb_h + 5), name, fill=(40, 48, 56), font=small)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_png)


def make_inpaint(image_rgb: np.ndarray, label: np.ndarray):
    mask = (label == 1).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((19, 19), np.uint8), iterations=1)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, mask, 9, cv2.INPAINT_TELEA)
    return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB), mask


def make_removal_grid(images, mask_dir: Path, output_png: Path, count: int, thumb_width: int):
    selected = sample_evenly(images, count)
    font = load_font(20)
    small = load_font(14)
    pad = 12
    title_h = 46
    label_h = 24
    cols = 3
    rows = len(selected)
    thumbs = []

    for image_path in selected:
        mask_path = mask_dir / f"{image_path.stem}.png"
        image = Image.open(image_path).convert("RGB")
        label = np.array(Image.open(mask_path).convert("L"))
        image_rgb = np.array(image)
        removed, dilated = make_inpaint(image_rgb, label)
        panels = [
            image,
            Image.fromarray(np.dstack([dilated, np.zeros_like(dilated), np.zeros_like(dilated)])),
            Image.fromarray(removed),
        ]
        thumbs.append((image_path.name, [resize_rgb(panel, thumb_width) for panel in panels]))

    thumb_h = max(panel.height for _, panels in thumbs for panel in panels)
    canvas_w = cols * thumb_width + (cols + 1) * pad
    canvas_h = title_h + rows * (thumb_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), "Custom scene red-can removal sanity check", fill=(20, 35, 50), font=font)
    for col, title in enumerate(["before", "dilated mask", "2D inpaint result"]):
        draw.text((pad + col * (thumb_width + pad), title_h - 18), title, fill=(70, 80, 90), font=small)

    for row, (name, panels) in enumerate(thumbs):
        y = title_h + pad + row * (thumb_h + label_h + pad)
        for col, panel in enumerate(panels):
            x = pad + col * (thumb_width + pad)
            canvas.paste(panel, (x, y))
            if col == 0:
                draw.text((x, y + thumb_h + 5), name, fill=(40, 48, 56), font=small)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_png)


def write_video(frames, output_mp4: Path, fps=12):
    if not frames:
        raise SystemExit(f"No frames to write for {output_mp4}")
    height, width = frames[0].shape[:2]
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"Could not open video writer: {output_mp4}")
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def make_videos(images, mask_dir: Path, seg_mp4: Path, removal_mp4: Path, width=960):
    seg_frames = []
    removal_frames = []
    for image_path in images:
        image = Image.open(image_path).convert("RGB")
        label = np.array(Image.open(mask_dir / f"{image_path.stem}.png").convert("L"))
        image_rgb = np.array(resize_rgb(image, width))
        label_small = np.array(
            Image.fromarray(label).resize((image_rgb.shape[1], image_rgb.shape[0]), Image.Resampling.NEAREST)
        )
        mask_rgb = label_to_rgb(label_small)
        overlay = overlay_red(image_rgb, label_small)
        seg_frames.append(np.concatenate([image_rgb, mask_rgb, overlay], axis=1))

        removed, dilated = make_inpaint(image_rgb, label_small)
        dilated_rgb = np.dstack([dilated, np.zeros_like(dilated), np.zeros_like(dilated)])
        removal_frames.append(np.concatenate([image_rgb, dilated_rgb, removed], axis=1))

    write_video(seg_frames, seg_mp4)
    write_video(removal_frames, removal_mp4)


def parse_points3d_txt(path: Path):
    points = []
    colors = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        points.append([float(parts[1]), float(parts[2]), float(parts[3])])
        colors.append([int(parts[4]), int(parts[5]), int(parts[6])])
    return np.array(points, dtype=np.float32), np.array(colors, dtype=np.uint8)


def qvec_to_rotmat(qvec):
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float32,
    )


def parse_images_txt(path: Path):
    centers = []
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line or line.startswith("#"):
            idx += 1
            continue
        parts = line.split()
        if len(parts) >= 10:
            qvec = np.array([float(value) for value in parts[1:5]], dtype=np.float32)
            tvec = np.array([float(value) for value in parts[5:8]], dtype=np.float32)
            rot = qvec_to_rotmat(qvec)
            centers.append((-rot.T @ tvec).tolist())
            idx += 2
        else:
            idx += 1
    return np.array(centers, dtype=np.float32)


def read_text_file(path: Path):
    for encoding in ["utf-8", "utf-8-sig", "utf-16"]:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def parse_analyzer_log(path: Path):
    metrics = {}
    if path is None or not path.is_file():
        return metrics
    patterns = {
        "Registered images": "registered_images",
        "Points": "points",
        "Mean track length": "mean_track_length",
        "Mean reprojection error": "mean_reprojection_error_px",
    }
    for raw in read_text_file(path).splitlines():
        for label, key in patterns.items():
            if label in raw:
                match = re.search(rf"{re.escape(label)}:\s*([0-9.]+)", raw)
                if match:
                    value = float(match.group(1))
                    metrics[key] = int(value) if value.is_integer() else round(value, 4)
    return metrics


def read_json_file(path: Path):
    for encoding in ["utf-8", "utf-8-sig", "utf-16"]:
        try:
            return json.loads(path.read_text(encoding=encoding))
        except UnicodeError:
            continue
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def draw_scatter(draw, points, colors, cameras, box, axes):
    x0, y0, x1, y1 = box
    if points.size == 0:
        draw.rectangle(box, outline=(180, 180, 180))
        return
    xy = points[:, axes]
    lo = np.percentile(xy, 1, axis=0)
    hi = np.percentile(xy, 99, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    norm = np.clip((xy - lo) / span, 0, 1)
    if len(points) > 18000:
        step = math.ceil(len(points) / 18000)
        norm = norm[::step]
        colors = colors[::step]
    px = (x0 + norm[:, 0] * (x1 - x0 - 1)).astype(int)
    py = (y1 - norm[:, 1] * (y1 - y0 - 1)).astype(int)
    for x, y, color in zip(px, py, colors):
        draw.point((int(x), int(y)), fill=tuple(int(v) for v in color))

    if cameras.size:
        cam_xy = cameras[:, axes]
        cam_norm = np.clip((cam_xy - lo) / span, 0, 1)
        cam_px = (x0 + cam_norm[:, 0] * (x1 - x0 - 1)).astype(int)
        cam_py = (y1 - cam_norm[:, 1] * (y1 - y0 - 1)).astype(int)
        for x, y in zip(cam_px, cam_py):
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(20, 80, 220), outline=(255, 255, 255))
    draw.rectangle(box, outline=(180, 190, 200), width=1)


def make_colmap_figure(text_model_dir: Path, registration_json: Path, analyzer_log: Path, output_png: Path):
    points, colors = parse_points3d_txt(text_model_dir / "points3D.txt")
    cameras = parse_images_txt(text_model_dir / "images.txt")
    registration = read_json_file(registration_json) if registration_json.is_file() else {}
    analyzer = parse_analyzer_log(analyzer_log)

    canvas = Image.new("RGB", (1400, 820), "white")
    draw = ImageDraw.Draw(canvas)
    title = load_font(28)
    font = load_font(20)
    small = load_font(16)
    draw.text((28, 22), "Custom Scene COLMAP Reconstruction", fill=(20, 35, 50), font=title)

    metrics = registration.get("metrics", {})
    lines = [
        f"Input/registered images: {metrics.get('registered_input_images', '?')}/{metrics.get('input_image_count', '?')}",
        f"Registration ratio: {metrics.get('registration_ratio', '?')}",
        f"Sparse points: {analyzer.get('points', len(points))}",
        f"Mean track length: {analyzer.get('mean_track_length', '?')}",
        f"Mean reprojection error: {analyzer.get('mean_reprojection_error_px', '?')} px",
        "Blue dots: camera centers; colored dots: sparse 3D points",
    ]
    for idx, line in enumerate(lines):
        draw.text((28, 76 + idx * 30), line, fill=(45, 55, 65), font=font if idx < 5 else small)

    draw.text((28, 285), "Top view projection", fill=(45, 55, 65), font=font)
    draw_scatter(draw, points, colors, cameras, (28, 318, 668, 782), axes=[0, 1])
    draw.text((730, 285), "Side view projection", fill=(45, 55, 65), font=font)
    draw_scatter(draw, points, colors, cameras, (730, 318, 1370, 782), axes=[0, 2])

    output_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_png)


def main():
    parser = argparse.ArgumentParser(description="Build custom-scene report figures and supplementary videos.")
    parser.add_argument("scene_dir", type=Path)
    parser.add_argument("fig_dir", type=Path)
    parser.add_argument("sup_dir", type=Path)
    parser.add_argument("--registration-json", type=Path, default=None)
    parser.add_argument("--analyzer-log", type=Path, default=None)
    parser.add_argument("--text-model-dir", type=Path, default=None)
    parser.add_argument("--grid-count", type=int, default=6)
    args = parser.parse_args()

    images_dir = args.scene_dir / "images"
    mask_dir = args.scene_dir / "object_mask"
    if not images_dir.is_dir():
        raise SystemExit(f"Missing images directory: {images_dir}")
    if not mask_dir.is_dir():
        raise SystemExit(f"Missing object mask directory: {mask_dir}")
    images = collect_images(images_dir)
    if not images:
        raise SystemExit(f"No images found in {images_dir}")

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.sup_dir.mkdir(parents=True, exist_ok=True)

    make_segmentation_grid(
        images,
        mask_dir,
        args.fig_dir / "custom_segmentation_grid.png",
        count=args.grid_count,
        thumb_width=360,
    )
    make_removal_grid(
        images,
        mask_dir,
        args.fig_dir / "custom_removal_before_after_grid.png",
        count=args.grid_count,
        thumb_width=360,
    )
    make_videos(
        images,
        mask_dir,
        args.sup_dir / "custom_scene_red_can_segmentation.mp4",
        args.sup_dir / "custom_scene_red_can_removal_2d_inpaint.mp4",
    )
    if args.text_model_dir is not None and args.registration_json is not None:
        make_colmap_figure(
            args.text_model_dir,
            args.registration_json,
            args.analyzer_log,
            args.fig_dir / "custom_colmap_reconstruction_status.png",
        )

    print(
        json.dumps(
            {
                "figures": [
                    str(args.fig_dir / "custom_segmentation_grid.png"),
                    str(args.fig_dir / "custom_removal_before_after_grid.png"),
                    str(args.fig_dir / "custom_colmap_reconstruction_status.png"),
                ],
                "videos": [
                    str(args.sup_dir / "custom_scene_red_can_segmentation.mp4"),
                    str(args.sup_dir / "custom_scene_red_can_removal_2d_inpaint.mp4"),
                ],
                "frames": len(images),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
