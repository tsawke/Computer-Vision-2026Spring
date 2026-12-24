import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(size: int):
    for name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def sample_indices(frame_count: int, count: int):
    if frame_count <= count:
        return list(range(frame_count))
    return [round(idx * (frame_count - 1) / (count - 1)) for idx in range(count)]


def resize(image: Image.Image, width: int):
    scale = width / image.width
    height = max(1, round(image.height * scale))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def collect_pngs(directory: Path):
    if not directory.is_dir():
        raise SystemExit(f"Directory not found: {directory}")
    files = sorted(directory.glob("*.png"))
    if not files:
        raise SystemExit(f"No PNG files found in {directory}")
    return files


def paste_panel(canvas, image, x, y, width, height):
    panel = Image.new("RGB", (width, height), "white")
    panel.paste(image, (0, 0))
    canvas.paste(panel, (x, y))


def make_grid(rows, column_titles, title, output_png: Path, thumb_width: int):
    font_title = load_font(24)
    font = load_font(15)
    pad = 12
    title_h = 42
    label_h = 24
    cols = len(column_titles)

    resized_rows = []
    for row_name, panels in rows:
        resized = [resize(panel.convert("RGB"), thumb_width) for panel in panels]
        resized_rows.append((row_name, resized))

    thumb_h = max(panel.height for _, panels in resized_rows for panel in panels)
    canvas_w = cols * thumb_width + (cols + 1) * pad
    canvas_h = title_h + len(rows) * (thumb_h + label_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), title, fill=(20, 35, 50), font=font_title)
    for col, text in enumerate(column_titles):
        draw.text((pad + col * (thumb_width + pad), title_h - 16), text, fill=(70, 80, 90), font=font)

    for row, (row_name, panels) in enumerate(resized_rows):
        y = title_h + pad + row * (thumb_h + label_h + pad)
        for col, panel in enumerate(panels):
            x = pad + col * (thumb_width + pad)
            paste_panel(canvas, panel, x, y, thumb_width, thumb_h)
            if col == 0:
                draw.text((x, y + thumb_h + 5), row_name, fill=(40, 48, 56), font=font)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_png)


def make_diff(before: Image.Image, after: Image.Image):
    before_arr = np.asarray(before.convert("RGB"), dtype=np.int16)
    after_arr = np.asarray(after.convert("RGB").resize(before.size), dtype=np.int16)
    diff = np.abs(before_arr - after_arr).astype(np.uint8)
    boost = np.clip(diff * 3, 0, 255).astype(np.uint8)
    return Image.fromarray(boost)


def make_outputs(model_root: Path, figures_dir: Path, sup_dir: Path, samples: int, thumb_width: int):
    render_root = model_root / "train" / "ours_10000"
    removal_root = model_root / "train" / "ours_object_removal" / "iteration_10000"

    gt_files = collect_pngs(render_root / "gt")
    render_files = collect_pngs(render_root / "renders")
    gt_mask_files = collect_pngs(render_root / "gt_objects_color")
    pred_mask_files = collect_pngs(render_root / "objects_pred")
    removal_files = collect_pngs(removal_root / "renders")

    frame_count = min(len(gt_files), len(render_files), len(gt_mask_files), len(pred_mask_files), len(removal_files))
    indices = sample_indices(frame_count, samples)

    seg_rows = []
    removal_rows = []
    for idx in indices:
        name = gt_files[idx].stem
        gt = Image.open(gt_files[idx])
        render = Image.open(render_files[idx])
        gt_mask = Image.open(gt_mask_files[idx])
        pred_mask = Image.open(pred_mask_files[idx])
        removed = Image.open(removal_files[idx])
        seg_rows.append((name, [gt, render, gt_mask, pred_mask]))
        removal_rows.append((name, [gt, render, removed, make_diff(render, removed)]))

    make_grid(
        seg_rows,
        ["GT image", "3DGS render", "pseudo GT mask", "3D predicted mask"],
        "Self-captured custom scene: 10k Gaussian Grouping render and masks",
        figures_dir / "custom_3d_training_segmentation_grid.png",
        thumb_width,
    )
    make_grid(
        removal_rows,
        ["GT image", "before removal", "after 3D removal", "difference"],
        "Self-captured custom scene: red-can 3D object removal",
        figures_dir / "custom_3d_removal_before_after_grid.png",
        thumb_width,
    )

    sup_dir.mkdir(parents=True, exist_ok=True)
    copies = [
        (render_root / "concat" / "result.mp4", sup_dir / "custom_scene_10k_3d_render_segmentation.mp4"),
        (removal_root / "concat" / "result.mp4", sup_dir / "custom_scene_10k_3d_removal.mp4"),
    ]
    for src, dst in copies:
        if not src.is_file():
            raise SystemExit(f"Expected video not found: {src}")
        shutil.copy2(src, dst)

    print(
        {
            "model_root": str(model_root),
            "frame_count": frame_count,
            "sample_indices": indices,
            "figures": [
                str(figures_dir / "custom_3d_training_segmentation_grid.png"),
                str(figures_dir / "custom_3d_removal_before_after_grid.png"),
            ],
            "videos": [str(dst) for _, dst in copies],
        }
    )


def main():
    parser = argparse.ArgumentParser(description="Build final custom Stage-6 media from a trained 10k model.")
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    parser.add_argument("--sup-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--thumb-width", type=int, default=260)
    args = parser.parse_args()

    make_outputs(args.model_root, args.figures_dir, args.sup_dir, args.samples, args.thumb_width)


if __name__ == "__main__":
    main()
