"""Generate all derived artifacts for Assignment 1 inside assignment1_submission.

This script writes files into two places:

1. `code/custom_data/`
   - `portrait_calm.png`
   - `portrait_surprised.png`
   - `tram_profile.png`
   - `sports_car_profile.png`

2. `results/`
   Filtering sanity checks:
   - `identity_image.jpg`
   - `blur_image.jpg`
   - `large_blur_image.jpg`
   - `sobel_image.jpg`
   - `laplacian_image.jpg`
   - `high_pass_image.jpg`
   - `filtering_overview.jpg`

   Per-pair hybrid outputs for every entry in `pair_manifest.json`:
   - `<pair>_low.jpg`
   - `<pair>_high.jpg`
   - `<pair>_hybrid.jpg`
   - `<pair>_hybrid_scales.jpg`
   - `<pair>_cutoff_sweep.jpg`

   Starter-compatible aliases for the dog/cat example:
   - `low_frequencies.jpg`
   - `high_frequencies.jpg`
   - `hybrid_image.jpg`
   - `hybrid_image_scales.jpg`

   Bonus and summary figures:
   - `all_hybrid_examples.jpg`
   - `custom_pairs_overview.jpg`
   - `cutoff_sweep_compact.jpg`
   - `filter_runtime_comparison.png`

   Tables:
   - `filter_validation_summary.csv`
   - `filter_runtime_summary.csv`
   - `pair_cutoff_summary.csv`

The final writeup markdown is maintained separately in `results/writeup.md`.
After these assets are generated, `zip_submission.py` can package the final
submission folder.
"""

import csv
import json
import time
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from student_code import create_hybrid_image, my_imfilter
from utils import (
    gaussian_kernel,
    gaussian_vector,
    im_range,
    load_image,
    resize_image,
    save_image,
    single2im,
    vis_hybrid_image,
)


# Shared paths for the self-contained submission workspace.
CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"
CUSTOM_DATA_DIR = CODE_DIR / "custom_data"
MANIFEST_PATH = CODE_DIR / "pair_manifest.json"
SWEEP_CUTOFFS = list(range(3, 11))
FONT = ImageFont.load_default()
if hasattr(Image, "Resampling"):
    _BICUBIC = Image.Resampling.BICUBIC
else:
    _BICUBIC = Image.BICUBIC


# Small Pillow helpers used to assemble collage/report images.
def _to_pil(image):
    return Image.fromarray(single2im(image))


def _fit_image(image, width, height):
    pil_image = _to_pil(image)
    fitted = Image.new("RGB", (width, height), color=(248, 248, 248))
    pil_image.thumbnail((width, height), _BICUBIC)
    offset_x = (width - pil_image.width) // 2
    offset_y = (height - pil_image.height) // 2
    fitted.paste(pil_image, (offset_x, offset_y))
    return fitted


def _labeled_tile(image, title, subtitle=None, width=260, image_height=150):
    title_lines = textwrap.wrap(title, width=28) or [""]
    subtitle_lines = textwrap.wrap(subtitle, width=34) if subtitle else []
    label_height = 10 + 16 * (len(title_lines) + len(subtitle_lines))
    tile = Image.new(
        "RGB", (width, image_height + label_height + 6), color=(250, 250, 250)
    )
    tile.paste(_fit_image(image, width, image_height), (0, 0))
    draw = ImageDraw.Draw(tile)
    text_y = image_height + 8
    for line in title_lines:
        draw.text((8, text_y), line, fill=(25, 25, 25), font=FONT)
        text_y += 14
    for line in subtitle_lines:
        draw.text((8, text_y), line, fill=(85, 85, 85), font=FONT)
        text_y += 14
    return tile


def _stack_rows(rows, padding=14, background=(255, 255, 255)):
    widths = [
        sum(tile.width for tile in row) + padding * (len(row) - 1) for row in rows
    ]
    heights = [max(tile.height for tile in row) for row in rows]
    canvas = Image.new(
        "RGB",
        (max(widths) + 2 * padding, sum(heights) + padding * (len(rows) + 1)),
        background,
    )
    y = padding
    for row, row_height in zip(rows, heights):
        x = padding
        for tile in row:
            canvas.paste(tile, (x, y))
            x += tile.width + padding
        y += row_height + padding
    return canvas


def _save_pil(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.stem + "_tmp" + path.suffix)
    image_format = path.suffix.lstrip(".").upper()
    if image_format == "JPG":
        image_format = "JPEG"
    with temp_path.open("wb") as handle:
        image.save(handle, format=image_format)
    temp_path.replace(path)


def load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["pairs"]


def ensure_directories():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CUSTOM_DATA_DIR.mkdir(parents=True, exist_ok=True)


def _gradient_background(size, top_color, bottom_color):
    height, width = size[1], size[0]
    mix = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top = np.array(top_color, dtype=np.float32).reshape(1, 1, 3)
    bottom = np.array(bottom_color, dtype=np.float32).reshape(1, 1, 3)
    image = (1.0 - mix) * top + mix * bottom
    image = np.repeat(image, width, axis=1)
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))


def _draw_custom_portraits():
    # Draw a fully local face pair so the bonus submission does not depend
    # on downloading or licensing external portrait images.
    size = (320, 360)
    background = _gradient_background(size, (238, 233, 225), (212, 220, 238))

    def portrait(expression):
        image = background.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 265, 320, 360), fill=(198, 178, 170))
        draw.polygon([(72, 355), (160, 200), (248, 355)], fill=(105, 132, 168))
        draw.ellipse(
            (70, 34, 252, 290), fill=(234, 202, 177), outline=(180, 140, 120), width=2
        )
        draw.pieslice((48, 6, 272, 240), 185, 355, fill=(82, 53, 41))
        draw.rectangle((112, 150, 128, 188), fill=(234, 202, 177))
        draw.rectangle((192, 150, 208, 188), fill=(234, 202, 177))
        draw.ellipse((103, 152, 137, 186), fill=(248, 248, 248))
        draw.ellipse((183, 152, 217, 186), fill=(248, 248, 248))

        if expression == "calm":
            draw.arc((92, 134, 148, 158), 190, 350, fill=(70, 50, 44), width=3)
            draw.arc((172, 134, 228, 158), 190, 350, fill=(70, 50, 44), width=3)
            draw.ellipse((115, 163, 127, 175), fill=(60, 48, 42))
            draw.ellipse((195, 163, 207, 175), fill=(60, 48, 42))
            draw.line(
                (160, 182, 151, 220, 160, 224, 169, 220), fill=(154, 112, 96), width=3
            )
            draw.arc((118, 224, 202, 260), 15, 165, fill=(158, 80, 92), width=4)
            draw.ellipse((86, 210, 112, 230), outline=(228, 160, 170), width=2)
            draw.ellipse((208, 210, 234, 230), outline=(228, 160, 170), width=2)
        else:
            draw.arc((92, 124, 148, 148), 200, 350, fill=(70, 50, 44), width=4)
            draw.arc((172, 124, 228, 148), 190, 340, fill=(70, 50, 44), width=4)
            draw.ellipse((112, 158, 130, 180), fill=(60, 48, 42))
            draw.ellipse((190, 158, 208, 180), fill=(60, 48, 42))
            draw.line(
                (160, 180, 151, 222, 160, 228, 169, 222), fill=(154, 112, 96), width=3
            )
            draw.ellipse(
                (130, 230, 190, 285), fill=(96, 42, 58), outline=(60, 20, 32), width=3
            )
            draw.ellipse((140, 240, 180, 274), fill=(240, 210, 214))
            draw.line((95, 170, 140, 170), fill=(110, 110, 110), width=2)
            draw.line((180, 170, 225, 170), fill=(110, 110, 110), width=2)
            draw.arc((92, 148, 148, 188), 0, 360, fill=(105, 105, 105), width=2)
            draw.arc((172, 148, 228, 188), 0, 360, fill=(105, 105, 105), width=2)
            draw.line((148, 168, 172, 168), fill=(105, 105, 105), width=2)

        return image

    _save_pil(portrait("calm"), CUSTOM_DATA_DIR / "portrait_calm.png")
    _save_pil(portrait("surprised"), CUSTOM_DATA_DIR / "portrait_surprised.png")


def _draw_custom_vehicles():
    # Draw a second self-contained side-profile pair for the bonus section.
    size = (420, 220)
    background = _gradient_background(size, (197, 225, 244), (242, 245, 247))

    def wheel(draw, center):
        x, y = center
        draw.ellipse((x - 26, y - 26, x + 26, y + 26), fill=(32, 32, 40))
        draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill=(190, 190, 196))

    def tram():
        image = background.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 168, 420, 220), fill=(128, 128, 136))
        draw.rectangle(
            (56, 80, 352, 162), fill=(214, 76, 55), outline=(122, 38, 30), width=3
        )
        for left in range(86, 308, 54):
            draw.rectangle(
                (left, 95, left + 38, 135),
                fill=(220, 240, 247),
                outline=(115, 115, 120),
                width=2,
            )
        draw.rectangle(
            (316, 94, 344, 162), fill=(230, 224, 206), outline=(115, 115, 120), width=2
        )
        draw.rectangle((56, 145, 352, 152), fill=(245, 204, 76))
        draw.line((170, 80, 188, 42, 230, 42, 248, 80), fill=(76, 76, 82), width=4)
        wheel(draw, (132, 168))
        wheel(draw, (286, 168))
        return image

    def sports_car():
        image = background.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 168, 420, 220), fill=(128, 128, 136))
        body = [
            (64, 162),
            (88, 142),
            (136, 138),
            (170, 110),
            (250, 104),
            (300, 132),
            (338, 136),
            (360, 154),
            (336, 162),
        ]
        draw.polygon(body, fill=(44, 124, 214), outline=(16, 58, 118))
        draw.polygon(
            [(176, 110), (244, 110), (278, 136), (160, 136)],
            fill=(205, 228, 242),
            outline=(92, 110, 128),
        )
        draw.line((306, 136, 338, 124), fill=(16, 58, 118), width=4)
        draw.line((90, 148, 122, 148), fill=(245, 236, 188), width=4)
        draw.line((306, 148, 334, 148), fill=(224, 86, 74), width=4)
        wheel(draw, (138, 168))
        wheel(draw, (286, 168))
        return image

    _save_pil(tram(), CUSTOM_DATA_DIR / "tram_profile.png")
    _save_pil(sports_car(), CUSTOM_DATA_DIR / "sports_car_profile.png")


def build_custom_assets():
    # Only regenerate assets that are missing so reruns stay fast.
    ensure_directories()
    required_files = [
        CUSTOM_DATA_DIR / "portrait_calm.png",
        CUSTOM_DATA_DIR / "portrait_surprised.png",
        CUSTOM_DATA_DIR / "tram_profile.png",
        CUSTOM_DATA_DIR / "sports_car_profile.png",
    ]
    if not all(path.exists() for path in required_files[:2]):
        _draw_custom_portraits()
    if not all(path.exists() for path in required_files[2:]):
        _draw_custom_vehicles()


def _load_pair_images(pair):
    return load_image(pair["image1"]), load_image(pair["image2"])


def generate_pair_outputs(pair, cutoff=None):
    # Produce the full hybrid-image bundle for one pair at one cutoff:
    # low frequencies, display-shifted high frequencies, final hybrid,
    # and the standard multi-scale visualization.
    cutoff = pair["cutoff"] if cutoff is None else cutoff
    image1, image2 = _load_pair_images(pair)
    filter_kernel = gaussian_kernel(cutoff)
    low, high, hybrid = create_hybrid_image(image1, image2, filter_kernel)
    high_vis = np.clip(high + 0.5, 0.0, 1.0)
    return {
        "pair": pair,
        "cutoff": cutoff,
        "low": low,
        "high": high,
        "high_vis": high_vis,
        "hybrid": hybrid,
        "hybrid_scales": vis_hybrid_image(hybrid),
    }


def _save_pair_outputs(outputs):
    # Save the canonical four images for a single pair.
    name = outputs["pair"]["name"]
    save_image(RESULTS_DIR / f"{name}_low.jpg", outputs["low"])
    save_image(RESULTS_DIR / f"{name}_high.jpg", outputs["high_vis"])
    save_image(RESULTS_DIR / f"{name}_hybrid.jpg", outputs["hybrid"])
    save_image(RESULTS_DIR / f"{name}_hybrid_scales.jpg", outputs["hybrid_scales"])


def _overview_row(outputs):
    pair = outputs["pair"]
    title = f"{pair['title']} (cutoff={outputs['cutoff']})"
    return [
        _labeled_tile(outputs["low"], title, "low frequencies"),
        _labeled_tile(outputs["high_vis"], pair["title"], "high frequencies (+0.5)"),
        _labeled_tile(outputs["hybrid"], pair["kind"].title(), "hybrid image"),
        _labeled_tile(outputs["hybrid_scales"], pair["name"], "multi-scale view"),
    ]


def build_filtering_examples():
    # Recreate the classic filtering sanity checks that help verify
    # `my_imfilter()` before trusting the hybrid-image pipeline.
    test_image = resize_image(load_image("../data/cat.bmp"), scale_factor=0.7)

    identity_filter = np.asarray([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)
    identity_image = my_imfilter(test_image, identity_filter)
    save_image(RESULTS_DIR / "identity_image.jpg", identity_image)

    blur_filter = np.ones((3, 3), dtype=np.float32)
    blur_filter /= blur_filter.sum()
    blur_image = im_range(my_imfilter(test_image, blur_filter))
    save_image(RESULTS_DIR / "blur_image.jpg", blur_image)

    gaussian_1d = gaussian_vector(25, 10)
    large_blur_image = my_imfilter(test_image, gaussian_1d)
    large_blur_image = im_range(my_imfilter(large_blur_image, gaussian_1d.T))
    save_image(RESULTS_DIR / "large_blur_image.jpg", large_blur_image)

    sobel_filter = np.asarray([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_image = im_range(my_imfilter(test_image, sobel_filter))
    save_image(RESULTS_DIR / "sobel_image.jpg", sobel_image)

    laplacian_filter = np.asarray([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    laplacian_image = im_range(my_imfilter(test_image, laplacian_filter))
    save_image(RESULTS_DIR / "laplacian_image.jpg", laplacian_image)

    high_pass_image = im_range(test_image - blur_image)
    save_image(RESULTS_DIR / "high_pass_image.jpg", high_pass_image)

    collage_rows = [
        [
            _labeled_tile(identity_image, "Identity", "sanity check"),
            _labeled_tile(blur_image, "3x3 Box Blur", "removes high frequencies"),
            _labeled_tile(
                large_blur_image, "25x25 Gaussian", "separable implementation"
            ),
        ],
        [
            _labeled_tile(sobel_image, "Sobel", "oriented derivative"),
            _labeled_tile(laplacian_image, "Laplacian", "second derivative"),
            _labeled_tile(
                high_pass_image, "Blur subtraction", "alternative high-pass view"
            ),
        ],
    ]
    _save_pil(_stack_rows(collage_rows), RESULTS_DIR / "filtering_overview.jpg")


def build_pair_results(manifest):
    # Generate and save the default outputs for every manifest entry, then
    # assemble collages used by the notebook appendix and writeup.
    outputs = []
    for pair in manifest:
        pair_outputs = generate_pair_outputs(pair)
        _save_pair_outputs(pair_outputs)
        outputs.append(pair_outputs)

    # Keep the starter notebook filenames by mirroring the dog/cat outputs.
    dog_cat_outputs = next(
        item for item in outputs if item["pair"]["name"] == "dog_cat"
    )
    save_image(RESULTS_DIR / "low_frequencies.jpg", dog_cat_outputs["low"])
    save_image(RESULTS_DIR / "high_frequencies.jpg", dog_cat_outputs["high_vis"])
    save_image(RESULTS_DIR / "hybrid_image.jpg", dog_cat_outputs["hybrid"])
    save_image(
        RESULTS_DIR / "hybrid_image_scales.jpg", dog_cat_outputs["hybrid_scales"]
    )

    _save_pil(
        _stack_rows([_overview_row(item) for item in outputs]),
        RESULTS_DIR / "all_hybrid_examples.jpg",
    )
    custom_rows = [
        _overview_row(item) for item in outputs if item["pair"]["kind"] == "custom"
    ]
    _save_pil(_stack_rows(custom_rows), RESULTS_DIR / "custom_pairs_overview.jpg")
    return outputs


def build_cutoff_sweeps(manifest):
    # For each pair, show how the hybrid image changes as cutoff increases.
    representative_rows = []
    for pair in manifest:
        tiles = []
        for cutoff in SWEEP_CUTOFFS:
            outputs = generate_pair_outputs(pair, cutoff=cutoff)
            hybrid_tile = _fit_image(outputs["hybrid"], 180, 110)
            scale_tile = _fit_image(outputs["hybrid_scales"], 180, 90)
            tile = Image.new("RGB", (180, 230), color=(252, 252, 252))
            tile.paste(hybrid_tile, (0, 0))
            tile.paste(scale_tile, (0, 114))
            draw = ImageDraw.Draw(tile)
            draw.text((8, 208), f"cutoff = {cutoff}", fill=(25, 25, 25), font=FONT)
            tiles.append(tile)

        rows = [tiles[:4], tiles[4:]]
        sweep = _stack_rows(rows, padding=10, background=(246, 246, 246))
        sweep_path = RESULTS_DIR / f"{pair['name']}_cutoff_sweep.jpg"
        _save_pil(sweep, sweep_path)

        # Keep one compact comparison figure for the report instead of
        # embedding seven large sweep grids directly in the PDF.
        if pair["name"] in {"dog_cat", "custom_faces"}:
            representative_rows.append(
                [
                    _labeled_tile(
                        im_range(np.asarray(sweep).astype(np.float32) / 255.0),
                        pair["title"],
                        "cutoff sweep",
                        width=sweep.width,
                        image_height=sweep.height,
                    )
                ]
            )

    if representative_rows:
        compact = _stack_rows(representative_rows, padding=14)
        _save_pil(compact, RESULTS_DIR / "cutoff_sweep_compact.jpg")


def slow_reference_filter(image, filter_kernel):
    # Intentionally simple nested-loop reference used only for correctness
    # checks and speed comparisons against the final implementation.
    image = np.asarray(image)
    squeeze = image.ndim == 2
    if squeeze:
        image = image[:, :, None]

    pad_h = filter_kernel.shape[0] // 2
    pad_w = filter_kernel.shape[1] // 2
    padded = np.pad(
        image.astype(np.float32, copy=False),
        ((pad_h, pad_h), (pad_w, pad_w), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    filtered = np.zeros_like(image, dtype=np.float32)
    for row in range(image.shape[0]):
        for col in range(image.shape[1]):
            patch = padded[
                row : row + filter_kernel.shape[0],
                col : col + filter_kernel.shape[1],
                :,
            ]
            filtered[row, col] = np.sum(patch * filter_kernel[:, :, None], axis=(0, 1))
    if squeeze:
        return filtered[:, :, 0]
    return filtered


def run_filter_diagnostics():
    # Validate correctness on a few kernel shapes, then measure how much
    # faster the final filter is than the slow exact baseline.
    np.random.seed(7)
    cases = [
        (
            "Grayscale 5x7 kernel",
            np.random.rand(21, 23).astype(np.float32),
            np.random.randn(5, 7).astype(np.float32),
        ),
        (
            "RGB 7x5 kernel",
            np.random.rand(20, 24, 3).astype(np.float32),
            np.random.randn(7, 5).astype(np.float32),
        ),
        (
            "RGB 1x9 Gaussian",
            np.random.rand(18, 19, 3).astype(np.float32),
            gaussian_vector(9, 2.0).T.astype(np.float32),
        ),
        (
            "RGB 9x1 Gaussian",
            np.random.rand(18, 19, 3).astype(np.float32),
            gaussian_vector(9, 2.0).astype(np.float32),
        ),
    ]

    validation_rows = []
    for name, image, kernel in cases:
        fast = my_imfilter(image, kernel)
        slow = slow_reference_filter(image, kernel)
        max_abs_error = float(np.max(np.abs(fast - slow)))
        validation_rows.append(
            {
                "case": name,
                "kernel_shape": f"{kernel.shape[0]}x{kernel.shape[1]}",
                "max_abs_error": max_abs_error,
            }
        )

    benchmark_cases = [
        (
            "RGB 9x9 on 96x96",
            np.random.rand(96, 96, 3).astype(np.float32),
            gaussian_kernel(2.0),
        ),
        (
            "RGB 13x13 on 128x128",
            np.random.rand(128, 128, 3).astype(np.float32),
            gaussian_kernel(3.0),
        ),
    ]

    benchmark_rows = []
    for name, image, kernel in benchmark_cases:
        start = time.perf_counter()
        fast = my_imfilter(image, kernel)
        fast_time = time.perf_counter() - start

        start = time.perf_counter()
        slow = slow_reference_filter(image, kernel)
        slow_time = time.perf_counter() - start

        benchmark_rows.append(
            {
                "case": name,
                "fast_seconds": fast_time,
                "slow_seconds": slow_time,
                "speedup": slow_time / fast_time if fast_time > 0 else float("inf"),
                "max_abs_error": float(np.max(np.abs(fast - slow))),
            }
        )

    with (RESULTS_DIR / "filter_validation_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["case", "kernel_shape", "max_abs_error"]
        )
        writer.writeheader()
        writer.writerows(validation_rows)

    with (RESULTS_DIR / "filter_runtime_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case",
                "fast_seconds",
                "slow_seconds",
                "speedup",
                "max_abs_error",
            ],
        )
        writer.writeheader()
        writer.writerows(benchmark_rows)

    labels = [row["case"] for row in benchmark_rows]
    fast_values = [row["fast_seconds"] for row in benchmark_rows]
    slow_values = [row["slow_seconds"] for row in benchmark_rows]

    plt.figure(figsize=(8, 4))
    positions = np.arange(len(labels))
    width = 0.36
    plt.barh(positions - width / 2, slow_values, height=width, label="Slow reference")
    plt.barh(
        positions + width / 2, fast_values, height=width, label="Final implementation"
    )
    plt.yticks(positions, labels)
    plt.xlabel("Seconds")
    plt.title("Filtering runtime comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "filter_runtime_comparison.png", dpi=180)
    plt.close()

    return {
        "validation_rows": validation_rows,
        "benchmark_rows": benchmark_rows,
    }


def write_cutoff_summary(manifest):
    # Save the chosen cutoff and the short rationale for each pair so the
    # report can reference the selection in a structured way.
    with (RESULTS_DIR / "pair_cutoff_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair", "kind", "cutoff", "note"])
        writer.writeheader()
        for pair in manifest:
            writer.writerow(
                {
                    "pair": pair["title"],
                    "kind": pair["kind"],
                    "cutoff": pair["cutoff"],
                    "note": pair["note"],
                }
            )


def build_all():
    """Generate every derived image/table artifact needed by the submission."""
    ensure_directories()
    build_custom_assets()
    manifest = load_manifest()
    build_filtering_examples()
    build_pair_results(manifest)
    build_cutoff_sweeps(manifest)
    diagnostics = run_filter_diagnostics()
    write_cutoff_summary(manifest)
    return diagnostics


if __name__ == "__main__":
    build_all()
