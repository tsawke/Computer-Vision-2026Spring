from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw


def im2single(im: np.ndarray) -> np.ndarray:
    return im.astype(np.float32) / 255.0


def single2im(im: np.ndarray) -> np.ndarray:
    clipped = np.clip(im, 0.0, 1.0)
    return (clipped * 255.0).round().astype(np.uint8)


def rgb2gray(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    return np.dot(rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.float32)


def load_image(path: str | Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return im2single(np.asarray(image))


def save_image(path: str | Path, im: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(single2im(im)).save(path)


def resize_image(image: np.ndarray, scale_factor: float) -> np.ndarray:
    if scale_factor == 1.0:
        return image.copy()
    pil_image = Image.fromarray(single2im(image))
    width = max(1, int(round(pil_image.width * scale_factor)))
    height = max(1, int(round(pil_image.height * scale_factor)))
    resized = pil_image.resize((width, height), resample=Image.Resampling.BILINEAR)
    return im2single(np.asarray(resized))


def hstack_images(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    height = max(img_a.shape[0], img_b.shape[0])
    width = img_a.shape[1] + img_b.shape[1]
    canvas = np.zeros((height, width, 3), dtype=img_a.dtype)
    canvas[: img_a.shape[0], : img_a.shape[1], :] = img_a
    canvas[: img_b.shape[0], img_a.shape[1] :, :] = img_b
    return canvas


def _to_drawable(image: np.ndarray) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    pil_image = Image.fromarray(single2im(image))
    return pil_image, ImageDraw.Draw(pil_image)


def _from_drawable(pil_image: Image.Image) -> np.ndarray:
    return im2single(np.asarray(pil_image))


def _draw_circle(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    center_y: float,
    radius: float,
    fill: tuple[int, int, int] | None = None,
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    bounds = [
        center_x - radius,
        center_y - radius,
        center_x + radius,
        center_y + radius,
    ]
    draw.ellipse(bounds, fill=fill, outline=outline, width=width)


def _color_to_uint8(color: Iterable[float]) -> tuple[int, int, int]:
    array = np.asarray(list(color), dtype=np.float32)
    return tuple(int(np.clip(channel, 0.0, 1.0) * 255.0) for channel in array[:3])


def show_interest_points(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    pil_image, draw = _to_drawable(img)
    rng = np.random.default_rng(0)
    for px, py in zip(x.astype(int), y.astype(int)):
        color = _color_to_uint8(rng.random(3))
        _draw_circle(draw, float(px), float(py), radius=5, fill=color, outline=(0, 255, 0), width=1)
    return _from_drawable(pil_image)


def show_correspondence_circles(
    img_a: np.ndarray,
    img_b: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
) -> np.ndarray:
    combined = hstack_images(img_a, img_b)
    pil_image, draw = _to_drawable(combined)
    shift_x = img_a.shape[1]
    rng = np.random.default_rng(1)
    for px1, py1, px2, py2 in zip(x1.astype(int), y1.astype(int), x2.astype(int), y2.astype(int)):
        color = _color_to_uint8(rng.random(3))
        _draw_circle(draw, float(px1), float(py1), radius=6, fill=color, outline=(0, 255, 0), width=2)
        _draw_circle(draw, float(px2 + shift_x), float(py2), radius=6, fill=color, outline=(0, 255, 0), width=2)
    return _from_drawable(pil_image)


def show_correspondence_lines(
    img_a: np.ndarray,
    img_b: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    line_colors: np.ndarray | None = None,
) -> np.ndarray:
    combined = hstack_images(img_a, img_b)
    pil_image, draw = _to_drawable(combined)
    shift_x = img_a.shape[1]
    rng = np.random.default_rng(2)
    dot_colors = rng.random((len(x1), 3))
    if line_colors is None:
        line_colors = dot_colors

    for px1, py1, px2, py2, dot_color, line_color in zip(
        x1.astype(int),
        y1.astype(int),
        x2.astype(int),
        y2.astype(int),
        dot_colors,
        line_colors,
    ):
        dot_rgb = _color_to_uint8(dot_color)
        line_rgb = _color_to_uint8(line_color)
        _draw_circle(draw, float(px1), float(py1), radius=3, fill=dot_rgb, outline=None)
        _draw_circle(draw, float(px2 + shift_x), float(py2), radius=3, fill=dot_rgb, outline=None)
        draw.line([(float(px1), float(py1)), (float(px2 + shift_x), float(py2))], fill=line_rgb, width=2)

    return _from_drawable(pil_image)


def show_ground_truth_corr(img_a, img_b, corr_file, show_lines=True):
    img_a = load_image(img_a)
    img_b = load_image(img_b)
    with open(corr_file, "rb") as handle:
        data = pickle.load(handle, encoding="latin1")

    x1 = np.asarray(data["x1"]).reshape(-1)
    y1 = np.asarray(data["y1"]).reshape(-1)
    x2 = np.asarray(data["x2"]).reshape(-1)
    y2 = np.asarray(data["y2"]).reshape(-1)

    if show_lines:
        return show_correspondence_lines(img_a, img_b, x1, y1, x2, y2)
    return show_correspondence_circles(img_a, img_b, x1, y1, x2, y2)
