from __future__ import annotations

import numpy as np
from scipy.ndimage import sobel

from utils import rgb2gray


NUM_CELLS = 4
NUM_ORIENTATION_BINS = 8
ORIENTATION_HISTOGRAM_BINS = 36


def _ensure_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = rgb2gray(image)
    return image.astype(np.float32)


def _compute_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    grad_x = sobel(image, axis=1, mode="reflect") / 8.0
    grad_y = sobel(image, axis=0, mode="reflect") / 8.0
    return grad_x.astype(np.float32), grad_y.astype(np.float32)


def _bilinear_sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    x0 = np.clip(x0, 0, image.shape[1] - 1)
    y0 = np.clip(y0, 0, image.shape[0] - 1)
    x1 = np.clip(x1, 0, image.shape[1] - 1)
    y1 = np.clip(y1, 0, image.shape[0] - 1)

    wx = xs - np.floor(xs)
    wy = ys - np.floor(ys)

    top = (1.0 - wx) * image[y0, x0] + wx * image[y0, x1]
    bottom = (1.0 - wx) * image[y1, x0] + wx * image[y1, x1]
    return (1.0 - wy) * top + wy * bottom


def descriptor_support_radius(feature_width: int, scale: float) -> float:
    half_extent = np.sqrt(2.0) * (feature_width / 2.0 + 1.0) * scale
    orientation_extent = 3.0 * max(1.5 * scale, 1.0)
    return float(max(half_extent, orientation_extent) + 1.5)


def _is_valid_keypoint(
    image_shape: tuple[int, int],
    x: float,
    y: float,
    feature_width: int,
    scale: float,
) -> bool:
    radius = descriptor_support_radius(feature_width, scale)
    height, width = image_shape
    return (
        x >= radius
        and y >= radius
        and x <= (width - 1 - radius)
        and y <= (height - 1 - radius)
    )


def filter_keypoints_by_support(
    image_shape: tuple[int, int],
    x: np.ndarray,
    y: np.ndarray,
    feature_width: int,
    scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scales = np.ones_like(x, dtype=np.float32) if scales is None else np.asarray(scales, dtype=np.float32)
    valid_mask = np.asarray(
        [_is_valid_keypoint(image_shape, float(px), float(py), feature_width, float(scale)) for px, py, scale in zip(x, y, scales)],
        dtype=bool,
    )
    return x[valid_mask], y[valid_mask], scales[valid_mask], valid_mask


def _dominant_orientation(grad_x: np.ndarray, grad_y: np.ndarray, x: float, y: float, scale: float) -> float:
    sigma = max(1.5 * scale, 1.0)
    radius = int(np.ceil(3.0 * sigma))
    grid_x, grid_y = np.meshgrid(np.arange(-radius, radius + 1), np.arange(-radius, radius + 1))
    sample_x = x + grid_x
    sample_y = y + grid_y

    gx = _bilinear_sample(grad_x, sample_x, sample_y)
    gy = _bilinear_sample(grad_y, sample_x, sample_y)
    magnitude = np.hypot(gx, gy)
    orientation = (np.arctan2(gy, gx) + 2.0 * np.pi) % (2.0 * np.pi)
    weights = np.exp(-(grid_x ** 2 + grid_y ** 2) / (2.0 * sigma * sigma))

    bin_position = orientation * (ORIENTATION_HISTOGRAM_BINS / (2.0 * np.pi))
    lower = np.floor(bin_position).astype(np.int32) % ORIENTATION_HISTOGRAM_BINS
    upper = (lower + 1) % ORIENTATION_HISTOGRAM_BINS
    upper_weight = bin_position - np.floor(bin_position)
    lower_weight = 1.0 - upper_weight

    histogram = np.zeros(ORIENTATION_HISTOGRAM_BINS, dtype=np.float32)
    np.add.at(histogram, lower.ravel(), (magnitude * weights * lower_weight).ravel())
    np.add.at(histogram, upper.ravel(), (magnitude * weights * upper_weight).ravel())

    peak_index = int(np.argmax(histogram))
    return float((peak_index + 0.5) * (2.0 * np.pi / ORIENTATION_HISTOGRAM_BINS))


def _normalize_descriptor(descriptor: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(descriptor)
    if norm > 1e-12:
        descriptor = descriptor / norm
    descriptor = np.clip(descriptor, 0.0, 0.2)
    norm = np.linalg.norm(descriptor)
    if norm > 1e-12:
        descriptor = descriptor / norm
    descriptor = np.sqrt(np.clip(descriptor, 0.0, None))
    norm = np.linalg.norm(descriptor)
    if norm > 1e-12:
        descriptor = descriptor / norm
    return descriptor.astype(np.float32)


def _patch_descriptor(
    image: np.ndarray,
    x: float,
    y: float,
    feature_width: int,
    scale: float,
) -> np.ndarray:
    sample_coords = np.arange(feature_width, dtype=np.float32) - feature_width / 2.0 + 0.5
    grid_x, grid_y = np.meshgrid(sample_coords, sample_coords)
    sample_x = x + grid_x * scale
    sample_y = y + grid_y * scale
    patch = _bilinear_sample(image, sample_x, sample_y).astype(np.float32)
    patch = patch - float(np.mean(patch))
    norm = np.linalg.norm(patch.ravel())
    if norm > 1e-12:
        patch = patch / norm
    return patch.reshape(-1).astype(np.float32)


def _sift_descriptor(
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    x: float,
    y: float,
    feature_width: int,
    scale: float,
    orientation: float,
) -> np.ndarray:
    sample_coords = np.arange(feature_width, dtype=np.float32) - feature_width / 2.0 + 0.5
    grid_x, grid_y = np.meshgrid(sample_coords, sample_coords)
    cos_theta = np.cos(orientation)
    sin_theta = np.sin(orientation)

    rotated_x = (cos_theta * grid_x - sin_theta * grid_y) * scale
    rotated_y = (sin_theta * grid_x + cos_theta * grid_y) * scale
    sample_x = x + rotated_x
    sample_y = y + rotated_y

    gx = _bilinear_sample(grad_x, sample_x, sample_y)
    gy = _bilinear_sample(grad_y, sample_x, sample_y)
    magnitude = np.hypot(gx, gy)
    local_orientation = (np.arctan2(gy, gx) - orientation) % (2.0 * np.pi)
    gaussian_sigma = 0.5 * feature_width * scale
    gaussian_weights = np.exp(-(rotated_x ** 2 + rotated_y ** 2) / (2.0 * gaussian_sigma * gaussian_sigma))
    weighted_magnitude = magnitude * gaussian_weights

    descriptor = np.zeros((NUM_CELLS, NUM_CELLS, NUM_ORIENTATION_BINS), dtype=np.float32)
    cell_width = feature_width / NUM_CELLS
    spatial_x = (grid_x + feature_width / 2.0 - 0.5) / cell_width
    spatial_y = (grid_y + feature_width / 2.0 - 0.5) / cell_width
    orientation_bins = local_orientation * (NUM_ORIENTATION_BINS / (2.0 * np.pi))

    flat_x = spatial_x.ravel()
    flat_y = spatial_y.ravel()
    flat_orientation = orientation_bins.ravel()
    flat_magnitude = weighted_magnitude.ravel()

    for sample_idx in range(flat_magnitude.size):
        mag = float(flat_magnitude[sample_idx])
        if mag <= 0.0:
            continue

        bx = float(flat_x[sample_idx])
        by = float(flat_y[sample_idx])
        bo = float(flat_orientation[sample_idx])

        x0 = int(np.floor(bx))
        y0 = int(np.floor(by))
        o0 = int(np.floor(bo)) % NUM_ORIENTATION_BINS
        x_weight = bx - np.floor(bx)
        y_weight = by - np.floor(by)
        o_weight = bo - np.floor(bo)

        for dx, wx in ((0, 1.0 - x_weight), (1, x_weight)):
            cx = x0 + dx
            if not (0 <= cx < NUM_CELLS):
                continue
            for dy, wy in ((0, 1.0 - y_weight), (1, y_weight)):
                cy = y0 + dy
                if not (0 <= cy < NUM_CELLS):
                    continue
                descriptor[cy, cx, o0] += mag * wx * wy * (1.0 - o_weight)
                descriptor[cy, cx, (o0 + 1) % NUM_ORIENTATION_BINS] += mag * wx * wy * o_weight

    return _normalize_descriptor(descriptor.reshape(-1))


def describe_keypoints(
    image: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    feature_width: int,
    scales: np.ndarray | None = None,
    descriptor_mode: str = "sift",
    align_orientation: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    image = _ensure_grayscale(image)
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    x, y, scales, _ = filter_keypoints_by_support(image.shape, x, y, feature_width, scales)

    if x.size == 0:
        empty = np.empty(0, dtype=np.float32)
        feature_dim = feature_width * feature_width if descriptor_mode == "patch" else NUM_CELLS * NUM_CELLS * NUM_ORIENTATION_BINS
        return empty, empty, empty, empty, np.empty((0, feature_dim), dtype=np.float32)

    grad_x, grad_y = _compute_gradients(image)

    orientations = np.zeros(x.shape[0], dtype=np.float32)
    descriptors = []
    for idx, (px, py, scale) in enumerate(zip(x, y, scales)):
        if descriptor_mode == "patch":
            descriptor = _patch_descriptor(image, float(px), float(py), feature_width, float(scale))
            orientations[idx] = 0.0
        else:
            dominant_orientation = (
                _dominant_orientation(grad_x, grad_y, float(px), float(py), float(scale))
                if align_orientation
                else 0.0
            )
            orientations[idx] = dominant_orientation
            descriptor = _sift_descriptor(
                grad_x=grad_x,
                grad_y=grad_y,
                x=float(px),
                y=float(py),
                feature_width=feature_width,
                scale=float(scale),
                orientation=dominant_orientation,
            )
        descriptors.append(descriptor)

    return (
        x.astype(np.float32),
        y.astype(np.float32),
        scales.astype(np.float32),
        orientations.astype(np.float32),
        np.vstack(descriptors).astype(np.float32),
    )


def get_features(
    image: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    feature_width: int,
    scales: np.ndarray | None = None,
    descriptor_mode: str = "sift",
    align_orientation: bool = False,
) -> np.ndarray:
    _, _, _, _, features = describe_keypoints(
        image=image,
        x=x,
        y=y,
        feature_width=feature_width,
        scales=scales,
        descriptor_mode=descriptor_mode,
        align_orientation=align_orientation,
    )
    return features
