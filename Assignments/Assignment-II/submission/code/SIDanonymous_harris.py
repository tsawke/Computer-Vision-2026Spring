from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, sobel

from utils import resize_image, rgb2gray


PYRAMID_SCALES = (1.00, 0.85, 0.72, 0.60)
HARRIS_K = 0.04
RESPONSE_FRACTION = 0.01
PRE_ANMS_KEEP = 5000
DEFAULT_MAX_POINTS = 1500
ANMS_ROBUSTNESS = 1.1


def _ensure_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = rgb2gray(image)
    return image.astype(np.float32)


def _compute_harris_response(image: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    grad_x = sobel(image, axis=1, mode="reflect") / 8.0
    grad_y = sobel(image, axis=0, mode="reflect") / 8.0

    moment_xx = gaussian_filter(grad_x * grad_x, sigma=sigma, mode="reflect")
    moment_yy = gaussian_filter(grad_y * grad_y, sigma=sigma, mode="reflect")
    moment_xy = gaussian_filter(grad_x * grad_y, sigma=sigma, mode="reflect")

    det = moment_xx * moment_yy - moment_xy * moment_xy
    trace = moment_xx + moment_yy
    response = det - HARRIS_K * (trace ** 2)
    response[response < 0.0] = 0.0
    return response


def _collect_scale_candidates(
    image: np.ndarray,
    feature_width: int,
    pyramid_scale: float,
    response_floor_fraction: float,
    max_candidates: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scaled_image = resize_image(image, pyramid_scale)
    scaled_image = _ensure_grayscale(scaled_image)
    response = _compute_harris_response(scaled_image)

    border = int(np.ceil(feature_width))
    response[:border, :] = 0.0
    response[-border:, :] = 0.0
    response[:, :border] = 0.0
    response[:, -border:] = 0.0

    max_response = float(response.max())
    if max_response <= 0.0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty, empty

    local_maxima = response == maximum_filter(response, size=3, mode="reflect")
    candidate_mask = local_maxima & (response >= response_floor_fraction * max_response)
    ys, xs = np.nonzero(candidate_mask)
    if xs.size == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty, empty

    strengths = response[ys, xs].astype(np.float32)
    order = np.argsort(-strengths)
    if order.size > max_candidates:
        order = order[:max_candidates]

    xs = xs[order].astype(np.float32) / pyramid_scale
    ys = ys[order].astype(np.float32) / pyramid_scale
    strengths = strengths[order]
    scales = np.full(order.size, 1.0 / pyramid_scale, dtype=np.float32)
    return xs, ys, strengths, scales


def adaptive_non_maximal_suppression(
    x: np.ndarray,
    y: np.ndarray,
    responses: np.ndarray,
    scales: np.ndarray,
    max_points: int = DEFAULT_MAX_POINTS,
    robustness: float = ANMS_ROBUSTNESS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if x.size == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty, empty

    order = np.argsort(-responses)
    x_sorted = x[order]
    y_sorted = y[order]
    responses_sorted = responses[order]
    scales_sorted = scales[order]

    radii = np.full(x_sorted.shape[0], np.inf, dtype=np.float32)
    for idx in range(1, x_sorted.shape[0]):
        stronger_mask = responses_sorted[:idx] > responses_sorted[idx] * robustness
        if not np.any(stronger_mask):
            continue
        dx = x_sorted[idx] - x_sorted[:idx][stronger_mask]
        dy = y_sorted[idx] - y_sorted[:idx][stronger_mask]
        radii[idx] = np.min(dx * dx + dy * dy)

    rank = np.lexsort((-responses_sorted, -radii))
    if rank.size > max_points:
        rank = rank[:max_points]

    return (
        x_sorted[rank].astype(np.float32),
        y_sorted[rank].astype(np.float32),
        responses_sorted[rank].astype(np.float32),
        scales_sorted[rank].astype(np.float32),
    )


def get_interest_points(
    image: np.ndarray,
    feature_width: int,
    enable_anms: bool = True,
    max_points: int = DEFAULT_MAX_POINTS,
    pyramid_scales: tuple[float, ...] = PYRAMID_SCALES,
):
    """
    Multi-scale Harris detector with optional adaptive non-maximal suppression.
    """
    image = _ensure_grayscale(image)
    all_x = []
    all_y = []
    all_confidences = []
    all_scales = []

    for pyramid_scale in pyramid_scales:
        scale_x, scale_y, scale_conf, scale_scales = _collect_scale_candidates(
            image=image,
            feature_width=feature_width,
            pyramid_scale=float(pyramid_scale),
            response_floor_fraction=RESPONSE_FRACTION,
            max_candidates=PRE_ANMS_KEEP,
        )
        if scale_x.size == 0:
            continue
        all_x.append(scale_x)
        all_y.append(scale_y)
        all_confidences.append(scale_conf)
        all_scales.append(scale_scales)

    if not all_x:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty, empty, empty

    x = np.concatenate(all_x)
    y = np.concatenate(all_y)
    confidences = np.concatenate(all_confidences)
    scales = np.concatenate(all_scales)

    if enable_anms:
        x, y, confidences, scales = adaptive_non_maximal_suppression(
            x,
            y,
            confidences,
            scales,
            max_points=max_points,
            robustness=ANMS_ROBUSTNESS,
        )
    else:
        order = np.argsort(-confidences)
        if order.size > max_points:
            order = order[:max_points]
        x = x[order].astype(np.float32)
        y = y[order].astype(np.float32)
        confidences = confidences[order].astype(np.float32)
        scales = scales[order].astype(np.float32)

    orientations = np.zeros_like(x, dtype=np.float32)
    return x, y, confidences, scales, orientations

