from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from utils import show_correspondence_lines


def load_correspondence_file(corr_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    corr_path = Path(corr_path)
    if corr_path.suffix.lower() == ".pkl":
        with open(corr_path, "rb") as handle:
            data = pickle.load(handle, encoding="latin1")
    elif corr_path.suffix.lower() == ".mat":
        data = loadmat(corr_path)
    else:
        raise ValueError(f"Unsupported correspondence file type: {corr_path.suffix}")

    x1 = np.asarray(data["x1"]).reshape(-1)
    y1 = np.asarray(data["y1"]).reshape(-1)
    x2 = np.asarray(data["x2"]).reshape(-1)
    y2 = np.asarray(data["y2"]).reshape(-1)
    return x1, y1, x2, y2


def evaluate_correspondence(
    img_a: np.ndarray,
    img_b: np.ndarray,
    corr_path: str | Path,
    scale_factor: float,
    x1_est: np.ndarray,
    y1_est: np.ndarray,
    x2_est: np.ndarray,
    y2_est: np.ndarray,
    confidences: np.ndarray | None = None,
    num_req_matches: int = 100,
    verbose: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    if confidences is None or len(confidences) == 0:
        confidences = np.ones(len(x1_est), dtype=np.float32)

    x1_est = np.asarray(x1_est).reshape(-1) / scale_factor
    y1_est = np.asarray(y1_est).reshape(-1) / scale_factor
    x2_est = np.asarray(x2_est).reshape(-1) / scale_factor
    y2_est = np.asarray(y2_est).reshape(-1) / scale_factor
    confidences = np.asarray(confidences).reshape(-1)

    x1_gt, y1_gt, x2_gt, y2_gt = load_correspondence_file(corr_path)

    num_matches = x1_est.shape[0]
    good_matches = np.zeros(num_matches, dtype=bool)
    matched = np.zeros(len(x1_gt), dtype=bool)

    for index in np.argsort(-confidences):
        estimated_offset = np.asarray([x1_est[index] - x2_est[index], y1_est[index] - y2_est[index]])
        dists = np.linalg.norm(np.vstack((x1_est[index] - x1_gt, y1_est[index] - y1_gt)), axis=0)
        ordered = np.argsort(dists)

        selected_gt = None
        for gt_index in ordered:
            if not matched[gt_index]:
                selected_gt = gt_index
                break

        if selected_gt is None:
            continue

        gt_offset = np.asarray([x1_gt[selected_gt] - x2_gt[selected_gt], y1_gt[selected_gt] - y2_gt[selected_gt]])
        offset_dist = np.linalg.norm(estimated_offset - gt_offset)

        if dists[selected_gt] < 150.0 and offset_dist < 25.0:
            good_matches[index] = True
            matched[selected_gt] = True

    accuracy = float(np.mean(good_matches)) if num_matches > 0 else 0.0
    accuracy *= min(num_matches, num_req_matches) / float(num_req_matches)

    if verbose:
        print(f"You found {num_matches}/{num_req_matches} required matches")
        print(f"Accuracy = {accuracy:.6f}")

    green = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    red = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    line_colors = np.asarray([green if matched_flag else red for matched_flag in good_matches], dtype=np.float32)

    overlay = show_correspondence_lines(
        img_a,
        img_b,
        x1_est * scale_factor,
        y1_est * scale_factor,
        x2_est * scale_factor,
        y2_est * scale_factor,
        line_colors=line_colors,
    )
    return accuracy, overlay, good_matches
