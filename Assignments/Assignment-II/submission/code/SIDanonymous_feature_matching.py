from __future__ import annotations

import numpy as np


RATIO_THRESHOLD = 0.80
RANSAC_MAX_CANDIDATES = 300
RANSAC_ITERATIONS = 2000
RANSAC_THRESHOLD = 12.0
MIN_RANSAC_INLIERS = 20
MIN_VERIFIED_MATCHES = 100
MATCH_DIVERSITY_RADIUS = 10.0


def _topk_nearest_neighbors(
    features_a: np.ndarray,
    features_b: np.ndarray,
    topk: int = 2,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    if features_b.shape[0] < topk:
        raise ValueError("features_b must contain at least topk descriptors")

    features_a = np.asarray(features_a, dtype=np.float32)
    features_b = np.asarray(features_b, dtype=np.float32)
    b_norm = np.sum(features_b * features_b, axis=1)[np.newaxis, :]

    all_indices = np.empty((features_a.shape[0], topk), dtype=np.int32)
    all_distances = np.empty((features_a.shape[0], topk), dtype=np.float32)

    for start in range(0, features_a.shape[0], chunk_size):
        end = min(start + chunk_size, features_a.shape[0])
        chunk = features_a[start:end]
        distances = np.sum(chunk * chunk, axis=1, keepdims=True) + b_norm - 2.0 * chunk @ features_b.T
        distances = np.maximum(distances, 0.0)

        nearest = np.argpartition(distances, kth=np.arange(topk), axis=1)[:, :topk]
        nearest_distances = np.take_along_axis(distances, nearest, axis=1)
        order = np.argsort(nearest_distances, axis=1)
        nearest = np.take_along_axis(nearest, order, axis=1)
        nearest_distances = np.take_along_axis(nearest_distances, order, axis=1)

        all_indices[start:end] = nearest
        all_distances[start:end] = np.sqrt(nearest_distances, dtype=np.float32)

    return all_indices, all_distances


def _ratio_candidates(
    features_a: np.ndarray,
    features_b: np.ndarray,
    ratio_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if features_a.shape[0] == 0 or features_b.shape[0] < 2:
        empty_matches = np.empty((0, 2), dtype=np.int32)
        empty_scores = np.empty(0, dtype=np.float32)
        return empty_matches, empty_scores, empty_scores, empty_scores

    neighbor_indices, neighbor_distances = _topk_nearest_neighbors(features_a, features_b, topk=2)
    best_distances = neighbor_distances[:, 0]
    second_best = np.maximum(neighbor_distances[:, 1], 1e-12)
    ratios = best_distances / second_best
    keep_mask = ratios < ratio_threshold

    source_indices = np.nonzero(keep_mask)[0].astype(np.int32)
    target_indices = neighbor_indices[keep_mask, 0].astype(np.int32)
    matches = np.column_stack((source_indices, target_indices)).astype(np.int32)
    distances = best_distances[keep_mask].astype(np.float32)
    ratios = ratios[keep_mask].astype(np.float32)

    order = np.lexsort((distances, ratios))
    return matches[order], ratios[order], distances[order], neighbor_indices


def _mutual_consistency_matches(
    features1: np.ndarray,
    features2: np.ndarray,
    ratio_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward_matches, forward_ratios, forward_distances, _ = _ratio_candidates(features1, features2, ratio_threshold)
    reverse_matches, _, _, _ = _ratio_candidates(features2, features1, ratio_threshold)

    reverse_best = np.full(features2.shape[0], -1, dtype=np.int32)
    for match in reverse_matches:
        reverse_best[match[0]] = match[1]

    mutual_mask = reverse_best[forward_matches[:, 1]] == forward_matches[:, 0] if forward_matches.size else np.empty(0, dtype=bool)
    return forward_matches[mutual_mask], forward_ratios[mutual_mask], forward_distances[mutual_mask]


def _fit_affine(src_points: np.ndarray, dst_points: np.ndarray) -> np.ndarray | None:
    if src_points.shape[0] < 3:
        return None

    system = np.zeros((src_points.shape[0] * 2, 6), dtype=np.float32)
    target = np.zeros(src_points.shape[0] * 2, dtype=np.float32)
    system[0::2, 0] = src_points[:, 0]
    system[0::2, 1] = src_points[:, 1]
    system[0::2, 2] = 1.0
    system[1::2, 3] = src_points[:, 0]
    system[1::2, 4] = src_points[:, 1]
    system[1::2, 5] = 1.0
    target[0::2] = dst_points[:, 0]
    target[1::2] = dst_points[:, 1]

    try:
        params, _, rank, _ = np.linalg.lstsq(system, target, rcond=None)
    except np.linalg.LinAlgError:
        return None

    if rank < 6:
        return None
    return params.astype(np.float32)


def _apply_affine(params: np.ndarray, src_points: np.ndarray) -> np.ndarray:
    matrix = np.asarray(
        [[params[0], params[1], params[2]], [params[3], params[4], params[5]]],
        dtype=np.float32,
    )
    homogeneous = np.column_stack((src_points, np.ones(src_points.shape[0], dtype=np.float32)))
    return homogeneous @ matrix.T


def _geometric_verification(
    matches: np.ndarray,
    ratios: np.ndarray,
    distances: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    max_candidates: int = RANSAC_MAX_CANDIDATES,
    iterations: int = RANSAC_ITERATIONS,
    threshold: float = RANSAC_THRESHOLD,
    min_verified_matches: int = MIN_VERIFIED_MATCHES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    if matches.shape[0] < 3:
        return matches, ratios, distances, {
            "used_geometric_verification": False,
            "best_inlier_count": 0,
            "verified_match_count": matches.shape[0],
            "mutual_match_count": matches.shape[0],
            "verified_inlier_ratio": 0.0,
        }

    rng = np.random.default_rng(42)
    candidate_count = min(matches.shape[0], max_candidates)
    candidate_matches = matches[:candidate_count]
    candidate_points1 = np.column_stack((x1[candidate_matches[:, 0]], y1[candidate_matches[:, 0]])).astype(np.float32)
    candidate_points2 = np.column_stack((x2[candidate_matches[:, 1]], y2[candidate_matches[:, 1]])).astype(np.float32)

    best_inliers = np.empty(0, dtype=np.int32)
    best_error = np.inf

    for _ in range(iterations):
        try:
            sample_indices = rng.choice(candidate_count, size=3, replace=False)
        except ValueError:
            break
        params = _fit_affine(candidate_points1[sample_indices], candidate_points2[sample_indices])
        if params is None:
            continue

        projected = _apply_affine(params, candidate_points1)
        errors = np.linalg.norm(projected - candidate_points2, axis=1)
        inliers = np.nonzero(errors < threshold)[0]
        if inliers.size < 3:
            continue

        refined = _fit_affine(candidate_points1[inliers], candidate_points2[inliers])
        if refined is None:
            continue

        projected = _apply_affine(refined, candidate_points1)
        errors = np.linalg.norm(projected - candidate_points2, axis=1)
        inliers = np.nonzero(errors < threshold)[0]
        mean_error = float(errors[inliers].mean()) if inliers.size else np.inf

        if inliers.size > best_inliers.size or (inliers.size == best_inliers.size and mean_error < best_error):
            best_inliers = inliers
            best_error = mean_error

    if best_inliers.size < MIN_RANSAC_INLIERS:
        return matches, ratios, distances, {
            "used_geometric_verification": False,
            "best_inlier_count": int(best_inliers.size),
            "verified_match_count": matches.shape[0],
            "mutual_match_count": matches.shape[0],
            "verified_inlier_ratio": 0.0,
        }

    verified_matches = candidate_matches[best_inliers]
    verified_ratios = ratios[:candidate_count][best_inliers]
    verified_distances = distances[:candidate_count][best_inliers]

    if verified_matches.shape[0] < min_verified_matches:
        return matches, ratios, distances, {
            "used_geometric_verification": False,
            "best_inlier_count": int(best_inliers.size),
            "verified_match_count": matches.shape[0],
            "mutual_match_count": matches.shape[0],
            "verified_inlier_ratio": float(best_inliers.size) / float(max(candidate_count, 1)),
        }

    order = np.lexsort((verified_distances, verified_ratios))
    verified_matches = verified_matches[order]
    verified_ratios = verified_ratios[order]
    verified_distances = verified_distances[order]
    return verified_matches, verified_ratios, verified_distances, {
        "used_geometric_verification": True,
        "best_inlier_count": int(best_inliers.size),
        "verified_match_count": int(verified_matches.shape[0]),
        "mutual_match_count": int(matches.shape[0]),
        "verified_inlier_ratio": float(best_inliers.size) / float(max(candidate_count, 1)),
    }


def _confidence_from_order(
    ratios: np.ndarray,
    distances: np.ndarray,
    verified: bool,
) -> np.ndarray:
    if ratios.size == 0:
        return np.empty(0, dtype=np.float32)

    distance_scale = max(float(distances.max()), 1e-6)
    base_score = (1.0 - ratios) - 0.01 * (distances / distance_scale)
    rank_score = np.arange(ratios.size, 0, -1, dtype=np.float32)
    confidence = rank_score + 1e-3 * base_score + (1.0 if verified else 0.0)
    return confidence.astype(np.float32)


def _rerank_matches_for_coverage(
    matches: np.ndarray,
    ratios: np.ndarray,
    distances: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    radius: float = MATCH_DIVERSITY_RADIUS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if matches.shape[0] <= 1 or radius <= 0.0:
        return matches, ratios, distances

    base_order = np.lexsort((distances, ratios))
    source_points = np.column_stack((x1[matches[:, 0]], y1[matches[:, 0]])).astype(np.float32)
    radius_sq = float(radius * radius)

    selected: list[int] = []
    selected_mask = np.zeros(matches.shape[0], dtype=bool)
    for candidate_index in base_order:
        if not selected:
            selected.append(int(candidate_index))
            selected_mask[candidate_index] = True
            continue

        candidate_point = source_points[candidate_index]
        chosen_points = source_points[np.asarray(selected, dtype=np.int32)]
        deltas = chosen_points - candidate_point
        min_distance_sq = np.min(np.sum(deltas * deltas, axis=1))
        if min_distance_sq >= radius_sq:
            selected.append(int(candidate_index))
            selected_mask[candidate_index] = True

    if selected_mask.all():
        final_order = base_order
    else:
        remaining = base_order[~selected_mask[base_order]]
        final_order = np.concatenate((np.asarray(selected, dtype=np.int32), remaining))

    return matches[final_order], ratios[final_order], distances[final_order]


def match_features_detailed(
    features1: np.ndarray,
    features2: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    ratio_threshold: float = RATIO_THRESHOLD,
    enable_geometric_verification: bool = True,
    min_verified_matches: int = MIN_VERIFIED_MATCHES,
) -> dict:
    features1 = np.asarray(features1, dtype=np.float32)
    features2 = np.asarray(features2, dtype=np.float32)
    x1 = np.asarray(x1, dtype=np.float32).reshape(-1)
    y1 = np.asarray(y1, dtype=np.float32).reshape(-1)
    x2 = np.asarray(x2, dtype=np.float32).reshape(-1)
    y2 = np.asarray(y2, dtype=np.float32).reshape(-1)

    if features1.shape[0] == 0 or features2.shape[0] < 2:
        empty_matches = np.empty((0, 2), dtype=np.int32)
        empty_confidences = np.empty(0, dtype=np.float32)
        return {
            "matches": empty_matches,
            "confidences": empty_confidences,
            "ratios": empty_confidences,
            "distances": empty_confidences,
            "used_geometric_verification": False,
            "best_inlier_count": 0,
            "verified_match_count": 0,
            "mutual_match_count": 0,
            "verified_inlier_ratio": 0.0,
        }

    mutual_matches, mutual_ratios, mutual_distances = _mutual_consistency_matches(features1, features2, ratio_threshold)
    if mutual_matches.shape[0] == 0:
        empty_confidences = np.empty(0, dtype=np.float32)
        return {
            "matches": mutual_matches,
            "confidences": empty_confidences,
            "ratios": mutual_ratios,
            "distances": mutual_distances,
            "used_geometric_verification": False,
            "best_inlier_count": 0,
            "verified_match_count": 0,
            "mutual_match_count": 0,
            "verified_inlier_ratio": 0.0,
        }

    if enable_geometric_verification:
        final_matches, final_ratios, final_distances, stats = _geometric_verification(
            matches=mutual_matches,
            ratios=mutual_ratios,
            distances=mutual_distances,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            min_verified_matches=min_verified_matches,
        )
    else:
        final_matches, final_ratios, final_distances = mutual_matches, mutual_ratios, mutual_distances
        stats = {
            "used_geometric_verification": False,
            "best_inlier_count": 0,
            "verified_match_count": int(mutual_matches.shape[0]),
            "mutual_match_count": int(mutual_matches.shape[0]),
            "verified_inlier_ratio": 0.0,
        }

    final_matches, final_ratios, final_distances = _rerank_matches_for_coverage(
        matches=final_matches,
        ratios=final_ratios,
        distances=final_distances,
        x1=x1,
        y1=y1,
    )
    confidences = _confidence_from_order(final_ratios, final_distances, verified=stats["used_geometric_verification"])
    return {
        "matches": final_matches.astype(np.int32),
        "confidences": confidences.astype(np.float32),
        "ratios": final_ratios.astype(np.float32),
        "distances": final_distances.astype(np.float32),
        **stats,
    }


def match_features(features1, features2, x1, y1, x2, y2):
    result = match_features_detailed(features1, features2, x1, y1, x2, y2)
    return result["matches"], result["confidences"]
