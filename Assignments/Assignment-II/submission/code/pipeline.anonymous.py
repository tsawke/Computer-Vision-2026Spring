from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from evaluation import evaluate_correspondence
from path_utils import resolve_data_root, resolve_eval_file, resolve_results_root, resolve_scene_dir
from utils import (
    load_image,
    resize_image,
    rgb2gray,
    save_image,
    show_correspondence_circles,
    show_correspondence_lines,
    show_interest_points,
)
from SIDanonymous_feature_matching import match_features_detailed
from SIDanonymous_harris import get_interest_points
from SIDanonymous_sift import describe_keypoints


DEFAULT_FEATURE_WIDTH = 16
DEFAULT_SCALE_FACTOR = 0.5
DEFAULT_RATIO_THRESHOLD = 0.80
DEFAULT_MIN_VERIFIED_MATCHES = 100
SWEEP_SCALE_FACTOR = 0.18
SWEEP_KEYPOINT_LIMIT = 200
SWEEP_REFINEMENT_SCALE = 0.25
SWEEP_REFINEMENT_KEYPOINT_LIMIT = 450
SWEEP_FINALISTS = 3
HARD_SWEEP_RATIO_THRESHOLD = 0.94
HARD_SWEEP_SCALE_FACTOR = 0.35
HARD_SWEEP_KEYPOINT_LIMIT = 800
HARD_SWEEP_REFINEMENT_SCALE = 0.5
HARD_SWEEP_REFINEMENT_KEYPOINT_LIMIT = 1500
HARD_SWEEP_FINALISTS = 6
HARD_SWEEP_MIN_VERIFIED_MATCHES = 20
VISUALIZE_MATCHES = 100
EVALUATE_MATCHES = 100
BONUS_SCENES = [
    "Capricho Gaudi",
    "House",
    "Pantheon Paris",
    "Sacre Coeur",
    "Sleeping Beauty Castle Paris",
    "Statue of Liberty",
    "Mount Rushmore",
    "Episcopal Gaudi",
]
HARD_BONUS_SCENES = {"Sacre Coeur", "Statue of Liberty"}


def bonus_scene_config(scene_name: str) -> dict:
    if scene_name in HARD_BONUS_SCENES:
        return {
            "sweep_scale_factor": HARD_SWEEP_SCALE_FACTOR,
            "sweep_keypoint_limit": HARD_SWEEP_KEYPOINT_LIMIT,
            "sweep_refinement_scale": HARD_SWEEP_REFINEMENT_SCALE,
            "sweep_refinement_keypoint_limit": HARD_SWEEP_REFINEMENT_KEYPOINT_LIMIT,
            "sweep_finalists": HARD_SWEEP_FINALISTS,
            "ratio_threshold": HARD_SWEEP_RATIO_THRESHOLD,
            "min_verified_matches": HARD_SWEEP_MIN_VERIFIED_MATCHES,
            "final_scale_factor": DEFAULT_SCALE_FACTOR,
            "final_keypoint_limit": None,
        }

    return {
        "sweep_scale_factor": SWEEP_SCALE_FACTOR,
        "sweep_keypoint_limit": SWEEP_KEYPOINT_LIMIT,
        "sweep_refinement_scale": SWEEP_REFINEMENT_SCALE,
        "sweep_refinement_keypoint_limit": SWEEP_REFINEMENT_KEYPOINT_LIMIT,
        "sweep_finalists": SWEEP_FINALISTS,
        "ratio_threshold": DEFAULT_RATIO_THRESHOLD,
        "min_verified_matches": DEFAULT_MIN_VERIFIED_MATCHES,
        "final_scale_factor": DEFAULT_SCALE_FACTOR,
        "final_keypoint_limit": None,
    }


def _truncate_keypoints(
    x: np.ndarray,
    y: np.ndarray,
    confidences: np.ndarray,
    scales: np.ndarray,
    max_keypoints: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if max_keypoints is None or x.shape[0] <= max_keypoints:
        return x, y, confidences, scales
    order = np.argsort(-confidences)[:max_keypoints]
    return x[order], y[order], confidences[order], scales[order]


def _prepare_images(
    image1_path: Path,
    image2_path: Path,
    scale_factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    image1 = load_image(image1_path)
    image2 = load_image(image2_path)
    image1 = resize_image(image1, scale_factor)
    image2 = resize_image(image2, scale_factor)
    image1_bw = rgb2gray(image1)
    image2_bw = rgb2gray(image2)
    return image1, image2, image1_bw, image2_bw


def run_pair_pipeline(
    image1_path: str | Path,
    image2_path: str | Path,
    scene_name: str,
    eval_path: str | Path | None = None,
    scale_factor: float = DEFAULT_SCALE_FACTOR,
    feature_width: int = DEFAULT_FEATURE_WIDTH,
    descriptor_mode: str = "sift",
    align_orientation: bool = False,
    enable_anms: bool = True,
    enable_geometric_verification: bool = True,
    ratio_threshold: float = DEFAULT_RATIO_THRESHOLD,
    min_verified_matches: int = DEFAULT_MIN_VERIFIED_MATCHES,
    max_keypoints: int | None = None,
    generate_visualizations: bool = True,
) -> dict:
    image1_path = Path(image1_path)
    image2_path = Path(image2_path)

    image1, image2, image1_bw, image2_bw = _prepare_images(image1_path, image2_path, scale_factor)

    x1, y1, confidences1, scales1, _ = get_interest_points(image1_bw, feature_width, enable_anms=enable_anms)
    x2, y2, confidences2, scales2, _ = get_interest_points(image2_bw, feature_width, enable_anms=enable_anms)
    x1, y1, confidences1, scales1 = _truncate_keypoints(x1, y1, confidences1, scales1, max_keypoints)
    x2, y2, confidences2, scales2 = _truncate_keypoints(x2, y2, confidences2, scales2, max_keypoints)

    x1_desc, y1_desc, scales1_desc, orientations1, features1 = describe_keypoints(
        image1_bw,
        x1,
        y1,
        feature_width,
        scales=scales1,
        descriptor_mode=descriptor_mode,
        align_orientation=align_orientation,
    )
    x2_desc, y2_desc, scales2_desc, orientations2, features2 = describe_keypoints(
        image2_bw,
        x2,
        y2,
        feature_width,
        scales=scales2,
        descriptor_mode=descriptor_mode,
        align_orientation=align_orientation,
    )

    match_result = match_features_detailed(
        features1=features1,
        features2=features2,
        x1=x1_desc,
        y1=y1_desc,
        x2=x2_desc,
        y2=y2_desc,
        ratio_threshold=ratio_threshold,
        enable_geometric_verification=enable_geometric_verification,
        min_verified_matches=min_verified_matches,
    )

    matches = match_result["matches"]
    confidences = match_result["confidences"]
    top_k = min(VISUALIZE_MATCHES, matches.shape[0])

    if generate_visualizations and top_k > 0:
        vis_circles = show_correspondence_circles(
            image1,
            image2,
            x1_desc[matches[:top_k, 0]],
            y1_desc[matches[:top_k, 0]],
            x2_desc[matches[:top_k, 1]],
            y2_desc[matches[:top_k, 1]],
        )
        vis_lines = show_correspondence_lines(
            image1,
            image2,
            x1_desc[matches[:top_k, 0]],
            y1_desc[matches[:top_k, 0]],
            x2_desc[matches[:top_k, 1]],
            y2_desc[matches[:top_k, 1]],
        )
    elif generate_visualizations:
        vis_circles = show_correspondence_circles(image1, image2, np.empty(0), np.empty(0), np.empty(0), np.empty(0))
        vis_lines = show_correspondence_lines(image1, image2, np.empty(0), np.empty(0), np.empty(0), np.empty(0))
    else:
        vis_circles = None
        vis_lines = None

    accuracy = None
    eval_overlay = None
    eval_correct_mask = None
    if eval_path is not None and Path(eval_path).exists() and matches.shape[0] > 0:
        eval_top_k = min(EVALUATE_MATCHES, matches.shape[0])
        accuracy, eval_overlay, eval_correct_mask = evaluate_correspondence(
            image1,
            image2,
            eval_path,
            scale_factor,
            x1_desc[matches[:eval_top_k, 0]],
            y1_desc[matches[:eval_top_k, 0]],
            x2_desc[matches[:eval_top_k, 1]],
            y2_desc[matches[:eval_top_k, 1]],
            confidences[:eval_top_k],
        )

    if generate_visualizations:
        interest_image1 = show_interest_points(image1, x1_desc, y1_desc)
        interest_image2 = show_interest_points(image2, x2_desc, y2_desc)
    else:
        interest_image1 = None
        interest_image2 = None

    return {
        "scene_name": scene_name,
        "image1_path": image1_path,
        "image2_path": image2_path,
        "scale_factor": scale_factor,
        "feature_width": feature_width,
        "descriptor_mode": descriptor_mode,
        "align_orientation": align_orientation,
        "enable_anms": enable_anms,
        "enable_geometric_verification": enable_geometric_verification,
        "ratio_threshold": ratio_threshold,
        "min_verified_matches": min_verified_matches,
        "image1": image1,
        "image2": image2,
        "image1_bw": image1_bw,
        "image2_bw": image2_bw,
        "interest_image1": interest_image1,
        "interest_image2": interest_image2,
        "x1": x1_desc,
        "y1": y1_desc,
        "x2": x2_desc,
        "y2": y2_desc,
        "scales1": scales1_desc,
        "scales2": scales2_desc,
        "orientations1": orientations1,
        "orientations2": orientations2,
        "features1": features1,
        "features2": features2,
        "matches": matches,
        "confidences": confidences,
        "vis_circles": vis_circles,
        "vis_lines": vis_lines,
        "accuracy": accuracy,
        "eval_overlay": eval_overlay,
        "eval_correct_mask": eval_correct_mask,
        **match_result,
    }


def _safe_prefix(text: str) -> str:
    return (
        text.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(".jpg", "")
        .replace(".jpeg", "")
        .replace(".png", "")
    )


def result_prefix(scene_name: str, image1_path: Path, image2_path: Path) -> str:
    stem1 = _safe_prefix(image1_path.stem)
    stem2 = _safe_prefix(image2_path.stem)
    return f"{_safe_prefix(scene_name)}__{stem1}__{stem2}"


def save_pair_artifacts(result: dict, results_root: Path, prefix: str) -> dict:
    results_root.mkdir(parents=True, exist_ok=True)
    artifact_paths = {
        "interest_1": results_root / f"{prefix}_interest_1.png",
        "interest_2": results_root / f"{prefix}_interest_2.png",
        "circles": results_root / f"{prefix}_circles.png",
        "lines": results_root / f"{prefix}_lines.png",
    }
    save_image(artifact_paths["interest_1"], result["interest_image1"])
    save_image(artifact_paths["interest_2"], result["interest_image2"])
    save_image(artifact_paths["circles"], result["vis_circles"])
    save_image(artifact_paths["lines"], result["vis_lines"])

    if result["eval_overlay"] is not None:
        artifact_paths["eval"] = results_root / f"{prefix}_eval.png"
        save_image(artifact_paths["eval"], result["eval_overlay"])

    return {name: path.name for name, path in artifact_paths.items()}


def score_pair_result(result: dict) -> float:
    verified_ratio = float(result.get("verified_inlier_ratio", 0.0))
    match_count = float(result["matches"].shape[0])
    best_inlier_count = float(result.get("best_inlier_count", 0.0))
    confidence_bonus = float(result["confidences"][:25].mean()) if result["confidences"].size else 0.0
    return verified_ratio * 400.0 + min(match_count, 200.0) + best_inlier_count * 2.0 + confidence_bonus * 25.0


def _compute_feature_cache(
    image_paths: list[Path],
    scale_factor: float,
    feature_width: int,
    max_keypoints: int | None,
    descriptor_mode: str = "sift",
    align_orientation: bool = False,
) -> dict[Path, dict]:
    cache = {}
    for image_path in image_paths:
        image = resize_image(load_image(image_path), scale_factor)
        image_bw = rgb2gray(image)
        x, y, confidences, scales, _ = get_interest_points(image_bw, feature_width, enable_anms=True)
        x, y, confidences, scales = _truncate_keypoints(x, y, confidences, scales, max_keypoints)
        x_desc, y_desc, scales_desc, orientations, features = describe_keypoints(
            image_bw,
            x,
            y,
            feature_width,
            scales=scales,
            descriptor_mode=descriptor_mode,
            align_orientation=align_orientation,
        )
        cache[image_path] = {
            "x": x_desc,
            "y": y_desc,
            "scales": scales_desc,
            "orientations": orientations,
            "features": features,
        }
    return cache


def _match_cached_pair(
    cache: dict[Path, dict],
    image1_path: Path,
    image2_path: Path,
    ratio_threshold: float,
    enable_geometric_verification: bool,
    min_verified_matches: int,
) -> dict:
    features1 = cache[image1_path]["features"]
    features2 = cache[image2_path]["features"]
    match_result = match_features_detailed(
        features1=features1,
        features2=features2,
        x1=cache[image1_path]["x"],
        y1=cache[image1_path]["y"],
        x2=cache[image2_path]["x"],
        y2=cache[image2_path]["y"],
        ratio_threshold=ratio_threshold,
        enable_geometric_verification=enable_geometric_verification,
        min_verified_matches=min_verified_matches,
    )
    return {
        "scene_name": "",
        "image1_path": image1_path,
        "image2_path": image2_path,
        "matches": match_result["matches"],
        "confidences": match_result["confidences"],
        **match_result,
    }


def iter_scene_pairs(scene_name: str):
    scene_dir = resolve_scene_dir(scene_name)
    image_paths = sorted(
        path
        for path in scene_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and path.is_file()
    )
    for image1_path, image2_path in itertools.combinations(image_paths, 2):
        yield image1_path, image2_path


def sweep_scene_pairs(
    scene_name: str,
    scale_factor: float | None = None,
    feature_width: int = DEFAULT_FEATURE_WIDTH,
) -> tuple[dict | None, list[dict]]:
    config = bonus_scene_config(scene_name)
    scale_factor = config["sweep_scale_factor"] if scale_factor is None else scale_factor
    ratio_threshold = float(config["ratio_threshold"])
    min_verified_matches = int(config["min_verified_matches"])
    max_keypoints = int(config["sweep_keypoint_limit"])
    finalist_count = int(config["sweep_finalists"])
    rows = []
    coarse_results = []
    scene_dir = resolve_scene_dir(scene_name)
    image_paths = sorted(
        path
        for path in scene_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and path.is_file()
    )
    feature_cache = _compute_feature_cache(
        image_paths=image_paths,
        scale_factor=scale_factor,
        feature_width=feature_width,
        max_keypoints=max_keypoints,
    )

    for image1_path, image2_path in itertools.combinations(image_paths, 2):
        result = _match_cached_pair(
            cache=feature_cache,
            image1_path=image1_path,
            image2_path=image2_path,
            ratio_threshold=ratio_threshold,
            enable_geometric_verification=False,
            min_verified_matches=min_verified_matches,
        )
        score = float(result["matches"].shape[0]) + float(result["confidences"][:25].mean() if result["confidences"].size else 0.0) * 10.0
        coarse_results.append((score, result))
        rows.append(
            {
                "scene": scene_name,
                "image1": image1_path.name,
                "image2": image2_path.name,
                "score": round(score, 4),
                "matches": int(result["matches"].shape[0]),
                "mutual_match_count": int(result["mutual_match_count"]),
                "verified_match_count": int(result["verified_match_count"]),
                "best_inlier_count": int(result["best_inlier_count"]),
                "verified_inlier_ratio": round(float(result["verified_inlier_ratio"]), 4),
            }
        )

    coarse_results.sort(key=lambda item: item[0], reverse=True)
    finalists = [result for _, result in coarse_results[:finalist_count]]

    best_result = None
    best_score = -np.inf
    for candidate in finalists:
        refined = run_pair_pipeline(
            image1_path=candidate["image1_path"],
            image2_path=candidate["image2_path"],
            scene_name=scene_name,
            eval_path=None,
            scale_factor=float(config["sweep_refinement_scale"]),
            feature_width=feature_width,
            descriptor_mode="sift",
            enable_anms=True,
            enable_geometric_verification=True,
            ratio_threshold=ratio_threshold,
            min_verified_matches=min_verified_matches,
            max_keypoints=int(config["sweep_refinement_keypoint_limit"]),
            generate_visualizations=False,
        )
        score = score_pair_result(refined)
        if score > best_score and refined["matches"].shape[0] >= 20:
            best_result = refined
            best_score = score

    return best_result, rows


def rerun_best_bonus_pair(scene_name: str, coarse_result: dict | None) -> dict | None:
    if coarse_result is None:
        return None
    config = bonus_scene_config(scene_name)
    return run_pair_pipeline(
        image1_path=coarse_result["image1_path"],
        image2_path=coarse_result["image2_path"],
        scene_name=scene_name,
        eval_path=None,
        scale_factor=float(config["final_scale_factor"]),
        feature_width=DEFAULT_FEATURE_WIDTH,
        descriptor_mode="sift",
        enable_anms=True,
        enable_geometric_verification=True,
        ratio_threshold=float(config["ratio_threshold"]),
        min_verified_matches=int(config["min_verified_matches"]),
        max_keypoints=config["final_keypoint_limit"],
    )


def create_overview_figure(overview_entries: list[dict], results_root: Path, filename: str) -> str | None:
    if not overview_entries:
        return None

    columns = 2
    rows = int(np.ceil(len(overview_entries) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(12, 5 * rows))
    axes = np.atleast_1d(axes).reshape(rows, columns)

    for axis in axes.ravel():
        axis.axis("off")

    for axis, entry in zip(axes.ravel(), overview_entries):
        image = plt.imread(results_root / entry["artifact_files"]["lines"])
        axis.imshow(image)
        axis.set_title(
            f"{entry['scene']}\n{entry['image1']} -> {entry['image2']}\n"
            f"matches={entry['matches']} verified_ratio={entry['verified_inlier_ratio']:.2f}",
            fontsize=10,
        )
        axis.axis("off")

    output_path = results_root / filename
    figure.tight_layout()
    figure.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(figure)
    return output_path.name


def dump_summary_json(summary: dict, results_root: Path, filename: str = "summary.json") -> str:
    output_path = results_root / filename
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return output_path.name


def default_notre_dame_paths() -> tuple[Path, Path, Path]:
    data_root = resolve_data_root()
    scene_dir = data_root / "Notre Dame"
    image1_path = scene_dir / "921919841_a30df938f2_o.jpg"
    image2_path = scene_dir / "4191453057_c86028ce1f_o.jpg"
    eval_path = resolve_eval_file("Notre Dame")
    if eval_path is None:
        raise FileNotFoundError("Could not locate the Notre Dame ground-truth correspondence file.")
    return image1_path, image2_path, eval_path


def results_root() -> Path:
    return resolve_results_root()
