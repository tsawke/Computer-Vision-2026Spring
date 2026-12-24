import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}


def collect_images(input_dir: Path):
    return sorted(
        [path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS]
    )


def grayscale_mean(image_path: Path) -> float:
    gray = np.array(Image.open(image_path).convert("L"), dtype=np.float32)
    return float(np.mean(gray))


def median(values):
    if not values:
        return 0.0
    return float(np.median(np.array(values, dtype=np.float32)))


def segment_key(path: Path) -> str:
    match = re.match(r"(.+)_\d{4}$", path.stem)
    return match.group(1) if match else path.stem


def read_report(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(
        description="Check whether a filtered custom-scene capture is ready for the declared Stage 6 upload gate."
    )
    parser.add_argument("frames_dir", type=Path, help="Directory containing the filtered sharp frames.")
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional custom_capture_report.json emitted by filter_blurry_frames.py.",
    )
    parser.add_argument("--min-frames", type=int, default=150, help="Declared H4 minimum sharp-frame count.")
    parser.add_argument(
        "--exposure-jump-threshold",
        type=float,
        default=20.0,
        help="Maximum allowed adjacent grayscale-mean jump before flagging an exposure issue.",
    )
    args = parser.parse_args()

    frames_dir = args.frames_dir.resolve()
    payload = {
        "frames_dir": str(frames_dir),
        "report_json": str(args.report_json.resolve()) if args.report_json is not None else None,
        "min_frames": args.min_frames,
        "exposure_jump_threshold": args.exposure_jump_threshold,
        "auto_checks": {},
        "metrics": {},
        "notes": [],
        "manual_checks_remaining": [
            "Confirm at least one object boundary is clearly separated from the background.",
            "After upload, confirm COLMAP registers at least 95% of frames.",
        ],
    }

    if not frames_dir.is_dir():
        payload["auto_checks"]["frames_dir_exists"] = False
        print(json.dumps(payload, indent=2))
        raise SystemExit(2)

    images = collect_images(frames_dir)
    payload["auto_checks"]["frames_dir_exists"] = True
    payload["auto_checks"]["has_images"] = bool(images)
    if not images:
        payload["notes"].append("No image files with supported extensions were found.")
        print(json.dumps(payload, indent=2))
        raise SystemExit(3)

    ext_counts = Counter(path.suffix.lower() for path in images)
    sizes = [Image.open(path).size for path in images]
    size_counts = Counter(f"{width}x{height}" for width, height in sizes)
    grayscale_means = [grayscale_mean(path) for path in images]
    adjacent_jumps = [
        abs(grayscale_means[idx] - grayscale_means[idx - 1]) for idx in range(1, len(grayscale_means))
    ]
    within_segment_jumps = [
        abs(grayscale_means[idx] - grayscale_means[idx - 1])
        for idx in range(1, len(grayscale_means))
        if segment_key(images[idx]) == segment_key(images[idx - 1])
    ]
    actual_names = {path.name for path in images}

    payload["metrics"] = {
        "image_count": len(images),
        "extension_counts": dict(sorted(ext_counts.items())),
        "dimension_counts": dict(sorted(size_counts.items())),
        "brightness_mean_min": round(float(min(grayscale_means)), 4),
        "brightness_mean_median": round(median(grayscale_means), 4),
        "brightness_mean_max": round(float(max(grayscale_means)), 4),
        "segment_counts": dict(sorted(Counter(segment_key(path) for path in images).items())),
        "adjacent_brightness_jump_max_all": round(float(max(adjacent_jumps)) if adjacent_jumps else 0.0, 4),
        "adjacent_brightness_jump_max_within_segment": round(
            float(max(within_segment_jumps)) if within_segment_jumps else 0.0, 4
        ),
        "adjacent_brightness_jump_median_within_segment": round(median(within_segment_jumps), 4),
    }

    payload["auto_checks"]["enough_frames"] = len(images) >= args.min_frames
    payload["auto_checks"]["dimensions_consistent"] = len(size_counts) == 1
    payload["auto_checks"]["exposure_jump_within_threshold"] = (
        payload["metrics"]["adjacent_brightness_jump_max_within_segment"] <= args.exposure_jump_threshold
    )

    if args.report_json is not None:
        report_path = args.report_json.resolve()
        if not report_path.is_file():
            payload["auto_checks"]["report_present"] = False
            payload["auto_checks"]["report_consistent"] = False
            payload["notes"].append(f"Report JSON not found: {report_path}")
        else:
            report = read_report(report_path)
            kept_names = {item["file"] for item in report.get("kept", [])}
            report_consistent = (
                report.get("kept_frames") == len(images)
                and len(kept_names) == len(images)
                and kept_names == actual_names
            )
            payload["auto_checks"]["report_present"] = True
            payload["auto_checks"]["report_consistent"] = report_consistent
            payload["metrics"]["report_threshold"] = report.get("threshold")
            payload["metrics"]["report_kept_frames"] = report.get("kept_frames")
            if not report_consistent:
                payload["notes"].append(
                    "Report JSON does not match the current filtered-frame directory contents."
                )
    else:
        payload["notes"].append(
            "No report JSON provided; blur-threshold decisions cannot be cross-checked automatically."
        )

    if not payload["auto_checks"]["enough_frames"]:
        payload["notes"].append(
            f"Only {len(images)} sharp frames found; the declared H4 gate requires at least {args.min_frames}."
        )
    if not payload["auto_checks"]["dimensions_consistent"]:
        payload["notes"].append("Filtered frames do not all share the same resolution.")
    if not payload["auto_checks"]["exposure_jump_within_threshold"]:
        payload["notes"].append(
            "Within-segment grayscale-mean jumps exceeded the configured exposure threshold; inspect for exposure drift."
        )

    auto_required = [
        payload["auto_checks"]["frames_dir_exists"],
        payload["auto_checks"]["has_images"],
        payload["auto_checks"]["enough_frames"],
        payload["auto_checks"]["dimensions_consistent"],
        payload["auto_checks"]["exposure_jump_within_threshold"],
    ]
    if "report_consistent" in payload["auto_checks"]:
        auto_required.append(payload["auto_checks"]["report_consistent"])

    payload["ready_for_server_upload"] = all(auto_required)
    payload["server_upload_target"] = "~/cs308/code/gaussian-grouping/data/custom_scene/input/"
    payload["next_steps"] = [
        "Upload the filtered frames to the server target above.",
        "Run scripts/server/stage6_custom_scene_pipeline.sh on the server.",
        "After convert.py, confirm COLMAP registers at least 95% of frames.",
    ]

    print(json.dumps(payload, indent=2))
    raise SystemExit(0 if payload["ready_for_server_upload"] else 1)


if __name__ == "__main__":
    main()
