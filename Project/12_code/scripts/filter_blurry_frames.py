import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}


def laplacian_variance(gray: np.ndarray) -> float:
    gray = gray.astype(np.float32)
    padded = np.pad(gray, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    return float(np.var(lap))


def collect_images(input_dir: Path):
    return sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Keep only sharp custom-scene frames using Laplacian variance."
    )
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--threshold",
        type=float,
        default=80.0,
        help="Frames with Laplacian variance below this threshold are rejected.",
    )
    parser.add_argument(
        "--reject-dir",
        type=Path,
        default=None,
        help="Optional directory to copy rejected frames into.",
    )
    parser.add_argument(
        "--min-keep",
        type=int,
        default=0,
        help=(
            "If the threshold keeps fewer than this many frames, keep the highest-scoring "
            "frames until this count is reached and mark them as rank_fallback."
        ),
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing supported image files from output/reject directories before copying.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional JSON summary path.",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    images = collect_images(args.input_dir)
    if not images:
        raise SystemExit(f"No images found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.reject_dir is not None:
        args.reject_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for directory in [args.output_dir, args.reject_dir]:
            if directory is None:
                continue
            for old_image in collect_images(directory):
                old_image.unlink()

    kept = []
    rejected = []
    scores = []
    records = []

    for image_path in images:
        gray = np.array(Image.open(image_path).convert("L"))
        score = laplacian_variance(gray)
        scores.append(score)

        records.append(
            {
                "file": image_path.name,
                "path": image_path,
                "score": score,
                "kept_by_threshold": score >= args.threshold,
            }
        )

    threshold_keep = {record["file"] for record in records if record["kept_by_threshold"]}
    target_keep = min(max(args.min_keep, 0), len(records))
    rank_fallback_keep = set()
    if len(threshold_keep) < target_keep:
        ranked = sorted(records, key=lambda record: record["score"], reverse=True)
        rank_fallback_keep = {record["file"] for record in ranked[:target_keep]} - threshold_keep

    for record in records:
        kept_by_rank = record["file"] in rank_fallback_keep
        kept_flag = record["kept_by_threshold"] or kept_by_rank
        public_record = {
            "file": record["file"],
            "laplacian_variance": round(record["score"], 4),
            "kept": kept_flag,
            "decision": (
                "threshold"
                if record["kept_by_threshold"]
                else "rank_fallback"
                if kept_by_rank
                else "rejected"
            ),
        }
        if kept_flag:
            kept.append(public_record)
            shutil.copy2(record["path"], args.output_dir / record["file"])
        else:
            rejected.append(public_record)
            if args.reject_dir is not None:
                shutil.copy2(record["path"], args.reject_dir / record["file"])

    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "threshold": args.threshold,
        "min_keep": args.min_keep,
        "total_frames": len(images),
        "kept_frames": len(kept),
        "rejected_frames": len(rejected),
        "rank_fallback_frames": sum(1 for item in kept if item["decision"] == "rank_fallback"),
        "min_score": round(float(min(scores)), 4),
        "median_score": round(float(np.median(scores)), 4),
        "mean_score": round(float(np.mean(scores)), 4),
        "max_score": round(float(max(scores)), 4),
        "kept": kept,
        "rejected": rejected,
    }

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
