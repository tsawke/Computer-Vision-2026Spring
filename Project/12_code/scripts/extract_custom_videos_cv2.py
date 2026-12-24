import argparse
import json
from pathlib import Path

import cv2


def extract_video(video_path: Path, output_dir: Path, target_fps: float, prefix: str):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frame_count / native_fps if native_fps > 0 else 0.0
    step = max(1, round(native_fps / target_fps)) if native_fps > 0 else 15

    saved = 0
    read = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if read % step == 0:
            saved += 1
            out_path = output_dir / f"{prefix}_{saved:04d}.jpg"
            cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        read += 1

    cap.release()
    return {
        "video": str(video_path),
        "prefix": prefix,
        "native_fps": round(native_fps, 4),
        "frame_count": frame_count,
        "duration_seconds": round(duration, 4),
        "width": width,
        "height": height,
        "target_fps": target_fps,
        "step": step,
        "saved_frames": saved,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract frames from one or more custom-scene videos using OpenCV."
    )
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.fps <= 0:
        raise SystemExit("--fps must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for old in args.output_dir.glob("*.jpg"):
            old.unlink()

    summaries = []
    for idx, video_path in enumerate(args.videos, start=1):
        if not video_path.is_file():
            raise SystemExit(f"Video not found: {video_path}")
        prefix = video_path.stem
        summaries.append(extract_video(video_path, args.output_dir, args.fps, prefix))

    payload = {
        "output_dir": str(args.output_dir),
        "total_saved_frames": sum(item["saved_frames"] for item in summaries),
        "videos": summaries,
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
