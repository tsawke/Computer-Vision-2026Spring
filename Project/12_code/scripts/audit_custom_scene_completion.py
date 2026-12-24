import argparse
import json
import re
import zipfile
from pathlib import Path


REQUIRED_FIGURES = [
    "custom_capture_contact_sheet.png",
    "custom_colmap_reconstruction_status.png",
    "custom_3d_training_segmentation_grid.png",
    "custom_3d_removal_before_after_grid.png",
    "custom_segmentation_grid.png",
    "custom_removal_before_after_grid.png",
]

CUSTOM_MEDIA_PATTERNS = [
    re.compile(r"custom.*10k.*3d.*render.*segmentation.*\.(mp4|mov|gif)$", re.IGNORECASE),
    re.compile(r"custom.*10k.*3d.*removal.*\.(mp4|mov|gif)$", re.IGNORECASE),
]


def read_json(path: Path):
    for encoding in ["utf-8", "utf-8-sig", "utf-16"]:
        try:
            return json.loads(path.read_text(encoding=encoding))
        except UnicodeError:
            continue
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def has_media_match(paths, pattern):
    return any(pattern.search(path.name) for path in paths)


def parse_registration_ratio(report_path: Path):
    if not report_path.exists():
        return None
    payload = read_json(report_path)
    for key in ("registration_ratio", "registered_ratio"):
        if key in payload:
            return float(payload[key])
    metrics = payload.get("metrics", {})
    for key in ("registration_ratio", "registered_ratio"):
        if key in metrics:
            return float(metrics[key])
    return None


def audit(project_root: Path, min_frames: int, min_registration: float):
    code_root = project_root / "12_code"
    capture_root = project_root / "custom_capture"
    sup_root = project_root / "12_sup"
    figures_root = code_root / "figures" / "stage6_custom"
    report_root = capture_root / "reports"

    raw_root = capture_root / "raw"
    sharp_dir = capture_root / "frames_sharp"
    readiness_path = report_root / "custom_capture_readiness.json"
    colmap_candidates = [
        report_root / "custom_colmap_registration_after_undistort.json",
        report_root / "custom_colmap_registration.json",
        report_root / "colmap_registration.json",
    ]
    colmap_path = next((path for path in colmap_candidates if path.is_file()), colmap_candidates[0])

    findings = []
    metrics = {}

    video_paths = []
    if raw_root.is_dir():
        video_paths = sorted(
            path
            for path in raw_root.glob("custom_scene*.mp4")
            if path.is_file()
        )
    if not video_paths:
        findings.append(
            {
                "gate": "capture_video",
                "status": "missing",
                "message": f"Expected self-captured video(s) under {raw_root}",
            }
        )
    else:
        metrics["capture_video_count"] = len(video_paths)
        metrics["capture_video_bytes"] = sum(path.stat().st_size for path in video_paths)
        metrics["capture_videos"] = [path.name for path in video_paths]

    sharp_frames = []
    if sharp_dir.is_dir():
        sharp_frames = sorted(
            path
            for path in sharp_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    metrics["sharp_frame_count"] = len(sharp_frames)
    if len(sharp_frames) < min_frames:
        findings.append(
            {
                "gate": "sharp_frames",
                "status": "failed",
                "message": f"Need >= {min_frames} sharp frames, found {len(sharp_frames)}",
            }
        )

    if not readiness_path.is_file():
        findings.append(
            {
                "gate": "capture_readiness",
                "status": "missing",
                "message": f"Expected readiness report at {readiness_path}",
            }
        )
    else:
        readiness = read_json(readiness_path)
        metrics["ready_for_server_upload"] = bool(readiness.get("ready_for_server_upload"))
        if not readiness.get("ready_for_server_upload"):
            findings.append(
                {
                    "gate": "capture_readiness",
                    "status": "failed",
                    "message": "Readiness report does not mark the capture ready for upload.",
                }
            )

    registration_ratio = parse_registration_ratio(colmap_path)
    metrics["colmap_registration_ratio"] = registration_ratio
    if registration_ratio is None:
        findings.append(
            {
                "gate": "colmap_registration",
                "status": "missing",
                "message": f"Expected COLMAP registration JSON at {colmap_path}",
            }
        )
    elif registration_ratio < min_registration:
        findings.append(
            {
                "gate": "colmap_registration",
                "status": "failed",
                "message": f"Need registration ratio >= {min_registration:.2f}, got {registration_ratio:.4f}",
            }
        )

    missing_figures = [
        figure_name for figure_name in REQUIRED_FIGURES if not (figures_root / figure_name).is_file()
    ]
    metrics["custom_figure_count"] = len(REQUIRED_FIGURES) - len(missing_figures)
    if missing_figures:
        findings.append(
            {
                "gate": "custom_figures",
                "status": "missing",
                "message": f"Missing custom figures: {', '.join(missing_figures)}",
            }
        )

    sup_media = []
    if sup_root.is_dir():
        sup_media = [
            path
            for path in sup_root.iterdir()
            if path.is_file() and path.suffix.lower() in {".mp4", ".mov", ".gif"}
        ]
    media_ok = all(has_media_match(sup_media, pattern) for pattern in CUSTOM_MEDIA_PATTERNS)
    metrics["custom_media_files"] = [path.name for path in sup_media if path.name.lower().startswith("custom")]
    if not media_ok:
        findings.append(
            {
                "gate": "custom_media",
                "status": "missing",
                "message": "Expected custom segmentation and custom removal media in 12_sup/.",
            }
        )

    sup_zip = project_root / "12_sup.zip"
    if sup_zip.is_file():
        with zipfile.ZipFile(sup_zip) as zf:
            names = [Path(name).name for name in zf.namelist()]
        zip_media_ok = all(any(pattern.search(name) for name in names) for pattern in CUSTOM_MEDIA_PATTERNS)
        metrics["custom_media_in_sup_zip"] = zip_media_ok
        if not zip_media_ok:
            findings.append(
                {
                    "gate": "custom_media_zip",
                    "status": "missing",
                    "message": "12_sup.zip does not yet include custom segmentation and removal media.",
                }
            )

    return {
        "project_root": str(project_root),
        "min_frames": min_frames,
        "min_registration": min_registration,
        "metrics": metrics,
        "findings": findings,
        "ok": not findings,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Audit whether self-captured custom-scene validation is complete enough to claim in the report."
    )
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--min-frames", type=int, default=150)
    parser.add_argument("--min-registration", type=float, default=0.95)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    payload = audit(args.project_root.resolve(), args.min_frames, args.min_registration)
    print(json.dumps(payload, indent=2))
    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
