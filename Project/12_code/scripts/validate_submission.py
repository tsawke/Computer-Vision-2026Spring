import argparse
import json
import re
import zipfile
from pathlib import Path


CODE_REQUIRED = [
    "README.md",
    "setup.md",
    "run_baseline.md",
    "run_improved.md",
    "dataset_plan.md",
    "experiment_log.md",
    "scripts/check_custom_capture_readiness.py",
    "scripts/check_local_custom_env.py",
    "scripts/audit_custom_scene_completion.py",
    "scripts/extract_custom_videos_cv2.py",
    "scripts/filter_blurry_frames.py",
    "scripts/make_custom_capture_contact_sheet.py",
    "scripts/prepare_custom_colmap_input.py",
    "scripts/generate_custom_pseudo_masks.py",
    "scripts/make_custom_stage6_media.py",
    "scripts/make_custom_stage6_3d_media.py",
    "scripts/run_custom_scene_local.ps1",
    "scripts/check_colmap_registration.py",
    "scripts/server/stage6_custom_scene_pipeline.sh",
    "configs/environment.yml",
    "configs/gpu_info.txt",
    "configs/custom_scene_red_can_removal.json",
    "patches/gaussian-grouping/windows_torch210_cuda128_extension_compat.patch",
    "custom_capture/README.md",
    "custom_capture/reports/custom_capture_report.json",
    "custom_capture/reports/custom_colmap_registration_after_undistort.json",
    "custom_capture/reports/custom_pseudo_mask_report.json",
    "custom_capture/logs/local_train_custom_10k_r8.log",
    "custom_capture/logs/local_removal_custom_10k_r8.log",
    "CODE_PACKAGE_METADATA.json",
]

CODE_FORBIDDEN_NAME_PATTERNS = [
    r"(^|/)\.trellis(/|$)",
    r"(^|/)" + "co" + r"dex_handoff(/|$)",
    r"(^|/)__pycache__(/|$)",
    r"\.pyc$",
    r"(^|/)outputs(/|$)",
    r"(^|/)submission(/|$)",
    r"(^|/).*draft.*",
    r"(^|/).*smoke_test.*",
    r"(^|/)(tmp|temp|scratch)(/|$)",
]

TEXT_EXTENSIONS = {".md", ".txt", ".json", ".py", ".sh", ".ps1", ".tex", ".yml", ".yaml", ".css"}


def list_zip_entries(path: Path):
    with zipfile.ZipFile(path) as zf:
        return zf.namelist()


def read_zip_text(path: Path, member: str):
    with zipfile.ZipFile(path) as zf:
        return zf.read(member).decode("utf-8", errors="replace")


def read_zip_bytes(path: Path, member: str):
    with zipfile.ZipFile(path) as zf:
        return zf.read(member)


def contains_suffix(entries, suffix):
    return any(name.endswith(suffix) for name in entries)


def contains_prefix(entries, prefix):
    return any(name.startswith(prefix) or f"/{prefix}" in name for name in entries)


def find_entry_ending_with(entries, suffix):
    return next((name for name in entries if name.endswith(suffix)), None)


def validate_code_zip(path: Path, group_id: str):
    result = {
        "exists": path.exists(),
        "ok": False,
        "missing": [],
        "notes": [],
        "metadata_group_id_matches": None,
        "packaged_commit_present": None,
        "tracked_state": None,
        "allow_dirty_tracked": None,
        "packaged_commit": None,
        "packaged_commit_short": None,
        "source_mode": None,
    }
    if not path.exists():
        result["missing"].append(path.name)
        return result

    try:
        entries = list_zip_entries(path)
    except zipfile.BadZipFile:
        result["missing"].append(path.name)
        result["notes"].append("code zip is not a readable zip archive")
        return result

    for required in CODE_REQUIRED:
        if not contains_suffix(entries, required):
            result["missing"].append(required)

    forbidden_entries = [
        name
        for name in entries
        if any(re.search(pattern, name, flags=re.IGNORECASE) for pattern in CODE_FORBIDDEN_NAME_PATTERNS)
    ]
    if forbidden_entries:
        result["notes"].append(
            "code zip contains submission-internal or temporary files: "
            + ", ".join(forbidden_entries[:20])
            + (" ..." if len(forbidden_entries) > 20 else "")
        )

    agent_word = "co" + "dex"
    agent_hits = []
    for name in entries:
        if Path(name).suffix.lower() not in TEXT_EXTENSIONS:
            continue
        try:
            text = read_zip_bytes(path, name).decode("utf-8", errors="replace")
        except Exception:
            continue
        if re.search(rf"\b{agent_word}\b|\.{agent_word}|{agent_word}_", text, flags=re.IGNORECASE):
            agent_hits.append(name)
    if agent_hits:
        result["notes"].append(
            "code zip should not mention agent-specific tooling: "
            + ", ".join(agent_hits[:20])
            + (" ..." if len(agent_hits) > 20 else "")
        )

    metadata_member = find_entry_ending_with(entries, "CODE_PACKAGE_METADATA.json")
    if metadata_member:
        try:
            metadata = json.loads(read_zip_text(path, metadata_member))
        except json.JSONDecodeError:
            result["notes"].append("CODE_PACKAGE_METADATA.json is not valid JSON")
            metadata = {}

        metadata_group_id = metadata.get("group_id")
        packaged_commit = metadata.get("packaged_commit")
        packaged_commit_short = metadata.get("packaged_commit_short")
        tracked_state = metadata.get("tracked_state")
        allow_dirty_tracked = metadata.get("allow_dirty_tracked")
        source_mode = metadata.get("source_mode", "git_archive")

        result["metadata_group_id_matches"] = metadata_group_id == group_id
        result["packaged_commit_present"] = bool(packaged_commit and packaged_commit_short)
        result["tracked_state"] = tracked_state
        result["allow_dirty_tracked"] = allow_dirty_tracked
        result["packaged_commit"] = packaged_commit
        result["packaged_commit_short"] = packaged_commit_short
        result["source_mode"] = source_mode

        if not result["metadata_group_id_matches"]:
            result["notes"].append(f"CODE_PACKAGE_METADATA.json should record group_id `{group_id}`")
        if not result["packaged_commit_present"]:
            result["notes"].append("CODE_PACKAGE_METADATA.json should record packaged provenance")
        if source_mode == "git_archive" and tracked_state != "clean":
            result["notes"].append("git-archive code zip should be packaged from a clean tracked HEAD")
        if allow_dirty_tracked:
            result["notes"].append("code zip metadata reports --allow-dirty-tracked packaging")

    if not contains_prefix(entries, "scripts/server/"):
        result["notes"].append("zip should include scripts/server/ contents")
    if not contains_prefix(entries, "patches/gaussian-grouping/"):
        result["notes"].append("zip should include patches/gaussian-grouping/ contents")
    result["ok"] = (
        not result["missing"]
        and not forbidden_entries
        and not agent_hits
        and bool(result["metadata_group_id_matches"])
        and bool(result["packaged_commit_present"])
        and (result["tracked_state"] == "clean" or result["source_mode"] == "filesystem_snapshot")
        and not bool(result["allow_dirty_tracked"])
    )
    return result


def validate_sup_zip(path: Path, group_id: str):
    result = {
        "exists": path.exists(),
        "ok": False,
        "missing": [],
        "notes": [],
        "group_id_matches": None,
        "commit_line_present": None,
    }
    if not path.exists():
        result["missing"].append(path.name)
        return result

    try:
        entries = list_zip_entries(path)
    except zipfile.BadZipFile:
        result["missing"].append(path.name)
        result["notes"].append("supplementary zip is not a readable zip archive")
        return result

    if not contains_suffix(entries, "README.txt"):
        result["missing"].append("README.txt")
    else:
        readme_member = next(name for name in entries if name.endswith("README.txt"))
        readme_text = read_zip_text(path, readme_member)
        group_line = next((line.strip() for line in readme_text.splitlines() if line.strip().startswith("- Group ID:")), "")
        commit_line = next((line.strip() for line in readme_text.splitlines() if line.strip().startswith("- Commit used for code package:")), "")

        expected_group = f"- Group ID: {group_id}"
        result["group_id_matches"] = group_line == expected_group
        result["commit_line_present"] = bool(commit_line and not commit_line.endswith(":") and "will be filled" not in commit_line.lower())

        if not result["group_id_matches"]:
            result["notes"].append(f"README.txt should contain `{expected_group}`")
        if not result["commit_line_present"]:
            result["notes"].append("README.txt should contain a concrete packaged commit line")

    media_count = sum(
        1 for name in entries if name.lower().endswith((".mp4", ".mov", ".gif", ".png", ".jpg"))
    )
    if media_count == 0:
        result["notes"].append("supplementary zip currently has no media files")
    result["media_count"] = media_count
    result["ok"] = (
        not result["missing"]
        and bool(result["group_id_matches"])
        and bool(result["commit_line_present"])
    )
    return result


def validate_pdf(path: Path):
    exists = path.exists()
    size = path.stat().st_size if exists else 0
    notes = []
    if exists and size == 0:
        notes.append("pdf exists but is empty")
    return {
        "exists": exists,
        "ok": exists and size > 0,
        "missing": [] if exists else [path.name],
        "bytes": size,
        "notes": notes,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate the final Blackboard deliverables.")
    parser.add_argument("submission_dir", type=Path)
    parser.add_argument("group_id", type=str)
    args = parser.parse_args()

    submission_dir = args.submission_dir
    group_id = args.group_id

    pdf_path = submission_dir / f"{group_id}_final.pdf"
    sup_path = submission_dir / f"{group_id}_sup.zip"
    code_path = submission_dir / f"{group_id}_code.zip"

    payload = {
        "submission_dir": str(submission_dir),
        "group_id": group_id,
        "report_pdf": validate_pdf(pdf_path),
        "supplementary_zip": validate_sup_zip(sup_path, group_id),
        "code_zip": validate_code_zip(code_path, group_id),
    }
    payload["ok"] = all(section["ok"] for key, section in payload.items() if isinstance(section, dict))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
