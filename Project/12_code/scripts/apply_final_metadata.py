import argparse
import json
import re
import subprocess
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_against(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else (root / path)


def load_metadata(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    members = payload.get("members", [])
    if not members:
        raise SystemExit("metadata must include a non-empty `members` array")

    required_member_keys = {"name", "sid", "tasks", "evidence", "percent"}
    for idx, member in enumerate(members, start=1):
        missing = sorted(required_member_keys - set(member))
        if missing:
            raise SystemExit(f"member #{idx} is missing keys: {', '.join(missing)}")

    percent_sum = sum(float(member["percent"]) for member in members)
    if abs(percent_sum - 100.0) > 1e-6:
        raise SystemExit(f"member percentages must sum to 100, got {percent_sum}")

    return payload


def git_head_short() -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root()), "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def team_display(metadata):
    if metadata.get("team_display"):
        return metadata["team_display"]
    return ", ".join(f"{member['name']} ({member['sid']})" for member in metadata["members"])


def slides_footer(metadata):
    return metadata.get("slides_footer") or team_display(metadata)


def js_string_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def render_report_contributions(metadata):
    lines = [
        "## Contributions",
        "",
        "The contribution percentages below sum to `100` and should match the final commit / run history.",
        "",
        "| Member (SID) | Tasks actually done | % |",
        "|---|---|---:|",
    ]
    for member in metadata["members"]:
        lines.append(
            f"| {member['name']} ({member['sid']}) | {member['tasks']} | {member['percent']} |"
        )
    return "\n".join(lines) + "\n"


def render_contribution_log_table(metadata):
    lines = [
        "## Final contribution table",
        "",
        "| Member (SID) | Tasks actually done | % |",
        "|--------------|---------------------|---|",
    ]
    for member in metadata["members"]:
        lines.append(f"| {member['name']} ({member['sid']}) | {member['tasks']} | {member['percent']} |")
    return "\n".join(lines) + "\n"


def replace_single(pattern: str, repl: str, text: str, label: str) -> str:
    updated, count = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"expected to replace exactly one `{label}` block")
    return updated


def apply_readme(root: Path, metadata):
    path = root / "README.md"
    text = path.read_text(encoding="utf-8")
    updated = replace_single(
        r"^Team: .*$",
        f"Team: {team_display(metadata)} · Report due **2026-06-21 EOD** · Presentation **2026-06-21 14:00–16:00** (15 min + 3 min Q&A)",
        text,
        "README team line",
    )
    path.write_text(updated, encoding="utf-8")


def apply_report(root: Path, metadata):
    path = root / "submission" / "report_draft.md"
    text = path.read_text(encoding="utf-8")
    text = replace_single(r"^Team: .*$", f"Team: {team_display(metadata)}", text, "report team line")
    text = replace_single(
        r"(?s)^## Contributions\n.*\Z",
        render_report_contributions(metadata),
        text,
        "report contributions section",
    )
    path.write_text(text, encoding="utf-8")


def apply_slides(root: Path, metadata):
    path = root / "submission" / "slides_draft.md"
    text = path.read_text(encoding="utf-8")
    text = replace_single(
        r"(?m)^Footer:\n- .*$",
        f"Footer:\n- {slides_footer(metadata)}",
        text,
        "slides footer block",
    )
    path.write_text(text, encoding="utf-8")


def apply_deck_title_slide(root: Path, metadata):
    path = (
        root
        / "outputs"
        / "manual-20260614-h5deck"
        / "presentations"
        / "h5-slides-draft"
        / "slides"
        / "slide-01.mjs"
    )
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    footer = js_string_escape(slides_footer(metadata))
    replacement = (
        'text: "Team: '
        + footer
        + '\\nTopic 5 · Gaussian Grouping continuation mode",'
    )
    pattern = re.compile(r'text: "Team: .*?\\nTopic 5 · Gaussian Grouping continuation mode",', flags=re.MULTILINE)
    text, count = pattern.subn(lambda _match: replacement, text, count=1)
    if count != 1:
        raise SystemExit("expected to replace exactly one `deck title-slide team block` block")
    path.write_text(text, encoding="utf-8")


def apply_contribution_log(root: Path, metadata):
    path = root / "contribution_log.md"
    text = path.read_text(encoding="utf-8")
    text = replace_single(
        r"(?s)^## Final contribution table.*\Z",
        render_contribution_log_table(metadata),
        text,
        "contribution log final table",
    )
    path.write_text(text, encoding="utf-8")


def apply_sup_readme(root: Path, metadata, commit_sha: str):
    path = root / "outputs" / "manual-20260614-h5deck" / "sup_src" / "README.txt"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    text = replace_single(r"^\s*- Group ID:.*$", f"   - Group ID: {metadata['group_id']}", text, "sup README group id")
    text = replace_single(
        r"^\s*- Commit used for code package:.*$",
        f"   - Commit used for code package: {commit_sha}",
        text,
        "sup README commit",
    )
    path.write_text(text, encoding="utf-8")


def rebuild_report_pdf(root: Path):
    output_path = root / "submission" / "dist" / "draftgroup_final.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "bash",
            str(repo_root() / "scripts" / "export_report_pdf.sh"),
            str(root / "submission" / "report_draft.md"),
            str(output_path),
        ],
        check=True,
    )


def rebuild_deck(root: Path):
    subprocess.run(
        [
            "bash",
            str(repo_root() / "scripts" / "rebuild_draft_deck.sh"),
            str(root / "outputs" / "manual-20260614-h5deck" / "presentations" / "h5-slides-draft"),
            str(root / "submission" / "dist" / "cs308_gaussian_grouping_deck_draft.pptx"),
            str(root / "submission" / "dist" / "cs308_gaussian_grouping_deck_draft.pdf"),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Apply final team/group metadata to tracked draft files.")
    parser.add_argument("metadata_json", type=Path)
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=repo_root(),
        help="Root containing README.md / submission/ / contribution_log.md / outputs/...",
    )
    parser.add_argument("--rebuild-report-pdf", action="store_true")
    parser.add_argument("--rebuild-deck", action="store_true")
    args = parser.parse_args()

    root = args.workspace_root.resolve()
    metadata_path = resolve_against(root, args.metadata_json).resolve()
    metadata = load_metadata(metadata_path)
    commit_sha = git_head_short()

    apply_readme(root, metadata)
    apply_report(root, metadata)
    apply_slides(root, metadata)
    apply_deck_title_slide(root, metadata)
    apply_contribution_log(root, metadata)
    apply_sup_readme(root, metadata, commit_sha)

    if args.rebuild_report_pdf:
        rebuild_report_pdf(root)
    if args.rebuild_deck:
        rebuild_deck(root)

    print(
        json.dumps(
            {
                "workspace_root": str(root),
                "metadata_json": str(metadata_path),
                "group_id": metadata["group_id"],
                "commit": commit_sha,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
