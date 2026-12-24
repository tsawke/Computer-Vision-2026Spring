import argparse
import json
from pathlib import Path

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None

from apply_final_metadata import (
    git_head_short,
    load_metadata,
    render_contribution_log_table,
    render_report_contributions,
    slides_footer,
    team_display,
)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def read_pdf_text(path: Path) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf not available")
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def resolve_against(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else (root / path)


def ensure_contains(findings, path: Path, haystack: str, needle: str, label: str):
    if needle not in haystack:
        findings.append({"path": str(path), "label": label, "expected": needle})


def main():
    parser = argparse.ArgumentParser(description="Verify that applied final metadata is consistent across draft sources/artifacts.")
    parser.add_argument("metadata_json", type=Path)
    parser.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    root = args.workspace_root.resolve()
    metadata_path = resolve_against(root, args.metadata_json).resolve()
    metadata = load_metadata(metadata_path)
    commit_sha = git_head_short()
    findings = []
    notes = []
    missing = []

    expected_team = team_display(metadata)
    expected_footer = slides_footer(metadata)
    expected_report_contrib = render_report_contributions(metadata)
    expected_log_table = render_contribution_log_table(metadata)

    readme_path = root / "README.md"
    report_path = root / "submission" / "report_draft.md"
    slides_path = root / "submission" / "slides_draft.md"
    deck_title_path = root / "outputs" / "manual-20260614-h5deck" / "presentations" / "h5-slides-draft" / "slides" / "slide-01.mjs"
    contrib_log_path = root / "contribution_log.md"
    sup_readme_path = root / "outputs" / "manual-20260614-h5deck" / "sup_src" / "README.txt"
    report_pdf_path = root / "submission" / "dist" / "draftgroup_final.pdf"
    deck_pdf_path = root / "submission" / "dist" / "cs308_gaussian_grouping_deck_draft.pdf"

    required_paths = [
        readme_path,
        report_path,
        slides_path,
        deck_title_path,
        contrib_log_path,
        sup_readme_path,
        report_pdf_path,
        deck_pdf_path,
    ]
    for path in required_paths:
        if not path.exists():
            missing.append(str(path))

    if not missing:
        readme_text = read_text(readme_path)
        ensure_contains(findings, readme_path, readme_text, f"Team: {expected_team}", "README team line")

        report_text = read_text(report_path)
        ensure_contains(findings, report_path, report_text, f"Team: {expected_team}", "report team line")
        ensure_contains(findings, report_path, report_text, expected_report_contrib.strip(), "report contributions section")

        slides_text = read_text(slides_path)
        ensure_contains(findings, slides_path, slides_text, f"- {expected_footer}", "slides footer")

        deck_title_text = read_text(deck_title_path)
        ensure_contains(
            findings,
            deck_title_path,
            deck_title_text,
            f'text: "Team: {expected_footer}\\nTopic 5 · Gaussian Grouping continuation mode",',
            "deck title slide team block",
        )

        contrib_text = read_text(contrib_log_path)
        ensure_contains(findings, contrib_log_path, contrib_text, expected_log_table.strip(), "contribution log final table")

        sup_readme_text = read_text(sup_readme_path)
        ensure_contains(findings, sup_readme_path, sup_readme_text, f"- Group ID: {metadata['group_id']}", "supplementary README group id")
        ensure_contains(findings, sup_readme_path, sup_readme_text, f"- Commit used for code package: {commit_sha}", "supplementary README commit")

        try:
            report_pdf_text = read_pdf_text(report_pdf_path)
            for member in metadata["members"]:
                ensure_contains(findings, report_pdf_path, report_pdf_text, member["name"], f"report PDF member {member['name']}")
        except Exception as exc:  # pragma: no cover
            findings.append({"path": str(report_pdf_path), "label": "report PDF text extraction", "expected": str(exc)})

        try:
            deck_pdf_text = read_pdf_text(deck_pdf_path)
            if deck_pdf_text.strip():
                for member in metadata["members"]:
                    ensure_contains(findings, deck_pdf_path, deck_pdf_text, member["name"], f"deck PDF member {member['name']}")
            else:
                notes.append(
                    {
                        "path": str(deck_pdf_path),
                        "label": "deck PDF text extraction",
                        "note": "deck PDF is image-backed; source slide checks remain authoritative",
                    }
                )
        except Exception as exc:  # pragma: no cover
            notes.append({"path": str(deck_pdf_path), "label": "deck PDF text extraction", "note": str(exc)})

    payload = {
        "workspace_root": str(root),
        "metadata_json": str(metadata_path),
        "missing": missing,
        "findings": findings,
        "notes": notes,
        "ok": not missing and not findings,
    }

    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        if missing:
            print("Missing paths:")
            for item in missing:
                print(f"- {item}")
        if findings:
            print("Metadata consistency findings:")
            for finding in findings:
                print(f"- {finding['path']} [{finding['label']}] expected to contain: {finding['expected']}")
        if notes:
            print("Metadata consistency notes:")
            for note in notes:
                print(f"- {note['path']} [{note['label']}] {note['note']}")
        if not missing and not findings:
            print("Metadata consistency checks passed.")

    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
