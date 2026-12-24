import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - optional dependency path
    PdfReader = None


BASE_TEXT_TARGETS = [
    "README.md",
    "submission/report_draft.md",
    "submission/slides_draft.md",
    "submission/dist/cs308_gaussian_grouping_deck_draft.pdf",
]

PATTERNS = [
    re.compile(r"fill in", re.IGNORECASE),
    re.compile(r"fill member names?", re.IGNORECASE),
    re.compile(r"placeholder", re.IGNORECASE),
    re.compile(r"\bdraftgroup\b", re.IGNORECASE),
    re.compile(r"\bgroupid\b", re.IGNORECASE),
    re.compile(r"team names?\s*\+\s*SIDs?", re.IGNORECASE),
    re.compile(r"will be filled", re.IGNORECASE),
]


def final_metadata_group_id():
    metadata_path = Path("submission/final_metadata.json")
    if not metadata_path.exists():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8")).get("group_id")
    except json.JSONDecodeError:
        return None


def default_targets():
    targets = [Path(path) for path in BASE_TEXT_TARGETS]
    group_id = final_metadata_group_id()
    final_pdf = Path(f"submission/dist/{group_id}_final.pdf") if group_id else None
    final_sup = Path(f"submission/dist/{group_id}_sup.zip") if group_id else None

    if final_pdf and final_pdf.exists():
        targets.append(final_pdf)
    else:
        targets.append(Path("submission/dist/draftgroup_final.pdf"))

    if final_sup and final_sup.exists():
        targets.append(final_sup)
    else:
        targets.append(Path("submission/dist/draftgroup_sup.zip"))

    return targets


def audit_text(path: Path, text: str):
    findings = []
    for idx, line in enumerate(text.splitlines(), start=1):
        for pattern in PATTERNS:
            if pattern.search(line):
                findings.append(
                    {
                        "path": str(path),
                        "line": idx,
                        "pattern": pattern.pattern,
                        "snippet": line.strip(),
                    }
                )
    return findings


def audit_pdf(path: Path):
    if PdfReader is None:
        if shutil.which("pdftotext") is None:
            return [{"path": str(path), "error": "neither pypdf nor pdftotext is available"}]
        result = subprocess.run(
            ["pdftotext", str(path), "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            return [{"path": str(path), "error": result.stderr.strip() or "pdftotext failed"}]
        return audit_text(path, result.stdout)

    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return audit_text(path, text)


def audit_zip(path: Path):
    import zipfile

    findings = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            suffix = Path(name).suffix.lower()
            if suffix not in {".txt", ".md"}:
                continue
            text = zf.read(name).decode("utf-8", errors="replace")
            for finding in audit_text(Path(f"{path}:{name}"), text):
                findings.append(finding)
    return findings


def main():
    parser = argparse.ArgumentParser(
        description="Audit final-facing draft artifacts for unresolved placeholder text."
    )
    parser.add_argument("paths", nargs="*", help="Optional explicit paths to audit.")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    targets = [Path(p) for p in args.paths] if args.paths else default_targets()
    payload = {"targets": [str(p) for p in targets], "findings": [], "missing": []}

    for path in targets:
        if not path.exists():
            payload["missing"].append(str(path))
            continue

        suffix = path.suffix.lower()
        if suffix in {".md", ".txt", ".js", ".mjs"}:
            payload["findings"].extend(audit_text(path, path.read_text(encoding="utf-8")))
        elif suffix == ".pdf":
            payload["findings"].extend(audit_pdf(path))
        elif suffix == ".zip":
            payload["findings"].extend(audit_zip(path))

    payload["ok"] = not payload["findings"] and not payload["missing"]

    if args.as_json:
        print(json.dumps(payload, indent=2))
        sys.exit(0 if payload["ok"] else 1)

    if payload["missing"]:
        print("Missing targets:")
        for item in payload["missing"]:
            print(f"- {item}")

    if payload["findings"]:
        print("Placeholder findings:")
        for finding in payload["findings"]:
            if "error" in finding:
                print(f"- {finding['path']}: {finding['error']}")
                continue
            print(
                f"- {finding['path']}:{finding['line']} "
                f"[{finding['pattern']}] {finding['snippet']}"
            )
    else:
        print("No placeholder findings.")

    sys.exit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
