import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


def run_json(script_path: Path, args):
    cmd = [sys.executable, str(script_path), *args, "--json"]
    result = subprocess.run(cmd, cwd=ROOT_DIR, capture_output=True, text=True)
    stdout = result.stdout.strip()
    if not stdout:
        raise SystemExit(f"{script_path.name} produced no JSON output")
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"Failed to parse JSON from {script_path.name}: {exc}\nstdout was:\n{stdout}\nstderr was:\n{result.stderr}"
        ) from exc
    return result.returncode, payload


def tracked_status():
    result = subprocess.run(
        ["git", "status", "--short", "--untracked-files=no"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    return [line for line in result.stdout.splitlines() if line.strip()]


def head_commit():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def is_expected_placeholder(finding):
    path = finding.get("path", "")
    pattern = finding.get("pattern", "")

    if path == "README.md":
        return pattern == "fill in"
    if path == "submission/report_draft.md":
        return pattern in {"fill in", "placeholder"}
    if path == "submission/slides_draft.md":
        return pattern == r"team names?\s*\+\s*SIDs?"
    if path.endswith("/slides/slide-01.mjs"):
        return pattern == "fill member names?"
    if path == "submission/dist/draftgroup_final.pdf":
        return pattern in {"fill in", "placeholder"}
    if path == "submission/dist/draftgroup_sup.zip:README.txt":
        return pattern == r"\bdraftgroup\b"
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Run the tracked H5 current-draft checks and verify that only the expected external placeholders remain."
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    report_code, report_payload = run_json(ROOT_DIR / "scripts" / "check_report_readiness.py", [])
    slide_code, slide_payload = run_json(ROOT_DIR / "scripts" / "check_slide_readiness.py", [])
    audit_code, audit_payload = run_json(ROOT_DIR / "scripts" / "audit_final_placeholders.py", [])
    validate_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts" / "validate_submission.py"),
        "submission/dist",
        "draftgroup",
    ]
    validate_result = subprocess.run(
        validate_cmd, cwd=ROOT_DIR, capture_output=True, text=True, check=False
    )
    try:
        validate_payload = json.loads(validate_result.stdout)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"Failed to parse JSON from validate_submission.py: {exc}\nstdout was:\n{validate_result.stdout}\nstderr was:\n{validate_result.stderr}"
        ) from exc

    findings = audit_payload.get("findings", [])
    expected_findings = [finding for finding in findings if is_expected_placeholder(finding)]
    unexpected_findings = [finding for finding in findings if not is_expected_placeholder(finding)]
    tracked_dirty = tracked_status()
    current_head_commit = head_commit()
    code_zip_payload = validate_payload.get("code_zip", {})
    code_zip_commit = code_zip_payload.get("packaged_commit")
    code_zip_source_mode = code_zip_payload.get("source_mode")
    code_zip_commit_matches_head = (
        bool(code_zip_commit and code_zip_commit == current_head_commit)
        or code_zip_source_mode == "filesystem_snapshot"
    )

    payload = {
        "tracked_dirty": tracked_dirty,
        "head_commit": current_head_commit,
        "report_readiness": {
            "returncode": report_code,
            "ok": report_payload.get("ok", False),
            "found_run_ids": report_payload.get("found_run_ids", []),
        },
        "slide_readiness": {
            "returncode": slide_code,
            "ok": slide_payload.get("ok", False),
            "found_run_ids": slide_payload.get("found_run_ids", []),
            "manifest_summary": slide_payload.get("manifest_summary", {}),
            "deck_pdf_pages": slide_payload.get("deck_pdf_pages"),
        },
        "submission_validation": {
            "returncode": validate_result.returncode,
            "ok": validate_payload.get("ok", False),
            "code_zip_commit_matches_head": code_zip_commit_matches_head,
            "payload": validate_payload,
        },
        "placeholder_audit": {
            "returncode": audit_code,
            "missing": audit_payload.get("missing", []),
            "expected_findings": expected_findings,
            "unexpected_findings": unexpected_findings,
        },
    }

    payload["ok"] = (
        payload["report_readiness"]["ok"]
        and payload["slide_readiness"]["ok"]
        and payload["submission_validation"]["ok"]
        and payload["submission_validation"]["code_zip_commit_matches_head"]
        and not payload["tracked_dirty"]
        and not payload["placeholder_audit"]["missing"]
        and not payload["placeholder_audit"]["unexpected_findings"]
    )

    if args.as_json:
        print(json.dumps(payload, indent=2))
        raise SystemExit(0 if payload["ok"] else 1)

    if payload["ok"]:
        print("H5 draft readiness checks passed.")
        print("Only the expected external placeholder blockers remain in the current draft workspace.")
    else:
        print("H5 draft readiness findings:")
        if payload["tracked_dirty"]:
            print("- tracked files are dirty; commit checkpoint changes and rebuild `submission/dist/draftgroup_code.zip` from HEAD before expecting the draft preflight to go green")
        if not payload["report_readiness"]["ok"]:
            print("- report readiness check failed")
        if not payload["slide_readiness"]["ok"]:
            print("- slide readiness check failed")
        if not payload["submission_validation"]["ok"]:
            print("- submission validation failed")
        elif not payload["submission_validation"]["code_zip_commit_matches_head"]:
            print("- draft code zip commit does not match current HEAD; rebuild `submission/dist/draftgroup_code.zip` from this checkpoint")
        if payload["placeholder_audit"]["missing"]:
            print("- placeholder audit has missing targets:")
            for item in payload["placeholder_audit"]["missing"]:
                print(f"  - {item}")
        if payload["placeholder_audit"]["unexpected_findings"]:
            print("- placeholder audit found unexpected blockers:")
            for finding in payload["placeholder_audit"]["unexpected_findings"]:
                print(
                    f"  - {finding['path']} [{finding.get('pattern', 'n/a')}] "
                    f"{finding.get('snippet', '')}"
                )

    print(
        f"Expected placeholder blockers: {len(payload['placeholder_audit']['expected_findings'])}"
    )
    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
