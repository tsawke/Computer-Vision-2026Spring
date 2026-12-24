import argparse
import json
import re
from pathlib import Path


DEFAULT_REPORT = Path("submission/report_draft.md")

REQUIRED_HEADINGS = [
    "## 1. Introduction",
    "## 2. Related Work",
    "## 3. Method",
    "## 4. Experiments",
    "## 5. Conclusion",
    "## References",
    "## Contributions",
]

REQUIRED_REGEXES = [
    ("baseline table", r"Table 1\.\s+Baseline reproduction"),
    ("enhancement table", r"Table 2\.\s+Cross-view object-ID aggregation"),
    ("full-scene table", r"Table 3\.\s+Full-scene effect"),
    ("custom contact-sheet figure asset", r"stage6_custom/custom_capture_contact_sheet\.png"),
    ("custom COLMAP figure asset", r"stage6_custom/custom_colmap_reconstruction_status\.png"),
    ("custom 3D segmentation figure asset", r"stage6_custom/custom_3d_training_segmentation_grid\.png"),
    ("custom 3D removal figure asset", r"stage6_custom/custom_3d_removal_before_after_grid\.png"),
    ("stage-5 qualitative figure asset", r"stage5/h3_multiview/figurines_red_apple_union_all_views_grid\.png"),
    ("stage-4 qualitative figure asset", r"stage4/bear/bear_before_after_grid\.png"),
    ("metrics section", r"### 4\.3 Metrics"),
    ("results section", r"### 4\.4 Experimental Design and Results"),
    ("failure analysis section", r"#### 4\.4\.7 Failure Analysis"),
    ("cookies ablation figure asset", r"stage5/h3_multiview/teatime_cookies_union_all_views_grid\.png"),
    ("spoon ablation figure asset", r"stage5/h3_multiview/teatime_spoon_union_all_views_grid\.png"),
    ("custom pipeline figure asset", r"stage6_custom/custom_pipeline_actual\.png"),
    ("limitations discussion", r"\blimitation\b"),
]

REQUIRED_RUN_IDS = [
    "R002",
    "R003",
    "R004",
    "R006",
    "R007",
    "R008",
    "R009",
    "R010",
    "R012",
    "R013",
]

REQUIRED_REFERENCE_IDS = [f"[R{i}]" for i in range(1, 10)]


def main():
    parser = argparse.ArgumentParser(
        description="Check the report draft for the tracked structural/readiness items we expect before final submission."
    )
    parser.add_argument("report_path", nargs="?", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    report_path = args.report_path
    payload = {
        "report_path": str(report_path),
        "findings": [],
        "missing": [],
        "found_run_ids": [],
        "found_reference_ids": [],
    }

    if not report_path.exists():
        payload["missing"].append(str(report_path))
        payload["ok"] = False
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Missing report: {report_path}")
        raise SystemExit(1)

    text = report_path.read_text(encoding="utf-8")

    for heading in REQUIRED_HEADINGS:
        if heading not in text:
            payload["findings"].append({"label": "missing heading", "expected": heading})

    for label, pattern in REQUIRED_REGEXES:
        if not re.search(pattern, text, re.MULTILINE):
            payload["findings"].append({"label": label, "expected": pattern})

    found_run_ids = sorted(set(re.findall(r"\bR\d{3}\b", text)))
    payload["found_run_ids"] = found_run_ids
    for run_id in REQUIRED_RUN_IDS:
        if run_id not in found_run_ids:
            payload["findings"].append({"label": "missing run-id anchor", "expected": run_id})

    found_reference_ids = sorted(set(re.findall(r"\[R\d+\]", text)))
    payload["found_reference_ids"] = found_reference_ids
    for ref_id in REQUIRED_REFERENCE_IDS:
        if ref_id not in found_reference_ids:
            payload["findings"].append({"label": "missing reference id", "expected": ref_id})

    payload["ok"] = not payload["findings"] and not payload["missing"]

    if args.as_json:
        print(json.dumps(payload, indent=2))
        raise SystemExit(0 if payload["ok"] else 1)

    if payload["findings"]:
        print("Report readiness findings:")
        for finding in payload["findings"]:
            print(f"- {finding['label']}: expected {finding['expected']}")
    else:
        print("Report readiness checks passed.")

    print(f"Run IDs found: {', '.join(payload['found_run_ids']) or '(none)'}")
    print(f"Reference IDs found: {', '.join(payload['found_reference_ids']) or '(none)'}")
    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
