import argparse
import json
import re
from pathlib import Path

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - optional dependency path
    PdfReader = None


DEFAULT_SLIDES = Path("submission/slides_draft.md")
DEFAULT_MANIFEST = Path("submission/dist/artifact-build-manifest.json")
DEFAULT_DECK_PDF = Path("submission/dist/cs308_gaussian_grouping_deck_draft.pdf")

REQUIRED_SLIDE_HEADINGS = [f"## Slide {index} —" for index in range(1, 11)]

REQUIRED_REGEXES = [
    ("title subtitle", r"Reproduction, downstream editing, and a fair cross-view enhancement"),
    ("baseline figurines metric", r"figurines:\s*`0\.6880 / 0\.6681`"),
    ("baseline ramen metric", r"ramen:\s*`0\.7745 / 0\.6913`"),
    ("baseline teatime metric", r"teatime:\s*`0\.7073 / 0\.6690`"),
    ("failure-subset mean", r"subset mean IoU `0\.1104`"),
    ("h3 headline", r"failure-subset mean IoU `0\.1104 -> 0\.2640`"),
    ("h3 relative gain", r"relative gain `\+139\.1%`"),
    ("downstream bear result", r"`bear`: removal \+ inpaint complete"),
    ("downstream kitchen result", r"`kitchen`: removal complete"),
    ("custom-scene executed block", r"capture/COLMAP"),
    ("custom capture frame count", r"`213` sharp frames"),
    ("custom COLMAP ratio", r"ratio `1\.0000`"),
    ("custom pseudo-label coverage", r"masks on `206 / 213` frames"),
    ("custom 10k PSNR", r"final train PSNR `28\.05 dB`"),
    ("stage-5 asset", r"figures/stage5/h3_multiview/figurines_red_apple_union_all_views_grid\.png"),
    ("stage-4 asset", r"figures/stage4/bear/bear_before_after_grid\.png"),
    ("stage-6 3D output wording", r"10k render/segmentation video and red-can 3D removal video"),
    ("stage-6 artifact-limit wording", r"custom 3D removal works, but leaves local blur/hole artifacts"),
]

REQUIRED_RUN_IDS = [
    "R002",
    "R003",
    "R004",
    "R008",
    "R009",
    "R010",
    "R012",
    "R013",
]


def read_pdf_page_count(path: Path):
    if PdfReader is None:
        return None
    return len(PdfReader(str(path)).pages)


def main():
    parser = argparse.ArgumentParser(
        description="Check the checked-in slide draft and exported deck artifacts for the tracked readiness items we expect before final presentation."
    )
    parser.add_argument("slides_path", nargs="?", type=Path, default=DEFAULT_SLIDES)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--deck-pdf", type=Path, default=DEFAULT_DECK_PDF)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    slides_path = args.slides_path
    manifest_path = args.manifest_path
    deck_pdf_path = args.deck_pdf

    payload = {
        "slides_path": str(slides_path),
        "manifest_path": str(manifest_path),
        "deck_pdf_path": str(deck_pdf_path),
        "findings": [],
        "missing": [],
        "found_run_ids": [],
        "manifest_summary": {},
        "deck_pdf_pages": None,
    }

    if not slides_path.exists():
        payload["missing"].append(str(slides_path))
    if not manifest_path.exists():
        payload["missing"].append(str(manifest_path))
    if not deck_pdf_path.exists():
        payload["missing"].append(str(deck_pdf_path))

    if not payload["missing"]:
        slides_text = slides_path.read_text(encoding="utf-8")

        for heading in REQUIRED_SLIDE_HEADINGS:
            if heading not in slides_text:
                payload["findings"].append({"label": "missing slide heading", "expected": heading})

        for label, pattern in REQUIRED_REGEXES:
            if not re.search(pattern, slides_text, re.MULTILINE):
                payload["findings"].append({"label": label, "expected": pattern})

        found_run_ids = sorted(set(re.findall(r"\bR\d{3}\b", slides_text)))
        payload["found_run_ids"] = found_run_ids
        for run_id in REQUIRED_RUN_IDS:
            if run_id not in found_run_ids:
                payload["findings"].append({"label": "missing slide run-id anchor", "expected": run_id})

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        slide_count = manifest.get("slideCount")
        preview_paths = manifest.get("previewPaths", [])
        layout_results = manifest.get("layoutResults", [])
        slides = manifest.get("slides", [])
        contact_sheet = manifest.get("contactSheet")
        output_path = manifest.get("output")

        payload["manifest_summary"] = {
            "slideCount": slide_count,
            "previewCount": len(preview_paths),
            "layoutCount": len(layout_results),
            "slideEntries": len(slides),
            "output": output_path,
            "contactSheet": contact_sheet,
        }

        if slide_count != 10:
            payload["findings"].append({"label": "manifest slideCount", "expected": 10})
        if len(preview_paths) != 10:
            payload["findings"].append({"label": "manifest preview count", "expected": 10})
        if len(layout_results) != 10:
            payload["findings"].append({"label": "manifest layout count", "expected": 10})
        if len(slides) != 10:
            payload["findings"].append({"label": "manifest slide entry count", "expected": 10})

        for label, candidate in [
            ("manifest output", output_path),
            ("manifest contact sheet", contact_sheet),
        ]:
            if not candidate or not Path(candidate).exists():
                payload["findings"].append({"label": label, "expected": "existing path"})

        for label, collection, key in [
            ("preview path", preview_paths, None),
            ("layout path", layout_results, "layoutPath"),
        ]:
            for item in collection:
                path_value = item if key is None else item.get(key)
                if not path_value or not Path(path_value).exists():
                    payload["findings"].append({"label": label, "expected": path_value or "existing path"})

        deck_pdf_pages = read_pdf_page_count(deck_pdf_path)
        payload["deck_pdf_pages"] = deck_pdf_pages
        if deck_pdf_pages is not None and deck_pdf_pages != 10:
            payload["findings"].append({"label": "deck PDF page count", "expected": 10})

    payload["ok"] = not payload["missing"] and not payload["findings"]

    if args.as_json:
        print(json.dumps(payload, indent=2))
        raise SystemExit(0 if payload["ok"] else 1)

    if payload["missing"]:
        print("Missing slide-readiness inputs:")
        for item in payload["missing"]:
            print(f"- {item}")
    elif payload["findings"]:
        print("Slide readiness findings:")
        for finding in payload["findings"]:
            print(f"- {finding['label']}: expected {finding['expected']}")
    else:
        print("Slide readiness checks passed.")

    if payload["found_run_ids"]:
        print(f"Run IDs found: {', '.join(payload['found_run_ids'])}")
    if payload["manifest_summary"]:
        summary = payload["manifest_summary"]
        print(
            "Manifest summary: "
            f"slideCount={summary['slideCount']}, "
            f"previewCount={summary['previewCount']}, "
            f"layoutCount={summary['layoutCount']}, "
            f"slideEntries={summary['slideEntries']}"
        )
    if payload["deck_pdf_pages"] is not None:
        print(f"Deck PDF pages: {payload['deck_pdf_pages']}")

    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
