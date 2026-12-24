"""Package Assignment III submission."""

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "anonymous_cv_asn3_submission.zip"
SKIP = {"__pycache__", ".ipynb_checkpoints"}

def main():
    if ARCHIVE.exists():
        ARCHIVE.unlink()
    pdf_override = ROOT / "results" / "writeup_latest.pdf"
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as z:
        for base in [ROOT / "code", ROOT / "results"]:
            for path in base.rglob("*"):
                rel = path.relative_to(ROOT)
                if path.is_dir() or any(part in SKIP for part in rel.parts):
                    continue
                if "data" in rel.parts or "original_files" in rel.parts:
                    continue
                if rel.suffix == ".log":
                    continue
                if rel.as_posix() == "results/writeup_latest.pdf":
                    continue
                if rel.as_posix() == "results/writeup.pdf" and pdf_override.exists():
                    z.write(pdf_override, rel)
                else:
                    z.write(path, rel)

if __name__ == "__main__":
    main()
