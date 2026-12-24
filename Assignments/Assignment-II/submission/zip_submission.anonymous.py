"""Package the final submission after results have already been generated."""

from __future__ import annotations

import zipfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
ARCHIVE_PATH = ROOT_DIR / "anonymous_cv_asn2_submission.zip"


def _should_skip(path: Path) -> bool:
    skip_names = {
        "__pycache__",
        ".ipynb_checkpoints",
        ".jupyter_config",
        ".jupyter_data",
        ".jupyter_runtime",
    }
    return any(part in skip_names for part in path.parts)


def main() -> None:
    if ARCHIVE_PATH.exists():
        ARCHIVE_PATH.unlink()

    include_paths = [ROOT_DIR / "code", ROOT_DIR / "results"]
    with zipfile.ZipFile(ARCHIVE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for include_path in include_paths:
            for file_path in include_path.rglob("*"):
                relative_path = file_path.relative_to(ROOT_DIR)
                if file_path.is_dir() or _should_skip(relative_path):
                    continue
                archive.write(file_path, relative_path)


if __name__ == "__main__":
    main()
