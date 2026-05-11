from __future__ import annotations

from pathlib import Path
from typing import Iterable


def _iter_candidate_roots(start: Path) -> Iterable[Path]:
    start = start.resolve()
    yield start
    yield from start.parents


def _looks_like_assignment_data(data_root: Path) -> bool:
    return data_root.is_dir() and (data_root / "Notre Dame").is_dir()


def find_assignment_root(reference: Path | None = None) -> Path:
    """Locate the Assignment-II root from a working directory or file path."""
    reference = (reference or Path(__file__)).resolve()
    if reference.is_file():
        reference = reference.parent

    for candidate in _iter_candidate_roots(reference):
        if _looks_like_assignment_data(candidate / "data"):
            return candidate

    raise FileNotFoundError(
        "Could not locate the Assignment-II root. Expected a parent folder with "
        "a 'data/Notre Dame/' directory."
    )


def resolve_data_root(reference: Path | None = None) -> Path:
    assignment_root = find_assignment_root(reference)
    data_root = assignment_root / "data"
    if not data_root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_root}")
    return data_root


def resolve_submission_root(reference: Path | None = None) -> Path:
    assignment_root = find_assignment_root(reference)
    submission_root = assignment_root / "submission"
    submission_root.mkdir(parents=True, exist_ok=True)
    return submission_root


def resolve_code_root(reference: Path | None = None) -> Path:
    submission_root = resolve_submission_root(reference)
    code_root = submission_root / "code"
    code_root.mkdir(parents=True, exist_ok=True)
    return code_root


def resolve_results_root(reference: Path | None = None) -> Path:
    submission_root = resolve_submission_root(reference)
    results_root = submission_root / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    return results_root


def resolve_scene_dir(scene_name: str, reference: Path | None = None) -> Path:
    scene_dir = resolve_data_root(reference) / scene_name
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"Scene directory not found: {scene_dir}")
    return scene_dir


def resolve_eval_file(scene_name: str, reference: Path | None = None) -> Path | None:
    scene_dir = resolve_scene_dir(scene_name, reference)
    candidates = sorted(scene_dir.glob("*_to_*.pkl")) + sorted(scene_dir.glob("*_to_*.mat"))
    return candidates[0] if candidates else None


def relative_to_submission(path: Path, reference: Path | None = None) -> Path:
    submission_root = resolve_submission_root(reference)
    return path.resolve().relative_to(submission_root.resolve())
