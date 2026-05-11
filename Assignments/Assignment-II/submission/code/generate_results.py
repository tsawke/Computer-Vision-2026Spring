from __future__ import annotations

import csv
from pathlib import Path

from path_utils import resolve_results_root
from pipeline import (
    BONUS_SCENES,
    DEFAULT_SCALE_FACTOR,
    create_overview_figure,
    default_notre_dame_paths,
    dump_summary_json,
    rerun_best_bonus_pair,
    result_prefix,
    run_pair_pipeline,
    save_pair_artifacts,
    sweep_scene_pairs,
)
from report_builder import build_markdown_report, build_pdf_report


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _clean_results_root(results_root: Path) -> None:
    generated_suffixes = {".csv", ".json", ".md", ".pdf", ".png"}
    for file_path in results_root.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in generated_suffixes:
            file_path.unlink()


def _ablation_variants() -> list[dict]:
    return [
        {
            "variant": "patch_ratio",
            "descriptor_mode": "patch",
            "enable_anms": False,
            "enable_geometric_verification": False,
        },
        {
            "variant": "sift_ratio",
            "descriptor_mode": "sift",
            "enable_anms": False,
            "enable_geometric_verification": False,
        },
        {
            "variant": "sift_anms",
            "descriptor_mode": "sift",
            "enable_anms": True,
            "enable_geometric_verification": False,
        },
        {
            "variant": "sift_anms_geo",
            "descriptor_mode": "sift",
            "enable_anms": True,
            "enable_geometric_verification": True,
        },
    ]


def main() -> None:
    results_root = resolve_results_root()
    _clean_results_root(results_root)
    image1_path, image2_path, eval_path = default_notre_dame_paths()

    benchmark_rows = []
    ablation_rows = []

    final_notre_dame = run_pair_pipeline(
        image1_path=image1_path,
        image2_path=image2_path,
        scene_name="Notre Dame",
        eval_path=eval_path,
        scale_factor=DEFAULT_SCALE_FACTOR,
        descriptor_mode="sift",
        enable_anms=True,
        enable_geometric_verification=True,
    )
    final_prefix = "notre_dame"
    final_artifacts = save_pair_artifacts(final_notre_dame, results_root, final_prefix)
    benchmark_rows.append(
        {
            "scene": "Notre Dame",
            "image1": image1_path.name,
            "image2": image2_path.name,
            "matches": int(final_notre_dame["matches"].shape[0]),
            "verified_match_count": int(final_notre_dame["verified_match_count"]),
            "mutual_match_count": int(final_notre_dame["mutual_match_count"]),
            "best_inlier_count": int(final_notre_dame["best_inlier_count"]),
            "verified_inlier_ratio": round(float(final_notre_dame["verified_inlier_ratio"]), 4),
            "accuracy": round(float(final_notre_dame["accuracy"]), 4) if final_notre_dame["accuracy"] is not None else "",
            "artifact_lines": final_artifacts["lines"],
            "artifact_eval": final_artifacts.get("eval", ""),
        }
    )

    for variant in _ablation_variants():
        result = run_pair_pipeline(
            image1_path=image1_path,
            image2_path=image2_path,
            scene_name="Notre Dame",
            eval_path=eval_path,
            scale_factor=DEFAULT_SCALE_FACTOR,
            descriptor_mode=variant["descriptor_mode"],
            enable_anms=variant["enable_anms"],
            enable_geometric_verification=variant["enable_geometric_verification"],
        )
        ablation_rows.append(
            {
                "variant": variant["variant"],
                "descriptor_mode": variant["descriptor_mode"],
                "enable_anms": variant["enable_anms"],
                "enable_geometric_verification": variant["enable_geometric_verification"],
                "matches": int(result["matches"].shape[0]),
                "verified_match_count": int(result["verified_match_count"]),
                "mutual_match_count": int(result["mutual_match_count"]),
                "best_inlier_count": int(result["best_inlier_count"]),
                "verified_inlier_ratio": round(float(result["verified_inlier_ratio"]), 4),
                "accuracy": round(float(result["accuracy"]), 4) if result["accuracy"] is not None else "",
            }
        )

    bonus_results = []
    for scene_name in BONUS_SCENES:
        coarse_result, _ = sweep_scene_pairs(scene_name)
        refined_result = rerun_best_bonus_pair(scene_name, coarse_result)
        if refined_result is None:
            continue

        prefix = result_prefix(scene_name, refined_result["image1_path"], refined_result["image2_path"])
        artifact_files = save_pair_artifacts(refined_result, results_root, prefix)
        bonus_entry = {
            "scene": scene_name,
            "image1": refined_result["image1_path"].name,
            "image2": refined_result["image2_path"].name,
            "matches": int(refined_result["matches"].shape[0]),
            "verified_match_count": int(refined_result["verified_match_count"]),
            "mutual_match_count": int(refined_result["mutual_match_count"]),
            "best_inlier_count": int(refined_result["best_inlier_count"]),
            "verified_inlier_ratio": float(refined_result["verified_inlier_ratio"]),
            "artifact_files": artifact_files,
        }
        bonus_results.append(bonus_entry)
        benchmark_rows.append(
            {
                "scene": scene_name,
                "image1": bonus_entry["image1"],
                "image2": bonus_entry["image2"],
                "matches": bonus_entry["matches"],
                "verified_match_count": bonus_entry["verified_match_count"],
                "mutual_match_count": bonus_entry["mutual_match_count"],
                "best_inlier_count": bonus_entry["best_inlier_count"],
                "verified_inlier_ratio": round(bonus_entry["verified_inlier_ratio"], 4),
                "accuracy": "",
                "artifact_lines": artifact_files["lines"],
                "artifact_eval": "",
            }
        )

    bonus_results.sort(key=lambda entry: (-entry["verified_inlier_ratio"], -entry["matches"], entry["scene"]))
    overview_name = create_overview_figure(bonus_results, results_root, "multi_scene_overview.png")

    benchmark_csv = results_root / "benchmark_summary.csv"
    ablation_csv = results_root / "ablation_summary.csv"
    _write_csv(benchmark_csv, benchmark_rows)
    _write_csv(ablation_csv, ablation_rows)

    summary = {
        "notre_dame": {
            "accuracy": float(final_notre_dame["accuracy"]) if final_notre_dame["accuracy"] is not None else None,
            "matches": int(final_notre_dame["matches"].shape[0]),
            "verified_match_count": int(final_notre_dame["verified_match_count"]),
            "mutual_match_count": int(final_notre_dame["mutual_match_count"]),
            "best_inlier_count": int(final_notre_dame["best_inlier_count"]),
            "verified_inlier_ratio": float(final_notre_dame["verified_inlier_ratio"]),
            "keypoints_image1": int(final_notre_dame["x1"].shape[0]),
            "keypoints_image2": int(final_notre_dame["x2"].shape[0]),
            "evaluated_matches": min(100, int(final_notre_dame["matches"].shape[0])),
            "artifact_files": final_artifacts,
        },
        "ablations": ablation_rows,
        "bonus_results": bonus_results,
    }
    dump_summary_json(summary, results_root)

    build_markdown_report(
        results_root=results_root,
        summary=summary,
        benchmark_csv_name=benchmark_csv.name,
        ablation_csv_name=ablation_csv.name,
        overview_name=overview_name,
    )
    build_pdf_report(results_root=results_root, summary=summary, overview_name=overview_name)


if __name__ == "__main__":
    main()
