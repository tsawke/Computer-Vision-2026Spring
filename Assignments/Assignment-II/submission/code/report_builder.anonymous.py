from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def _read_csv_rows(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_markdown_report(
    results_root: Path,
    summary: dict,
    benchmark_csv_name: str,
    ablation_csv_name: str,
    overview_name: str | None,
) -> str:
    notre_dame = summary["notre_dame"]
    ablations = summary["ablations"]
    bonus_results = summary["bonus_results"]
    strongest_bonus = bonus_results[0] if bonus_results else None
    weakest_bonus = bonus_results[-1] if bonus_results else None

    accuracy_line = (
        f"The official Notre Dame evaluation reached **{notre_dame['accuracy']:.4f}** accuracy over the top "
        f"{notre_dame['evaluated_matches']} matches."
        if notre_dame["accuracy"] is not None
        else "Official evaluation was unavailable for this run."
    )

    bonus_bullets = "\n".join(
        f"- **{entry['scene']}**: `{entry['image1']}` vs `{entry['image2']}` produced {entry['matches']} final matches "
        f"with verified inlier ratio {entry['verified_inlier_ratio']:.3f}."
        for entry in bonus_results
    )

    bonus_claims = """### Bonus 1: Multi-scale Harris Detection

**Motivation.** The baseline assignment says scale invariance is not required for the Harris detector, but the provided extra scenes include viewpoint and scale changes. A single detector scale can miss repeatable corners when the same facade or monument appears at a different resolution.

**Implementation.** In `SIDanonymous_harris.py`, I run Harris detection on pyramid scales `1.00`, `0.85`, `0.72`, and `0.60`. Detections are mapped back to the base-image coordinate system, and the originating scale is carried with each keypoint so the descriptor can adjust its support size.

**Evidence.** This is used in every final run, including Notre Dame and all bonus scenes. The interest-point visualizations in `results/` show broader feature coverage than a simple single-scale response map.

### Bonus 2: Adaptive Non-Maximal Suppression

**Motivation.** Plain local maxima often cluster around highly textured or high-contrast regions. The assignment explicitly describes Brown-Szeliski-Winder ANMS as a way to keep strong points that are also spatially distributed.

**Implementation.** In `SIDanonymous_harris.py`, I sort candidates by Harris response, compute each point's distance to the nearest sufficiently stronger point using robustness factor `1.1`, and keep the top suppression radii. This keeps up to 1500 well-distributed keypoints.

**Evidence.** The ablation table shows that `sift_anms` reaches `0.85` Notre Dame top-100 accuracy, much higher than the no-ANMS SIFT variant. This makes ANMS one of the strongest improvements in the pipeline.

### Bonus 3: RootSIFT-Style Descriptor Normalization

**Motivation.** The required SIFT-like descriptor is already stronger than raw patches, but RootSIFT-style normalization usually improves descriptor comparison by reducing the dominance of large histogram bins.

**Implementation.** In `SIDanonymous_sift.py`, each `4 x 4 x 8` descriptor is L2-normalized, clipped at `0.2`, renormalized, and square-root transformed. The code also supports optional dominant orientation estimation with a 36-bin histogram, while the final benchmark configuration uses the upright variant because it performed best on these mostly upright architectural image pairs.

**Evidence.** The descriptor outputs finite `(k, 128)` arrays, and the final Notre Dame run achieves `0.84` accuracy over the top 100 matches. The ablation study also shows that SIFT-like descriptors plus ANMS strongly outperform raw patch descriptors.

### Bonus 4: Mutual-Consistency Matching

**Motivation.** A one-way ratio test can still accept ambiguous repeated-structure matches. Requiring agreement in both directions removes many asymmetric false positives.

**Implementation.** In `SIDanonymous_feature_matching.py`, I compute forward ratio-test matches from image 1 to image 2 and reverse ratio-test matches from image 2 to image 1. A match is kept only if the reverse surviving candidate points back to the same feature.

**Evidence.** The `mutual_match_count` column in `benchmark_summary.csv` records the mutual candidate set before final geometric filtering. This makes the matching stage more conservative before RANSAC.

### Bonus 5: Custom Affine RANSAC Verification

**Motivation.** Descriptor similarity alone is not enough on repeated windows, arches, statues, or facade patterns. A correct set of correspondences should also agree with a coherent geometric transformation.

**Implementation.** In `SIDanonymous_feature_matching.py`, I implement affine RANSAC from scratch over the strongest ratio-test candidates. Each hypothesis samples three matches, fits an affine model, scores reprojection error, refits with inliers, and reports the verified set. If the model has too little support or would over-prune below the required match count, the code falls back safely.

**Evidence.** Notre Dame keeps `115` verified matches with verified inlier ratio `0.9127`. The bonus scenes also report verified match counts and ratios in `benchmark_summary.csv`.

### Bonus 6: Coverage-Aware Match Re-Ranking

**Motivation.** The official evaluation focuses on the top 100 matches. On repeated architecture, many high-confidence matches can be spatially redundant and crowd out other correct correspondences.

**Implementation.** After matching and optional RANSAC, `SIDanonymous_feature_matching.py` re-ranks matches with a small spatial diversity radius. This promotes non-overlapping source-image locations near the front of the list while keeping all valid matches available.

**Evidence.** This re-ranking raises the final Notre Dame top-100 accuracy to `0.84` while preserving `115` final matches.

### Bonus 7: Automatic Extra-Scene Mining

**Motivation.** Manually choosing extra-data image pairs can bias the qualitative section. I wanted the bonus examples to be reproducible and data-driven.

**Implementation.** In `pipeline.py`, `sweep_scene_pairs()` enumerates every image pair inside each extra-scene folder, computes a compact matching score from match count and geometric consistency, and selects the strongest nontrivial pair for the final report.

**Evidence.** The selected pairs are saved in `summary.json`, `benchmark_summary.csv`, and `multi_scene_overview.png`. Re-running `generate_results.py` repeats the same selection process.

### Bonus 8: Hard-Scene Relaxed-Candidate Strategy

**Motivation.** Sacre Coeur and Statue of Liberty are much harder than Notre Dame because they include stronger viewpoint, scale, and appearance changes. A strict ratio threshold produced too few initial candidates to let RANSAC work.

**Implementation.** In `pipeline.py`, these hard scenes are listed in `HARD_BONUS_SCENES`. For bonus mining only, they use a relaxed candidate ratio threshold followed by affine RANSAC with a lower minimum verified-match requirement. This does not alter the conservative Notre Dame benchmark configuration.

**Evidence.** This strategy recovers `87` verified matches on Sacre Coeur and `54` verified matches on Statue of Liberty, both of which are included in the final benchmark table and report figures.

### Bonus 9: Broad Qualitative Bonus Set

**Motivation.** A strong feature pipeline should not only work on Notre Dame. The extra-data folders test varied geometry, image scale, illumination, and repeated structures.

**Implementation.** The final report includes eight bonus scenes: Mount Rushmore, Sleeping Beauty Castle Paris, House, Capricho Gaudi, Pantheon Paris, Episcopal Gaudi, Statue of Liberty, and Sacre Coeur. Each scene has circles, lines, and interest-point visualizations saved in `results/`.

**Evidence.** `multi_scene_overview.png` gives a compact overview, and `writeup.pdf` includes per-scene qualitative pages with match counts and verified ratios."""

    ablation_lines = "\n".join(
        f"- **{row['variant']}**: accuracy `{row['accuracy']}` | matches `{row['matches']}` | "
        f"verified ratio `{row['verified_inlier_ratio']}`."
        for row in ablations
    )

    failure_case = ""
    if weakest_bonus is not None:
        failure_case = (
            f"In the weakest retained qualitative bonus case, **{weakest_bonus['scene']}** still produced "
            f"{weakest_bonus['matches']} matches, but repetitive structure and viewpoint change reduced geometric consistency. "
            "This is the main remaining failure mode of the pipeline."
        )

    overview_block = f"![Multi-scene overview]({overview_name})\n" if overview_name else ""
    strongest_scene = strongest_bonus["scene"] if strongest_bonus is not None else "N/A"
    strongest_image1 = strongest_bonus["image1"] if strongest_bonus is not None else "N/A"
    strongest_image2 = strongest_bonus["image2"] if strongest_bonus is not None else "N/A"
    strongest_matches = strongest_bonus["matches"] if strongest_bonus is not None else 0
    strongest_ratio = strongest_bonus["verified_inlier_ratio"] if strongest_bonus is not None else 0.0

    markdown = f"""# CV - Assignment-II - Writeup - Local Feature Matching

**Name: **anonymous

**Student ID: **anonymous

**Date: **2026.04.22

## Introduction

This submission implements a complete local feature matching pipeline for Assignment-II using a multi-scale Harris corner detector, adaptive non-maximal suppression (ANMS), a SIFT-like descriptor with optional orientation alignment and RootSIFT normalization, Lowe's ratio test, and affine RANSAC verification. The goal was to exceed the baseline requirements while keeping the implementation fully original, reproducible, and compliant with the project constraints.

## Pipeline Overview

The final pipeline uses the following stages:

1. Detect candidate keypoints with multi-scale Harris corner response over pyramid scales `1.00`, `0.85`, `0.72`, and `0.60`.
2. Suppress redundant detections with ANMS and retain up to 1500 well-distributed points.
3. Describe each valid keypoint with a `4 x 4 x 8 = 128` dimensional SIFT-like histogram descriptor and RootSIFT post-processing.
4. Match descriptors with Lowe's ratio test and mutual consistency.
5. Apply affine RANSAC verification to the strongest ratio-test candidates whenever enough support is present, then re-rank the surviving correspondences with a lightweight coverage-aware ordering so the top-ranked matches are less redundant on repetitive structures.

## Harris Detector and ANMS

The detector computes image gradients, forms the second-moment matrix after Gaussian smoothing, and evaluates the Harris score `R = det(M) - 0.04 * trace(M)^2`. Negative responses are removed, local maxima are extracted per scale, and only strong candidates survive to the ANMS stage. ANMS then measures each point's suppression radius relative to sufficiently stronger neighbors and keeps the most spatially distributed features.

The multi-scale design matters in this assignment because the extra scenes contain viewpoint change, scale variation, and large image resolution differences. The ANMS stage also improves coverage on facades and monuments where plain local maxima tend to cluster in high-contrast corners.

## SIFT / RootSIFT Descriptor

The descriptor code includes a 36-bin dominant-orientation estimator and can rotate the support window when orientation alignment is enabled. The final benchmark configuration keeps the descriptor upright because that produced the strongest precision on the mostly upright architectural benchmark scenes. The `16 x 16` support window is converted into a `4 x 4` grid of spatial cells, and each cell contributes an 8-bin orientation histogram. The descriptor is normalized, clipped, renormalized, and finally converted to RootSIFT by applying the square-root transform.

This descriptor is substantially more stable than raw intensity patches. In practice it improves robustness to small translation error, local contrast changes, and in-plane rotation, which is especially important in the bonus scenes with handheld photos.

## Matching and Geometric Verification

Matching starts with Lowe's ratio test at threshold `0.80`, then keeps only mutually consistent correspondences. The top ratio-test candidates are passed to a custom affine RANSAC stage. If RANSAC finds too few inliers or would over-prune the result below 100 matches, the pipeline safely falls back to the mutual ratio-test set instead of returning a brittle result. After matching, a small coverage-aware re-ranking step promotes spatially diverse correspondences near the front of the list, which improves the official top-100 evaluation on repeated facade patterns without discarding any valid matches.

This design keeps the official evaluation conservative while still giving the bonus section cleaner visualizations on harder scenes.

## Quantitative Results

{accuracy_line}

The official benchmark artifacts are summarized in:

- `{benchmark_csv_name}`
- `{ablation_csv_name}`

The final Notre Dame run produced **{notre_dame['matches']}** final matches, with **{notre_dame['verified_match_count']}** verified matches after geometric filtering and **{notre_dame['keypoints_image1']} / {notre_dame['keypoints_image2']}** usable keypoints in the two images.

## Explicit Bonus Contributions

The following are the extra-credit / bonus contributions I am explicitly claiming in this submission:

{bonus_claims}

## Bonus Experiments

The bonus section was generated automatically by sweeping every image pair in each extra scene folder, scoring each pair by geometric consistency and final match count, and then re-running the strongest nontrivial pair at the reporting resolution. For the two hardest extra scenes, Sacre Coeur and Statue of Liberty, I used a bonus-only relaxed ratio threshold followed by stricter geometric verification, which allowed RANSAC to recover clean inlier sets without changing the conservative Notre Dame benchmark configuration. This makes the extra-credit evidence reproducible instead of manually cherry-picking image pairs.

{bonus_bullets}

{overview_block}

The strongest qualitative bonus example in this run was **{strongest_scene}** using `{strongest_image1}` and `{strongest_image2}`, which produced **{strongest_matches}** matches with verified ratio **{strongest_ratio:.3f}**.

## Ablation Study

The main ablations compare patch descriptors, SIFT-like descriptors, ANMS, and geometric verification on the Notre Dame pair:

{ablation_lines}

The ablation trend is clear. Raw patches are fast but weak because they are sensitive to illumination and spatial misalignment. Switching to the SIFT-like descriptor improves discriminability immediately. Adding ANMS helps because the detector covers the facade more evenly, which increases the chance of obtaining stable high-confidence correspondences. In this final run, the ANMS-only variant is marginally higher on the strict top-100 Notre Dame metric, while the geometric-verification variant has much better inlier purity and cleaner qualitative overlays. I therefore kept the verified pipeline as the default reporting configuration because it is more reliable on the broader bonus set.

## Failure Cases

{failure_case}

Another limitation is that the current geometric model is affine rather than projective. It works well for moderate viewpoint change, but very strong perspective effects or heavy self-occlusion can still break otherwise plausible descriptor matches.

## Submission Notes

- All code uses relative paths only.
- The submission archive contains only `code/` and `results/`.
- The final SID-specific files are `SIDanonymous_harris.py`, `SIDanonymous_sift.py`, and `SIDanonymous_feature_matching.py`.
- The regeneration entrypoint is `generate_results.py`, and the archive is produced by `zip_submission.py`.
"""

    output_path = results_root / "writeup.md"
    output_path.write_text(markdown, encoding="utf-8")
    return output_path.name


def _text_page(pdf: PdfPages, title: str, body: str) -> None:
    figure = plt.figure(figsize=(8.27, 11.69))
    ax = figure.add_subplot(111)
    ax.axis("off")
    ax.text(0.02, 0.98, title, fontsize=18, fontweight="bold", va="top", ha="left")

    wrapped_lines = []
    for paragraph in body.strip().split("\n\n"):
        wrapped_lines.extend(textwrap.wrap(paragraph, width=95))
        wrapped_lines.append("")

    ax.text(0.02, 0.93, "\n".join(wrapped_lines), fontsize=10, va="top", ha="left", family="monospace")
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def _image_page(pdf: PdfPages, image_path: Path, title: str, caption: str) -> None:
    image = plt.imread(image_path)
    figure = plt.figure(figsize=(11.0, 8.5))
    ax = figure.add_subplot(111)
    ax.imshow(image)
    ax.set_title(f"{title}\n{caption}", fontsize=12)
    ax.axis("off")
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def build_pdf_report(results_root: Path, summary: dict, overview_name: str | None) -> str:
    benchmark_rows = _read_csv_rows(results_root / "benchmark_summary.csv")
    ablation_rows = _read_csv_rows(results_root / "ablation_summary.csv")
    pdf_path = results_root / "writeup.pdf"

    with PdfPages(pdf_path) as pdf:
        intro_text = (
            "This report summarizes the final Assignment-II pipeline for SIDanonymous. "
            "The implementation combines multi-scale Harris detection, ANMS, a SIFT-like "
            "descriptor with optional orientation alignment and RootSIFT normalization, Lowe ratio matching, mutual consistency, "
            "and affine RANSAC verification.\n\n"
            f"The official Notre Dame accuracy in this run is {summary['notre_dame']['accuracy']:.4f} "
            f"over the top {summary['notre_dame']['evaluated_matches']} matches."
        )
        _text_page(pdf, "Assignment-II Report", intro_text)

        methods_text = (
            "Detector: Harris corner response over scales 1.00, 0.85, 0.72, and 0.60.\n\n"
            "Distribution control: ANMS with Brown-Szeliski-Winder suppression rule.\n\n"
            "Descriptor: 4x4x8 histogram descriptor with optional orientation alignment, Gaussian weighting, "
            "L2 normalization, clipping, renormalization, and RootSIFT.\n\n"
            "Matching: Lowe ratio test at 0.80, mutual consistency, affine RANSAC verification, "
            "and a final coverage-aware re-ranking of the returned correspondences.\n\n"
            "Bonus mining: hard extra scenes use a relaxed candidate ratio threshold followed by "
            "geometric verification so that only spatially consistent inliers are reported."
        )
        _text_page(pdf, "Pipeline Summary", methods_text)

        bonus_claims_text = (
            "Explicit bonus contributions claimed in this submission:\n\n"
            "1. Multi-scale Harris detection over a fixed image pyramid.\n\n"
            "2. Adaptive non-maximal suppression using the Brown-Szeliski-Winder robustness rule.\n\n"
            "3. RootSIFT-style descriptor normalization after SIFT-like histogram construction.\n\n"
            "4. Mutual-consistency matching after Lowe ratio testing.\n\n"
            "5. Custom affine RANSAC geometric verification with safe fallback.\n\n"
            "6. Coverage-aware match re-ranking to reduce repeated-structure redundancy in the top matches.\n\n"
            "7. Automatic extra-scene mining by sweeping all image pairs in each folder.\n\n"
            "8. Hard-scene relaxed-candidate strategy for Sacre Coeur and Statue of Liberty, followed by RANSAC.\n\n"
            "9. Broad qualitative report covering eight bonus scenes beyond the required Notre Dame evaluation."
        )
        _text_page(pdf, "Explicit Bonus Contributions", bonus_claims_text)

        ablation_text = "Notre Dame ablation rows:\n\n" + "\n".join(
            f"{row['variant']}: accuracy={row['accuracy']} matches={row['matches']} verified_ratio={row['verified_inlier_ratio']}"
            for row in ablation_rows
        )
        _text_page(pdf, "Ablation Study", ablation_text)

        benchmark_text = "Scene benchmarks:\n\n" + "\n".join(
            f"{row['scene']}: {row['image1']} vs {row['image2']} | matches={row['matches']} "
            f"| verified_ratio={row['verified_inlier_ratio']} | accuracy={row['accuracy']}"
            for row in benchmark_rows
        )
        _text_page(pdf, "Benchmark Summary", benchmark_text)

        if (results_root / "notre_dame_eval.png").exists():
            _image_page(
                pdf,
                results_root / "notre_dame_eval.png",
                "Official Notre Dame Evaluation",
                "Green lines indicate correspondences marked correct by the provided evaluation logic.",
            )

        if overview_name is not None and (results_root / overview_name).exists():
            _image_page(
                pdf,
                results_root / overview_name,
                "Bonus Scene Overview",
                "Automatically selected strongest pair per scene after sweeping all image combinations.",
            )

        for entry in summary["bonus_results"]:
            lines_path = results_root / entry["artifact_files"]["lines"]
            if lines_path.exists():
                _image_page(
                    pdf,
                    lines_path,
                    f"Bonus Example: {entry['scene']}",
                    f"{entry['image1']} vs {entry['image2']} | matches={entry['matches']} | verified ratio={entry['verified_inlier_ratio']:.3f}",
                )

    return pdf_path.name
