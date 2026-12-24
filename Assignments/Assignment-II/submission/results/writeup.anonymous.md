# CV - Assignment-II - Writeup - Local Feature Matching

**Name: *****

**Student ID: *****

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

The official Notre Dame evaluation reached **0.8400** accuracy over the top 100 matches.

The official benchmark artifacts are summarized in:

- `benchmark_summary.csv`
- `ablation_summary.csv`

The final Notre Dame run produced **115** final matches, with **115** verified matches after geometric filtering and **1500 / 1500** usable keypoints in the two images.

## Explicit Bonus Contributions

The following are the extra-credit / bonus contributions I am explicitly claiming in this submission:

### Bonus 1: Multi-scale Harris Detection

**Motivation.** The baseline assignment says scale invariance is not required for the Harris detector, but the provided extra scenes include viewpoint and scale changes. A single detector scale can miss repeatable corners when the same facade or monument appears at a different resolution.

**Implementation.** In `SID***_harris.py`, I run Harris detection on pyramid scales `1.00`, `0.85`, `0.72`, and `0.60`. Detections are mapped back to the base-image coordinate system, and the originating scale is carried with each keypoint so the descriptor can adjust its support size.

**Evidence.** This is used in every final run, including Notre Dame and all bonus scenes. The interest-point visualizations in `results/` show broader feature coverage than a simple single-scale response map.

### Bonus 2: Adaptive Non-Maximal Suppression

**Motivation.** Plain local maxima often cluster around highly textured or high-contrast regions. The assignment explicitly describes Brown-Szeliski-Winder ANMS as a way to keep strong points that are also spatially distributed.

**Implementation.** In `SID***_harris.py`, I sort candidates by Harris response, compute each point's distance to the nearest sufficiently stronger point using robustness factor `1.1`, and keep the top suppression radii. This keeps up to 1500 well-distributed keypoints.

**Evidence.** The ablation table shows that `sift_anms` reaches `0.85` Notre Dame top-100 accuracy, much higher than the no-ANMS SIFT variant. This makes ANMS one of the strongest improvements in the pipeline.

### Bonus 3: RootSIFT-Style Descriptor Normalization

**Motivation.** The required SIFT-like descriptor is already stronger than raw patches, but RootSIFT-style normalization usually improves descriptor comparison by reducing the dominance of large histogram bins.

**Implementation.** In `SID***_sift.py`, each `4 x 4 x 8` descriptor is L2-normalized, clipped at `0.2`, renormalized, and square-root transformed. The code also supports optional dominant orientation estimation with a 36-bin histogram, while the final benchmark configuration uses the upright variant because it performed best on these mostly upright architectural image pairs.

**Evidence.** The descriptor outputs finite `(k, 128)` arrays, and the final Notre Dame run achieves `0.84` accuracy over the top 100 matches. The ablation study also shows that SIFT-like descriptors plus ANMS strongly outperform raw patch descriptors.

### Bonus 4: Mutual-Consistency Matching

**Motivation.** A one-way ratio test can still accept ambiguous repeated-structure matches. Requiring agreement in both directions removes many asymmetric false positives.

**Implementation.** In `SID***_feature_matching.py`, I compute forward ratio-test matches from image 1 to image 2 and reverse ratio-test matches from image 2 to image 1. A match is kept only if the reverse surviving candidate points back to the same feature.

**Evidence.** The `mutual_match_count` column in `benchmark_summary.csv` records the mutual candidate set before final geometric filtering. This makes the matching stage more conservative before RANSAC.

### Bonus 5: Custom Affine RANSAC Verification

**Motivation.** Descriptor similarity alone is not enough on repeated windows, arches, statues, or facade patterns. A correct set of correspondences should also agree with a coherent geometric transformation.

**Implementation.** In `SID***_feature_matching.py`, I implement affine RANSAC from scratch over the strongest ratio-test candidates. Each hypothesis samples three matches, fits an affine model, scores reprojection error, refits with inliers, and reports the verified set. If the model has too little support or would over-prune below the required match count, the code falls back safely.

**Evidence.** Notre Dame keeps `115` verified matches with verified inlier ratio `0.9127`. The bonus scenes also report verified match counts and ratios in `benchmark_summary.csv`.

### Bonus 6: Coverage-Aware Match Re-Ranking

**Motivation.** The official evaluation focuses on the top 100 matches. On repeated architecture, many high-confidence matches can be spatially redundant and crowd out other correct correspondences.

**Implementation.** After matching and optional RANSAC, `SID***_feature_matching.py` re-ranks matches with a small spatial diversity radius. This promotes non-overlapping source-image locations near the front of the list while keeping all valid matches available.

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

**Evidence.** `multi_scene_overview.png` gives a compact overview, and `writeup.pdf` includes per-scene qualitative pages with match counts and verified ratios.

## Bonus Experiments

The bonus section was generated automatically by sweeping every image pair in each extra scene folder, scoring each pair by geometric consistency and final match count, and then re-running the strongest nontrivial pair at the reporting resolution. For the two hardest extra scenes, Sacre Coeur and Statue of Liberty, I used a bonus-only relaxed ratio threshold followed by stricter geometric verification, which allowed RANSAC to recover clean inlier sets without changing the conservative Notre Dame benchmark configuration. This makes the extra-credit evidence reproducible instead of manually cherry-picking image pairs.

- **Mount Rushmore**: `7433804322_06c5620f13_o.jpg` vs `7433805428_d356ca07a0_o.jpg` produced 300 final matches with verified inlier ratio 1.000.
- **Sleeping Beauty Castle Paris**: `4893248701_f046f63c48_o.jpg` vs `4893249735_46343d0dd2_o.jpg` produced 300 final matches with verified inlier ratio 1.000.
- **House**: `IMG_0485.JPG` vs `IMG_0488.JPG` produced 91 final matches with verified inlier ratio 0.923.
- **Capricho Gaudi**: `3872126052_0e08c5a830_o.jpg` vs `3872129062_9a1b8c98d7_o.jpg` produced 134 final matches with verified inlier ratio 0.893.
- **Pantheon Paris**: `4872728253_3e73bd436b_o.jpg` vs `5961334903_400148a5ff_o.jpg` produced 118 final matches with verified inlier ratio 0.780.
- **Episcopal Gaudi**: `2878223423_791b00a2b2_o.jpg` vs `3743214471_1b5bbfda98_o.jpg` produced 65 final matches with verified inlier ratio 0.646.
- **Statue of Liberty**: `2937884760_9243191cf7_o.jpg` vs `3056777454_f9d7c29923_o.jpg` produced 54 final matches with verified inlier ratio 0.614.
- **Sacre Coeur**: `244081828_5d79175bf2_o.jpg` vs `4120309668_8939f2c3c5_o.jpg` produced 87 final matches with verified inlier ratio 0.521.

![Multi-scene overview](multi_scene_overview.png)


The strongest qualitative bonus example in this run was **Mount Rushmore** using `7433804322_06c5620f13_o.jpg` and `7433805428_d356ca07a0_o.jpg`, which produced **300** matches with verified ratio **1.000**.

## Ablation Study

The main ablations compare patch descriptors, SIFT-like descriptors, ANMS, and geometric verification on the Notre Dame pair:

- **patch_ratio**: accuracy `0.33` | matches `104` | verified ratio `0.0`.
- **sift_ratio**: accuracy `0.35` | matches `96` | verified ratio `0.0`.
- **sift_anms**: accuracy `0.85` | matches `126` | verified ratio `0.0`.
- **sift_anms_geo**: accuracy `0.84` | matches `115` | verified ratio `0.9127`.

The ablation trend is clear. Raw patches are fast but weak because they are sensitive to illumination and spatial misalignment. Switching to the SIFT-like descriptor improves discriminability immediately. Adding ANMS helps because the detector covers the facade more evenly, which increases the chance of obtaining stable high-confidence correspondences. In this final run, the ANMS-only variant is marginally higher on the strict top-100 Notre Dame metric, while the geometric-verification variant has much better inlier purity and cleaner qualitative overlays. I therefore kept the verified pipeline as the default reporting configuration because it is more reliable on the broader bonus set.

## Failure Cases

In the weakest retained qualitative bonus case, **Sacre Coeur** still produced 87 matches, but repetitive structure and viewpoint change reduced geometric consistency. This is the main remaining failure mode of the pipeline.

Another limitation is that the current geometric model is affine rather than projective. It works well for moderate viewpoint change, but very strong perspective effects or heavy self-occlusion can still break otherwise plausible descriptor matches.

## Submission Notes

- All code uses relative paths only.
- The submission archive contains only `code/` and `results/`.
- The final SID-specific files are `SID***_harris.py`, `SID***_sift.py`, and `SID***_feature_matching.py`.
- The regeneration entrypoint is `generate_results.py`, and the archive is produced by `zip_submission.py`.
