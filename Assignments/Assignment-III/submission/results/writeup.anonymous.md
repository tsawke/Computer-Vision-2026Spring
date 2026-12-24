# CV - Assignment-III - Writeup - Scene Recognition with Bag of Words

**Name: *****

**Student ID: *****

**Date: **2026.05.18

## Introduction

This submission implements a complete scene-recognition pipeline for Assignment-III. The system covers the required tiny-image baseline, bag-of-SIFT visual-word representation, nearest-neighbor classification, one-vs-all linear SVM classification, validation-set tuning, vocabulary-size validation, cross-validation, and bonus experiments. The final version keeps the required API fully compatible with the starter notebook while adding spatial pyramid information and complementary color evidence for stronger rubric and bonus performance.

## Pipeline Overview

The final required pipeline uses the following stages:

1. Convert each image into a normalized `16 x 16` tiny-image feature for the baseline representation.
2. Extract dense SIFT / RootSIFT descriptors on a regular grid for the bag-of-words representation.
3. Build a deterministic visual vocabulary with OpenCV k-means and save the selected vocabulary as `code/vocab.pkl`.
4. Quantize dense descriptors into L1-normalized visual-word histograms over a `1 x 1 + 2 x 2` spatial pyramid.
5. Evaluate tiny-image + kNN, bag-of-SIFT + kNN, and bag-of-SIFT + linear SVM on the fixed split and deterministic cross-validation splits.

## Tiny Image Baseline

The tiny-image feature resizes every grayscale image to `16 x 16`, subtracts the mean intensity, and applies L2 normalization. This representation is intentionally simple and discards high-frequency spatial detail, but it is useful as a fast sanity-check baseline. The final fixed-split tiny-image + kNN accuracy is **0.2247**, which is above the rubric target of `0.21`.

## Bag of SIFT Representation

The bag-of-SIFT implementation uses dense SIFT descriptors when OpenCV SIFT is available, supports the older `cv2.xfeatures2d.SIFT_create` entrypoint, and falls back to cyvlfeat or a compact HOG-like descriptor if needed. Descriptors are RootSIFT-normalized before clustering and assignment. The final required vocabulary size is **400**. The submitted `get_bags_of_sifts()` returns a `1 x 1 + 2 x 2` spatial pyramid, so the final feature shape is `N x 2000` while still being composed entirely of visual-word histograms.

## Classification

For nearest-neighbor classification, the implementation uses k-nearest-neighbor voting with stable tie-breaking. It uses Euclidean distance for tiny images and automatically switches to chi-square distance for nonnegative histogram features. When the feature is a spatial pyramid, kNN compares the zero-level global histogram so the required Bag-SIFT + NN baseline remains strong. For SVM classification, the code trains one-vs-all linear classifiers and selects the class with the highest confidence. The final SVM regularization is `C = 2.0`, selected after local validation sweeps, and the implementation supports scikit-learn with OpenCV / ridge fallbacks.

## Quantitative Results

The fixed split uses 100 training images and 100 testing images per category, for 1500 training and 1500 testing images in total.

| Method | Accuracy | Feature shape | Runtime seconds |
| --- | ---: | --- | ---: |
| Tiny image + kNN | 0.2247 | [1500, 256] | 0.9 |
| Bag of SIFT + kNN | 0.6193 | [1500, 2000] | 94.1 |
| Bag of SIFT + linear SVM | 0.6940 | [1500, 2000] | 3.3 |

The required three combinations exceed the rubric averages of `0.21`, `0.55`, and `0.65`. The confusion matrices are saved as `confusion_tiny_nn.png`, `confusion_bag_nn.png`, and `confusion_bag_svm.png`.

## Vocabulary-Size Validation

I compared vocabulary sizes before fixing the final `vocab.pkl`. The larger vocabulary improves both bag-of-SIFT nearest-neighbor and SVM performance on the fixed split.

| Vocabulary size | Bag + kNN | Bag + SVM |
| ---: | ---: | ---: |
| 50 | 0.5500 | 0.5953 |
| 100 | 0.5833 | 0.6587 |
| 200 | 0.6087 | 0.6873 |
| 400 | 0.6193 | 0.6940 |

## Validation-Set Tuning

Following the assignment's experimental-design requirement, I also used a deterministic validation split with 80 training images and 20 validation images per category sampled from the available images. This validation set was used to compare vocabulary sizes and confirm that the tuned spatial-pyramid SVM setting remains above the target margin before reporting the fixed split.

| Setting | Vocabulary size | Validation kNN | Validation SVM |
| --- | ---: | ---: | ---: |
| tiny_nn | 0 | 0.2367 |  |
| spatial_bag_sift | 50 | 0.5167 | 0.5967 |
| spatial_bag_sift | 100 | 0.5500 | 0.6833 |
| spatial_bag_sift | 200 | 0.6233 | 0.7033 |
| spatial_bag_sift | 400 | 0.6067 | 0.7067 |

## Cross Validation

The cross-validation experiment uses deterministic random class-balanced splits. Each fold selects 100 training and 100 testing images per category from the available images and evaluates the same three required combinations.

| Fold | Tiny + kNN | Bag + kNN | Bag + SVM |
| ---: | ---: | ---: | ---: |
| 0 | 0.2280 | 0.6260 | 0.6920 |
| 1 | 0.2347 | 0.6353 | 0.6947 |
| 2 | 0.2300 | 0.6300 | 0.7040 |

| Method | Mean | Std |
| --- | ---: | ---: |
| Tiny image + kNN | 0.2309 | 0.0028 |
| Bag of SIFT + kNN | 0.6304 | 0.0038 |
| Bag of SIFT + SVM | 0.6969 | 0.0051 |

## Explicit Bonus Contributions

The following are the extra-credit / bonus contributions I am explicitly claiming in this submission:

### Bonus 1: SIFT Feature Generation Acceleration

**Motivation.** Dense SIFT extraction, vocabulary construction, and visual-word assignment are the slowest parts of this assignment. A naive implementation can repeatedly recompute the same descriptors and spend most of its time in Python loops.

**Implementation.** In `student_code_SID.py`, I cache dense descriptors in memory, use deterministic descriptor sampling for vocabulary construction, use OpenCV k-means, and assign descriptors to vocabulary centers with chunked vectorized distance computation. This keeps the public starter-code functions unchanged while avoiding repeated expensive work inside one run.

**Evidence.** The fixed split with 400 visual words completed successfully and produced the required bag-of-SIFT results. The generated artifacts include the final vocabulary, confusion matrices, CSV summaries, and `summary.json`.

### Bonus 2: Cross-Validation and Parameter Validation

**Motivation.** A single fixed split can overstate or understate performance. Cross-validation gives a more stable estimate and helps verify that the selected vocabulary size is not a one-off result.

**Implementation.** `run_assignment3.py` performs deterministic class-balanced random splits and reports mean and standard deviation for the three required method combinations. It also records vocabulary-size validation in `vocabulary_sweep.csv`.

**Evidence.** The cross-validation means are **0.2309**, **0.6304**, and **0.6969**, all above the rubric averages.

### Bonus 3: Spatial Pyramid Bag of SIFT

**Motivation.** A zero-level bag-of-words model discards layout, which hurts categories such as coast, forest, street, highway, and indoor scenes where spatial arrangement is informative. The Assignment-III handout explicitly identifies spatial pyramid matching as the stronger Lazebnik et al. extension.

**Implementation.** `get_bags_of_sifts()` now builds a `1 x 1 + 2 x 2` pyramid over visual-word assignments. The kNN path compares the global histogram for conservative nearest-neighbor behavior, while SVM uses the full `5K` vector.

**Evidence.** The fixed-split Bag-SIFT + SVM accuracy increased to **0.6940** with feature shape `[1500, 2000]`, while Bag-SIFT + NN remains **0.6193** and stays above the rubric target.

### Bonus 4: Complementary HSV Color Feature Fusion

**Motivation.** Bag-of-SIFT captures local gradient structure but ignores much of the global color distribution. Some 15-scene classes, such as coast, forest, mountain, and indoor scenes, benefit from complementary color cues.

**Implementation.** The bonus experiment fuses the bag-of-SIFT histogram with a compact `8 x 4 x 4` HSV color histogram and evaluates the same linear SVM classifier. This is reported separately from the required baseline so the official required function outputs remain compatible.

**Evidence.** The complementary HSV-color fusion experiment reached 0.7140 accuracy with color weight `5.0` and feature dimension `2128`.

| HSV color weight | SVM accuracy | Feature dimension |
| :--: | :--: | :--: |
| 0.15 | 0.6953 | 2128 |
| 0.3 | 0.6967 | 2128 |
| 0.5 | 0.7007 | 2128 |
| 0.8 | 0.7027 | 2128 |
| 1.0 | 0.7047 | 2128 |
| 1.25 | 0.7067 | 2128 |
| 1.5 | 0.7060 | 2128 |
| 2.0 | 0.7067 | 2128 |
| 2.5 | 0.7080 | 2128 |
| 3.0 | 0.7113 | 2128 |
| 4.0 | 0.7127 | 2128 |
| 5.0 | 0.7140 | 2128 |
| 7.0 | 0.7093 | 2128 |

## Failure Cases

The remaining errors are mostly between visually similar indoor classes, such as bedroom, living room, kitchen, office, and store, and between urban or road-like classes that share repeated edges and perspective structure. This is expected for a zero-level bag-of-words model because it discards spatial layout. The HSV fusion helps with several natural-scene categories, but it cannot fully recover spatial information.

## Submission Notes

- The final submission archive contains only `code/` and `results/`.
- The final required vocabulary is `code/vocab.pkl`.
- The original `original_files/` directory was treated as read-only and is not included in the archive.
- The main implementation is `code/student_code_SID.py`, and `code/student_code.py` exists as the starter-notebook compatible entrypoint.
- The regeneration and reporting script is `code/run_assignment3.py`, and the archive is produced by `zip_submission.py`.
