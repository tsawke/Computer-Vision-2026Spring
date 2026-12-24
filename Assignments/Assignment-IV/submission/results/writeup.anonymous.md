# CV - Assignment-IV - Writeup - Face Detection with a Sliding Window

**Name:** ***

**Student ID:** ***

**Date:** 2026.06.01

## Introduction

This submission implements the complete Assignment-IV face detector: HoG feature extraction for positive and negative training windows, random negative sampling, hard-negative mining, linear SVM training, multi-scale sliding-window detection, non-maximum suppression, and quantitative evaluation on the CMU+MIT face test set. The final detector reaches **0.8946 average precision**, above the assignment's full-credit target of `0.8 AP`.

## Final Configuration

The strongest setting uses a `36 x 36` detection template with `5` pixel HoG cells and VLFeat-style 31-channel HoG descriptors from `cyvlfeat`. Positive training examples are horizontally mirrored. Random negatives are sampled from multiple scales of the non-face scene set. The final detector scans an image pyramid with scale factor `0.85`, detection threshold `-0.8`, and up to `1500` pre-NMS candidate boxes per image.

The implementation uses `cyvlfeat.hog.hog()` automatically when available and includes a `skimage` fallback for machines without `cyvlfeat`. The reported final numbers below were produced in the assignment `A4` conda environment with `cyvlfeat` installed.

## Positive and Negative Features

`get_positive_features()` loads all `6713` Caltech face crops, resizes each to the template size, extracts HoG features, and adds a mirrored copy of each crop. The final positive feature matrix is:

| Feature set | Shape |
| :-: | :--: |
| Positive HoG features | `13426 x 1519` |
| Random negative HoG features | `10000 x 1519` |
| Hard negative HoG features | `8000 x 1519` |

`get_random_negative_features()` samples windows from the non-face scenes at scales `[1.0, 0.85, 0.7, 0.55, 0.4]`. Sampling from HoG maps rather than raw image patches keeps training features exactly aligned with detector features.

## Classifier

`train_classifier()` trains a `sklearn.svm.LinearSVC` with `C = 0.05`, balanced class weights, deterministic seed, and high iteration cap. The first SVM is trained with random negatives. The second SVM is retrained after adding the mined hard negatives.

## Hard Negative Mining

`mine_hard_negs()` scans the negative-scene image pyramid with the current classifier. It collects positive-score false positives and, when fewer than the requested count are found, fills the set with the highest-scoring near-miss negative windows. This produced `8000` hard negatives for the final retraining stage.

## Multi-Scale Detector

`run_detector()` computes one HoG feature map per image scale, extracts all template-sized HoG windows, scores them in batches with the SVM, converts window coordinates back to the original image scale, and applies the provided `non_max_suppression_bbox()` per image. The detector does not use any library detector such as `detectMultiScale`; the sliding window and scale pyramid are implemented directly.

## Quantitative Results

The final evaluation uses `data/test_scenes/ground_truth_bboxes.txt`, which contains `511` annotated faces.

| Detector | AP | Max recall | Detections | TP dets | FP dets | Duplicate dets |
| :-: | :--: | :--: | :--: | :--: | :--: | :--: |
| Random-negative SVM | 0.8119 | 0.9648 | 7063 | 493 | 6570 | 29 |
| Hard-negative SVM | **0.8946** | **0.9746** | 5546 | 498 | 5048 | 20 |

Hard-negative mining improves AP by `+0.0827`, reduces false positives by `1522`, and slightly improves recall.

## Generated Artifacts

The result folder includes:

- `summary.json`: exact parameters, runtimes, and AP values.
- `initial_pr_curve.png` and `hard_negative_pr_curve.png`: precision-recall curves.
- `hog_template_initial.png` and `hog_template_hard_negative.png`: learned HoG template visualizations.
- `initial_detections.npz` and `hard_negative_detections.npz`: saved detections and evaluation flags.
- `detections/`: representative images with detections overlaid.
- `cyvlfeat_run.log`: terminal log from the final `cyvlfeat` evaluation run.

## Discussion

The main design choice was tuning the HoG geometry. The starter default `6` pixel cells worked, but the final `cyvlfeat` run performed best with `5` pixel cells. This setting gives better spatial precision without the heavy runtime cost of `4` pixel cells. Hard-negative mining was essential: many random-negative false positives were high-confidence face-like structures, and retraining with mined windows made the detector's confidence ranking much cleaner.

The remaining errors are mostly small, blurry, profile, illustrated, or heavily compressed faces, plus face-like background textures in crowded scenes. Lowering the detection threshold from `-0.6` to `-0.8` improved maximum recall while preserving the high-confidence ranking after NMS.
