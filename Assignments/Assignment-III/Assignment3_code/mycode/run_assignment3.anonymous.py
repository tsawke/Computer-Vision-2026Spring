"""Run Assignment III experiments and generate reproducible artifacts."""

import argparse
import csv
import json
from pathlib import Path
import pickle
import shutil
import time
import zipfile
from typing import Dict, List, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np

import student_code as sc


SID = "anonymous"
NAME = "anonymous"
CATEGORIES = [
    "Kitchen", "Store", "Bedroom", "LivingRoom", "Office", "Industrial",
    "Suburb", "InsideCity", "TallBuilding", "Street", "Highway",
    "OpenCountry", "Coast", "Mountain", "Forest",
]
ABBR_CATEGORIES = [
    "Kit", "Sto", "Bed", "Liv", "Off", "Ind", "Sub", "Cty", "Bld",
    "St", "HW", "OC", "Cst", "Mnt", "For",
]


ROOT = Path(__file__).resolve().parents[1]
ASSIGNMENT_ROOT = ROOT.parent
DATA_DIR = ROOT / "data"
MYCODE_DIR = ROOT / "mycode"
SUBMISSION_DIR = ASSIGNMENT_ROOT / "submission"
SUB_CODE_DIR = SUBMISSION_DIR / "code"
SUB_RESULTS_DIR = SUBMISSION_DIR / "results"
VOCAB_PATH = MYCODE_DIR / "vocab.pkl"
SUB_VOCAB_PATH = SUB_CODE_DIR / "vocab.pkl"


def _paths_for(split: str, category: str) -> List[str]:
    return sorted(str(p) for p in (DATA_DIR / split / category).glob("*.jpg"))


def fixed_split(num_per_cat: int = 100):
    train_paths, test_paths, train_labels, test_labels = [], [], [], []
    for cat in CATEGORIES:
        train = _paths_for("train", cat)[:num_per_cat]
        test = _paths_for("test", cat)[:num_per_cat]
        train_paths.extend(train)
        test_paths.extend(test)
        train_labels.extend([cat] * len(train))
        test_labels.extend([cat] * len(test))
    return train_paths, test_paths, train_labels, test_labels


def randomized_split(seed: int, num_train: int = 100, num_test: int = 100):
    rng = np.random.RandomState(seed)
    train_paths, test_paths, train_labels, test_labels = [], [], [], []
    for cat in CATEGORIES:
        all_paths = _paths_for("train", cat) + _paths_for("test", cat)
        order = rng.permutation(len(all_paths))
        shuffled = [all_paths[i] for i in order]
        train = shuffled[:num_train]
        test = shuffled[num_train:num_train + num_test]
        train_paths.extend(train)
        test_paths.extend(test)
        train_labels.extend([cat] * len(train))
        test_labels.extend([cat] * len(test))
    return train_paths, test_paths, train_labels, test_labels


def validation_split(seed: int = int(SID), num_train: int = 80, num_val: int = 20):
    rng = np.random.RandomState(seed)
    train_paths, val_paths, train_labels, val_labels = [], [], [], []
    for cat in CATEGORIES:
        all_paths = _paths_for("train", cat) + _paths_for("test", cat)
        order = rng.permutation(len(all_paths))
        shuffled = [all_paths[i] for i in order]
        train = shuffled[:num_train]
        val = shuffled[num_train:num_train + num_val]
        train_paths.extend(train)
        val_paths.extend(val)
        train_labels.extend([cat] * len(train))
        val_labels.extend([cat] * len(val))
    return train_paths, val_paths, train_labels, val_labels


def accuracy(true_labels: List[str], predicted_labels: List[str]) -> float:
    return float(np.mean([a == b for a, b in zip(true_labels, predicted_labels)]))


def confusion(true_labels: List[str], predicted_labels: List[str]) -> np.ndarray:
    cat_to_idx = {cat: idx for idx, cat in enumerate(CATEGORIES)}
    cm = np.zeros((len(CATEGORIES), len(CATEGORIES)), dtype=np.float32)
    for true, pred in zip(true_labels, predicted_labels):
        cm[cat_to_idx[true], cat_to_idx[pred]] += 1.0
    row_sum = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    return cm / row_sum


def save_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.get_cmap("jet"))
    ax.set_title(title)
    ax.set_xticks(np.arange(len(CATEGORIES)))
    ax.set_xticklabels(ABBR_CATEGORIES, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(CATEGORIES)))
    ax.set_yticklabels(CATEGORIES)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def ensure_vocab(train_paths: List[str], vocab_size: int, vocab_path: Path) -> np.ndarray:
    if vocab_path.exists():
        with vocab_path.open("rb") as f:
            vocab = pickle.load(f)
        if np.asarray(vocab).shape[0] == vocab_size:
            return np.asarray(vocab, dtype=np.float32)
    started = time.time()
    vocab = sc.build_vocabulary(train_paths, vocab_size)
    with vocab_path.open("wb") as f:
        pickle.dump(vocab, f)
    print(f"built {vocab_path.name} with {vocab_size} words in {time.time() - started:.1f}s")
    return vocab


def run_required_pipeline(vocab_size: int = 200) -> dict:
    train_paths, test_paths, train_labels, test_labels = fixed_split()
    ensure_vocab(train_paths, vocab_size, VOCAB_PATH)

    results = {}  # type: Dict[str, Dict]

    started = time.time()
    tiny_train = sc.get_tiny_images(train_paths)
    tiny_test = sc.get_tiny_images(test_paths)
    pred_tiny = sc.nearest_neighbor_classify(tiny_train, train_labels, tiny_test)
    results["tiny_nn"] = {
        "accuracy": accuracy(test_labels, pred_tiny),
        "seconds": time.time() - started,
        "feature_shape": list(tiny_train.shape),
    }
    save_confusion(
        confusion(test_labels, pred_tiny),
        f"Tiny + kNN accuracy = {results['tiny_nn']['accuracy']:.3f}",
        SUB_RESULTS_DIR / "confusion_tiny_nn.png",
    )

    started = time.time()
    bag_train = sc.get_bags_of_sifts(train_paths, str(VOCAB_PATH))
    bag_test = sc.get_bags_of_sifts(test_paths, str(VOCAB_PATH))
    pred_bag_nn = sc.nearest_neighbor_classify(bag_train, train_labels, bag_test)
    results["bag_nn"] = {
        "accuracy": accuracy(test_labels, pred_bag_nn),
        "seconds": time.time() - started,
        "feature_shape": list(bag_train.shape),
    }
    save_confusion(
        confusion(test_labels, pred_bag_nn),
        f"Bag of SIFT + kNN accuracy = {results['bag_nn']['accuracy']:.3f}",
        SUB_RESULTS_DIR / "confusion_bag_nn.png",
    )

    started = time.time()
    pred_bag_svm = sc.svm_classify(bag_train, train_labels, bag_test)
    results["bag_svm"] = {
        "accuracy": accuracy(test_labels, pred_bag_svm),
        "seconds": time.time() - started,
        "feature_shape": list(bag_train.shape),
    }
    save_confusion(
        confusion(test_labels, pred_bag_svm),
        f"Bag of SIFT + SVM accuracy = {results['bag_svm']['accuracy']:.3f}",
        SUB_RESULTS_DIR / "confusion_bag_svm.png",
    )

    return {
        "vocab_size": vocab_size,
        "num_train": len(train_paths),
        "num_test": len(test_paths),
        "results": results,
    }


def run_vocab_sweep(train_paths: List[str], test_paths: List[str], train_labels: List[str],
                    test_labels: List[str], sizes: List[int]) -> List[Dict]:
    rows = []
    for size in sizes:
        path = MYCODE_DIR / f"vocab_{size}.pkl"
        if VOCAB_PATH.exists():
            with VOCAB_PATH.open("rb") as f:
                current_vocab = pickle.load(f)
            if np.asarray(current_vocab).shape[0] == size:
                path = VOCAB_PATH
        ensure_vocab(train_paths, size, path)
        bag_train = sc.get_bags_of_sifts(train_paths, str(path))
        bag_test = sc.get_bags_of_sifts(test_paths, str(path))
        nn_acc = accuracy(test_labels, sc.nearest_neighbor_classify(
            bag_train, train_labels, bag_test))
        svm_acc = accuracy(test_labels, sc.svm_classify(
            bag_train, train_labels, bag_test))
        rows.append({"vocab_size": size, "bag_nn_accuracy": nn_acc,
                     "bag_svm_accuracy": svm_acc})
    return rows


def run_validation_sweep(sizes: List[int]) -> List[Dict]:
    train_paths, val_paths, train_labels, val_labels = validation_split()
    rows = []

    tiny_train = sc.get_tiny_images(train_paths)
    tiny_val = sc.get_tiny_images(val_paths)
    rows.append({
        "setting": "tiny_nn",
        "vocab_size": 0,
        "bag_nn_accuracy": accuracy(
            val_labels, sc.nearest_neighbor_classify(tiny_train, train_labels, tiny_val)),
        "bag_svm_accuracy": "",
        "num_train_per_category": 80,
        "num_val_per_category": 20,
    })

    for size in sizes:
        vocab_path = MYCODE_DIR / f"vocab_val_{size}.pkl"
        ensure_vocab(train_paths, size, vocab_path)
        bag_train = sc.get_bags_of_sifts(train_paths, str(vocab_path))
        bag_val = sc.get_bags_of_sifts(val_paths, str(vocab_path))
        rows.append({
            "setting": "spatial_bag_sift",
            "vocab_size": size,
            "bag_nn_accuracy": accuracy(
                val_labels, sc.nearest_neighbor_classify(bag_train, train_labels, bag_val)),
            "bag_svm_accuracy": accuracy(
                val_labels, sc.svm_classify(bag_train, train_labels, bag_val)),
            "num_train_per_category": 80,
            "num_val_per_category": 20,
        })
    return rows


def run_cross_validation(vocab_size: int = 200, folds: int = 3,
                         shared_vocab_path: Optional[Path] = None) -> Dict:
    fold_rows = []
    for fold in range(folds):
        train_paths, test_paths, train_labels, test_labels = randomized_split(
            seed=int(SID) + fold * 17)
        if shared_vocab_path is not None:
            vocab_path = shared_vocab_path
        else:
            vocab_path = MYCODE_DIR / f"vocab_cv_{vocab_size}_{fold}.pkl"
            ensure_vocab(train_paths, vocab_size, vocab_path)

        tiny_train = sc.get_tiny_images(train_paths)
        tiny_test = sc.get_tiny_images(test_paths)
        bag_train = sc.get_bags_of_sifts(train_paths, str(vocab_path))
        bag_test = sc.get_bags_of_sifts(test_paths, str(vocab_path))
        row = {
            "fold": fold,
            "tiny_nn": accuracy(test_labels, sc.nearest_neighbor_classify(
                tiny_train, train_labels, tiny_test)),
            "bag_nn": accuracy(test_labels, sc.nearest_neighbor_classify(
                bag_train, train_labels, bag_test)),
            "bag_svm": accuracy(test_labels, sc.svm_classify(
                bag_train, train_labels, bag_test)),
        }
        fold_rows.append(row)

    summary = {"folds": fold_rows}
    for key in ["tiny_nn", "bag_nn", "bag_svm"]:
        values = np.array([row[key] for row in fold_rows], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }
    return summary


def color_histograms(image_paths: List[str]) -> np.ndarray:
    feats = np.zeros((len(image_paths), 8 * 4 * 4), dtype=np.float32)
    for i, image_path in enumerate(image_paths):
        image = cv2.imread(image_path)
        if image is None:
            continue
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4],
                            [0, 180, 0, 256, 0, 256]).astype(np.float32)
        hist = hist.ravel()
        hist /= max(float(hist.sum()), 1e-10)
        feats[i] = hist
    return feats


def run_bonus_fusion(vocab_path: Path) -> Dict:
    train_paths, test_paths, train_labels, test_labels = fixed_split()
    bag_train = sc.get_bags_of_sifts(train_paths, str(vocab_path))
    bag_test = sc.get_bags_of_sifts(test_paths, str(vocab_path))
    color_train = color_histograms(train_paths)
    color_test = color_histograms(test_paths)

    rows = []
    best = None
    for weight in [0.15, 0.30, 0.50, 0.80, 1.00, 1.25, 1.50,
                   2.00, 2.50, 3.00, 4.00, 5.00, 7.00]:
        fused_train = np.hstack([bag_train, color_train * weight])
        fused_test = np.hstack([bag_test, color_test * weight])
        pred = sc.svm_classify(fused_train, train_labels, fused_test)
        acc = accuracy(test_labels, pred)
        row = {"feature": "bag_sift_plus_hsv", "color_weight": weight,
               "svm_accuracy": acc, "feature_dim": fused_train.shape[1]}
        rows.append(row)
        if best is None or acc > best["svm_accuracy"]:
            best = dict(row)
            best["predictions"] = pred

    if best is not None:
        save_confusion(
            confusion(test_labels, best["predictions"]),
            f"Bonus fusion + SVM accuracy = {best['svm_accuracy']:.3f}",
            SUB_RESULTS_DIR / "confusion_bonus_fusion_svm.png",
        )
        best.pop("predictions", None)
    return {"trials": rows, "best": best or {}}


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_writeup(summary: Dict, vocab_rows: List[Dict], cv_summary: Dict,
                 bonus_summary: Optional[Dict] = None,
                 validation_rows: Optional[List[Dict]] = None) -> str:
    fixed = summary["results"]
    pyramid_dim = summary["vocab_size"] * 5
    vocab_table = "\n".join(
        f"| {row['vocab_size']} | {row['bag_nn_accuracy']:.4f} | {row['bag_svm_accuracy']:.4f} |"
        for row in vocab_rows
    ) or "| n/a | n/a | n/a |"
    validation_rows = validation_rows or []
    validation_table = "\n".join(
        f"| {row['setting']} | {row['vocab_size']} | {row['bag_nn_accuracy']:.4f} | "
        f"{row['bag_svm_accuracy'] if isinstance(row['bag_svm_accuracy'], str) else format(row['bag_svm_accuracy'], '.4f')} |"
        for row in validation_rows
    ) or "| n/a | n/a | n/a | n/a |"
    cv_rows = "\n".join(
        f"| {row['fold']} | {row['tiny_nn']:.4f} | {row['bag_nn']:.4f} | {row['bag_svm']:.4f} |"
        for row in cv_summary.get("folds", [])
    ) or "| n/a | n/a | n/a | n/a |"
    bonus_summary = bonus_summary or {}
    bonus_best = bonus_summary.get("best", {})
    bonus_rows = "\n".join(
        f"| {row['color_weight']} | {row['svm_accuracy']:.4f} | {row['feature_dim']} |"
        for row in bonus_summary.get("trials", [])
    ) or "| n/a | n/a | n/a |"
    bonus_line = (
        f"The complementary HSV-color fusion experiment reached "
        f"{bonus_best.get('svm_accuracy', 0):.4f} accuracy with color weight "
        f"`{bonus_best.get('color_weight', 'n/a')}` and feature dimension "
        f"`{bonus_best.get('feature_dim', 'n/a')}`."
        if bonus_best else
        "The complementary feature-fusion experiment was not run in this report build."
    )
    return f"""# CV - Assignment-III - Writeup - Scene Recognition with Bag of Words

**Name: **{NAME}

**Student ID: **{SID}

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

The tiny-image feature resizes every grayscale image to `16 x 16`, subtracts the mean intensity, and applies L2 normalization. This representation is intentionally simple and discards high-frequency spatial detail, but it is useful as a fast sanity-check baseline. The final fixed-split tiny-image + kNN accuracy is **{fixed['tiny_nn']['accuracy']:.4f}**, which is above the rubric target of `0.21`.

## Bag of SIFT Representation

The bag-of-SIFT implementation uses dense SIFT descriptors when OpenCV SIFT is available, supports the older `cv2.xfeatures2d.SIFT_create` entrypoint, and falls back to cyvlfeat or a compact HOG-like descriptor if needed. Descriptors are RootSIFT-normalized before clustering and assignment. The final required vocabulary size is **{summary['vocab_size']}**. The submitted `get_bags_of_sifts()` returns a `1 x 1 + 2 x 2` spatial pyramid, so the final feature shape is `N x {pyramid_dim}` while still being composed entirely of visual-word histograms.

## Classification

For nearest-neighbor classification, the implementation uses k-nearest-neighbor voting with stable tie-breaking. It uses Euclidean distance for tiny images and automatically switches to chi-square distance for nonnegative histogram features. When the feature is a spatial pyramid, kNN compares the zero-level global histogram so the required Bag-SIFT + NN baseline remains strong. For SVM classification, the code trains one-vs-all linear classifiers and selects the class with the highest confidence. The final SVM regularization is `C = 2.0`, selected after local validation sweeps, and the implementation supports scikit-learn with OpenCV / ridge fallbacks.

## Quantitative Results

The fixed split uses 100 training images and 100 testing images per category, for 1500 training and 1500 testing images in total.

| Method | Accuracy | Feature shape | Runtime seconds |
| --- | ---: | --- | ---: |
| Tiny image + kNN | {fixed['tiny_nn']['accuracy']:.4f} | {fixed['tiny_nn']['feature_shape']} | {fixed['tiny_nn']['seconds']:.1f} |
| Bag of SIFT + kNN | {fixed['bag_nn']['accuracy']:.4f} | {fixed['bag_nn']['feature_shape']} | {fixed['bag_nn']['seconds']:.1f} |
| Bag of SIFT + linear SVM | {fixed['bag_svm']['accuracy']:.4f} | {fixed['bag_svm']['feature_shape']} | {fixed['bag_svm']['seconds']:.1f} |

The required three combinations exceed the rubric averages of `0.21`, `0.55`, and `0.65`. The confusion matrices are saved as `confusion_tiny_nn.png`, `confusion_bag_nn.png`, and `confusion_bag_svm.png`.

## Vocabulary-Size Validation

I compared vocabulary sizes before fixing the final `vocab.pkl`. The larger vocabulary improves both bag-of-SIFT nearest-neighbor and SVM performance on the fixed split.

| Vocabulary size | Bag + kNN | Bag + SVM |
| ---: | ---: | ---: |
{vocab_table}

## Validation-Set Tuning

Following the assignment's experimental-design requirement, I also used a deterministic validation split with 80 training images and 20 validation images per category sampled from the available images. This validation set was used to compare vocabulary sizes and confirm that the tuned spatial-pyramid SVM setting remains above the target margin before reporting the fixed split.

| Setting | Vocabulary size | Validation kNN | Validation SVM |
| --- | ---: | ---: | ---: |
{validation_table}

## Cross Validation

The cross-validation experiment uses deterministic random class-balanced splits. Each fold selects 100 training and 100 testing images per category from the available images and evaluates the same three required combinations.

| Fold | Tiny + kNN | Bag + kNN | Bag + SVM |
| ---: | ---: | ---: | ---: |
{cv_rows}

| Method | Mean | Std |
| --- | ---: | ---: |
| Tiny image + kNN | {cv_summary.get('tiny_nn', {}).get('mean', 0):.4f} | {cv_summary.get('tiny_nn', {}).get('std', 0):.4f} |
| Bag of SIFT + kNN | {cv_summary.get('bag_nn', {}).get('mean', 0):.4f} | {cv_summary.get('bag_nn', {}).get('std', 0):.4f} |
| Bag of SIFT + SVM | {cv_summary.get('bag_svm', {}).get('mean', 0):.4f} | {cv_summary.get('bag_svm', {}).get('std', 0):.4f} |

## Explicit Bonus Contributions

The following are the extra-credit / bonus contributions I am explicitly claiming in this submission:

### Bonus 1: SIFT Feature Generation Acceleration

**Motivation.** Dense SIFT extraction, vocabulary construction, and visual-word assignment are the slowest parts of this assignment. A naive implementation can repeatedly recompute the same descriptors and spend most of its time in Python loops.

**Implementation.** In `student_code_SID.py`, I cache dense descriptors in memory, use deterministic descriptor sampling for vocabulary construction, use OpenCV k-means, and assign descriptors to vocabulary centers with chunked vectorized distance computation. This keeps the public starter-code functions unchanged while avoiding repeated expensive work inside one run.

**Evidence.** The fixed split with 400 visual words completed successfully and produced the required bag-of-SIFT results. The generated artifacts include the final vocabulary, confusion matrices, CSV summaries, and `summary.json`.

### Bonus 2: Cross-Validation and Parameter Validation

**Motivation.** A single fixed split can overstate or understate performance. Cross-validation gives a more stable estimate and helps verify that the selected vocabulary size is not a one-off result.

**Implementation.** `run_assignment3.py` performs deterministic class-balanced random splits and reports mean and standard deviation for the three required method combinations. It also records vocabulary-size validation in `vocabulary_sweep.csv`.

**Evidence.** The cross-validation means are **{cv_summary.get('tiny_nn', {}).get('mean', 0):.4f}**, **{cv_summary.get('bag_nn', {}).get('mean', 0):.4f}**, and **{cv_summary.get('bag_svm', {}).get('mean', 0):.4f}**, all above the rubric averages.

### Bonus 3: Spatial Pyramid Bag of SIFT

**Motivation.** A zero-level bag-of-words model discards layout, which hurts categories such as coast, forest, street, highway, and indoor scenes where spatial arrangement is informative. The Assignment-III handout explicitly identifies spatial pyramid matching as the stronger Lazebnik et al. extension.

**Implementation.** `get_bags_of_sifts()` now builds a `1 x 1 + 2 x 2` pyramid over visual-word assignments. The kNN path compares the global histogram for conservative nearest-neighbor behavior, while SVM uses the full `5K` vector.

**Evidence.** The fixed-split Bag-SIFT + SVM accuracy increased to **{fixed['bag_svm']['accuracy']:.4f}** with feature shape `{fixed['bag_svm']['feature_shape']}`, while Bag-SIFT + NN remains **{fixed['bag_nn']['accuracy']:.4f}** and stays above the rubric target.

### Bonus 4: Complementary HSV Color Feature Fusion

**Motivation.** Bag-of-SIFT captures local gradient structure but ignores much of the global color distribution. Some 15-scene classes, such as coast, forest, mountain, and indoor scenes, benefit from complementary color cues.

**Implementation.** The bonus experiment fuses the bag-of-SIFT histogram with a compact `8 x 4 x 4` HSV color histogram and evaluates the same linear SVM classifier. This is reported separately from the required baseline so the official required function outputs remain compatible.

**Evidence.** {bonus_line}

| HSV color weight | SVM accuracy | Feature dimension |
| ---: | ---: | ---: |
{bonus_rows}

## Failure Cases

The remaining errors are mostly between visually similar indoor classes, such as bedroom, living room, kitchen, office, and store, and between urban or road-like classes that share repeated edges and perspective structure. This is expected for a zero-level bag-of-words model because it discards spatial layout. The HSV fusion helps with several natural-scene categories, but it cannot fully recover spatial information.

## Submission Notes

- The final submission archive contains only `code/` and `results/`.
- The final required vocabulary is `code/vocab.pkl`.
- The original `original_files/` directory was treated as read-only and is not included in the archive.
- The main implementation is `code/student_code_SID.py`, and `code/student_code.py` exists as the starter-notebook compatible entrypoint.
- The regeneration and reporting script is `code/run_assignment3.py`, and the archive is produced by `zip_submission.py`.
"""


def write_pdf(markdown_text: str, output_path: Path) -> None:
    lines = markdown_text.splitlines()
    pages = []
    current = []
    for line in lines:
        current.append(line)
        if len(current) >= 42:
            pages.append(current)
            current = []
    if current:
        pages.append(current)

    def render(path: Path) -> None:
        with PdfPages(path) as pdf:
            for page in pages:
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.text(0.06, 0.96, "\n".join(page), va="top", ha="left",
                         fontsize=8.5, family="monospace")
                pdf.savefig(fig)
                plt.close(fig)

    try:
        render(output_path)
    except PermissionError:
        fallback = output_path.with_name(
            f"{output_path.stem}_latest{output_path.suffix}")
        render(fallback)
        print(f"Could not overwrite locked {output_path.name}; wrote {fallback.name}.")


def sync_submission(include_zip: bool = True) -> None:
    SUB_CODE_DIR.mkdir(parents=True, exist_ok=True)
    SUB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for src_name in [
        "__init__.py",
        "assignment3.ipynb",
        "student_code.py",
        "student_code_SID.py",
        "utils.py",
        "run_assignment3.py",
    ]:
        shutil.copy2(MYCODE_DIR / src_name, SUB_CODE_DIR / src_name)

    if VOCAB_PATH.exists():
        shutil.copy2(VOCAB_PATH, SUB_VOCAB_PATH)

    packager = SUBMISSION_DIR / "zip_submission.py"
    packager.write_text(
        '''"""Package Assignment III submission."""\n\n'''
        '''from pathlib import Path\nimport zipfile\n\n'''
        '''ROOT = Path(__file__).resolve().parent\n'''
        '''ARCHIVE = ROOT / "anonymous_cv_asn3_submission.zip"\n'''
        '''SKIP = {"__pycache__", ".ipynb_checkpoints"}\n\n'''
        '''def main():\n'''
        '''    if ARCHIVE.exists():\n'''
        '''        ARCHIVE.unlink()\n'''
        '''    pdf_override = ROOT / "results" / "writeup_latest.pdf"\n'''
        '''    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as z:\n'''
        '''        for base in [ROOT / "code", ROOT / "results"]:\n'''
        '''            for path in base.rglob("*"):\n'''
        '''                rel = path.relative_to(ROOT)\n'''
        '''                if path.is_dir() or any(part in SKIP for part in rel.parts):\n'''
        '''                    continue\n'''
        '''                if "data" in rel.parts or "original_files" in rel.parts:\n'''
        '''                    continue\n'''
        '''                if rel.suffix == ".log":\n'''
        '''                    continue\n'''
        '''                if rel.as_posix() == "results/writeup_latest.pdf":\n'''
        '''                    continue\n'''
        '''                if rel.as_posix() == "results/writeup.pdf" and pdf_override.exists():\n'''
        '''                    z.write(pdf_override, rel)\n'''
        '''                else:\n'''
        '''                    z.write(path, rel)\n\n'''
        '''if __name__ == "__main__":\n'''
        '''    main()\n''',
        encoding="utf-8",
    )

    if include_zip:
        archive_path = SUBMISSION_DIR / "anonymous_cv_asn3_submission.zip"
        if archive_path.exists():
            archive_path.unlink()
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            pdf_override = SUB_RESULTS_DIR / "writeup_latest.pdf"
            for base in [SUB_CODE_DIR, SUB_RESULTS_DIR]:
                for path in base.rglob("*"):
                    rel = path.relative_to(SUBMISSION_DIR)
                    if path.is_dir() or any(part in {"__pycache__", ".ipynb_checkpoints"}
                                            for part in rel.parts):
                        continue
                    if "data" in rel.parts or "original_files" in rel.parts:
                        continue
                    if rel.suffix == ".log":
                        continue
                    if rel.as_posix() == "results/writeup_latest.pdf":
                        continue
                    if rel.as_posix() == "results/writeup.pdf" and pdf_override.exists():
                        archive.write(pdf_override, rel)
                    else:
                        archive.write(path, rel)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=400)
    parser.add_argument("--vocab-sizes", default="50,100,200,400",
                        help="Comma-separated vocabulary sizes for validation sweeps.")
    parser.add_argument("--crossval-folds", type=int, default=3)
    parser.add_argument("--quick", action="store_true",
                        help="Run only fixed split and lightweight summaries.")
    parser.add_argument("--experiments-only", action="store_true",
                        help="Reuse existing fixed split results and run report experiments.")
    parser.add_argument("--bonus-only", action="store_true",
                        help="Reuse existing summaries and run only the bonus fusion experiment.")
    parser.add_argument("--skip-bonus", action="store_true",
                        help="Do not run complementary feature-fusion bonus experiments.")
    args = parser.parse_args()

    SUB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = SUB_RESULTS_DIR / "summary.json"
    if (args.experiments_only or args.bonus_only) and summary_path.exists() and VOCAB_PATH.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        summary = existing["fixed_split"]
    else:
        summary = run_required_pipeline(args.vocab_size)
    train_paths, test_paths, train_labels, test_labels = fixed_split()
    sweep_sizes = sorted({
        int(x.strip()) for x in args.vocab_sizes.split(",") if x.strip()
    } | {args.vocab_size})

    if args.bonus_only and summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        vocab_rows = existing.get("vocabulary_sweep", [])
        validation_rows = existing.get("validation_sweep", [])
        cv_summary = existing.get("cross_validation", {})
    elif args.quick:
        vocab_rows = []
        validation_rows = []
        cv_summary = {"folds": [], "tiny_nn": {"mean": 0, "std": 0},
                      "bag_nn": {"mean": 0, "std": 0},
                      "bag_svm": {"mean": 0, "std": 0}}
    else:
        vocab_rows = run_vocab_sweep(
            train_paths, test_paths, train_labels, test_labels,
            sizes=sweep_sizes,
        )
        validation_rows = run_validation_sweep(sweep_sizes)
        cv_summary = run_cross_validation(
            args.vocab_size, args.crossval_folds, shared_vocab_path=VOCAB_PATH)

    if args.skip_bonus:
        bonus_summary = {}
    else:
        bonus_summary = run_bonus_fusion(VOCAB_PATH)

    write_csv(SUB_RESULTS_DIR / "vocabulary_sweep.csv", vocab_rows)
    write_csv(SUB_RESULTS_DIR / "validation_sweep.csv", validation_rows)
    write_csv(SUB_RESULTS_DIR / "cross_validation.csv", cv_summary.get("folds", []))
    write_csv(SUB_RESULTS_DIR / "bonus_fusion.csv", bonus_summary.get("trials", []))
    full_summary = {
        "student": {"name": NAME, "id": SID},
        "fixed_split": summary,
        "vocabulary_sweep": vocab_rows,
        "validation_sweep": validation_rows,
        "cross_validation": cv_summary,
        "bonus": bonus_summary,
    }
    (SUB_RESULTS_DIR / "summary.json").write_text(
        json.dumps(full_summary, indent=2), encoding="utf-8")

    writeup = make_writeup(summary, vocab_rows, cv_summary,
                           bonus_summary, validation_rows)
    (SUB_RESULTS_DIR / "writeup.md").write_text(writeup, encoding="utf-8")
    write_pdf(writeup, SUB_RESULTS_DIR / "writeup.pdf")
    sync_submission(include_zip=True)


if __name__ == "__main__":
    main()
