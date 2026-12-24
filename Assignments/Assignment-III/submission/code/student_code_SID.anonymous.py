"""Scene recognition implementation for Assignment III.

The original starter code expected cyvlfeat and scikit-learn.  The local
runtime for this repository has OpenCV SIFT but may not have those two
packages, so this file keeps the public starter-code API unchanged while using
portable fallbacks where needed.
"""

from collections import defaultdict
import os
import pickle
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np

try:  # Optional in the course environment, unavailable in the local cv env.
    import sklearn.metrics.pairwise as sklearn_pairwise
except Exception:  # pragma: no cover - exercised when sklearn is absent.
    sklearn_pairwise = None

try:
    from sklearn.svm import LinearSVC
except Exception:  # pragma: no cover - exercised when sklearn is absent.
    LinearSVC = None

try:
    import cyvlfeat as vlfeat
    from cyvlfeat.sift.dsift import dsift as vlfeat_dsift
except Exception:  # pragma: no cover - exercised when cyvlfeat is absent.
    vlfeat = None
    vlfeat_dsift = None

from utils import load_image_gray


RANDOM_SEED = anonymous
TINY_IMAGE_SIZE = 16
SIFT_SIZE = 16
VOCAB_STEP = 12
BAG_STEP = 8
VOCAB_SAMPLES_PER_IMAGE = 72
MAX_KMEANS_DESCRIPTORS = 110000
KMEANS_ATTEMPTS = 3
SPATIAL_PYRAMID_LEVELS = (1, 2)
SPATIAL_PYRAMID_WEIGHTS = {1: 0.5, 2: 0.5}
SVM_C = 2.0
EPS = 1e-10

_SIFT = None
_DESCRIPTOR_CACHE = {}  # type: Dict[Tuple[str, int, int], Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]


def _rng_for_key(key: object) -> np.random.RandomState:
    """Create a deterministic RNG from an arbitrary key."""
    text = repr(key).encode("utf-8", "ignore")
    seed = RANDOM_SEED
    for byte in text:
        seed = (seed * 131 + byte) % (2**32 - 1)
    return np.random.RandomState(seed)


def _first_seen_categories(labels: Iterable[str]) -> List[str]:
    categories = []  # type: List[str]
    seen = set()
    for label in labels:
        if label not in seen:
            seen.add(label)
            categories.append(label)
    return categories


def _safe_l2_normalize(feats: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / np.maximum(norms, EPS)


def _image_gray_u8(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Keep compatibility with the starter utility if OpenCV has trouble
        # with an unusual path.
        gray = load_image_gray(path)
        img = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    return img


def _sift_detector():
    global _SIFT
    if _SIFT is None:
        sift_factory = None
        if hasattr(cv2, "SIFT_create"):
            sift_factory = cv2.SIFT_create
        elif hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "SIFT_create"):
            sift_factory = cv2.xfeatures2d.SIFT_create

        if sift_factory is None:
            _SIFT = False
        else:
            try:
                _SIFT = sift_factory(
                    nfeatures=0,
                    nOctaveLayers=3,
                    contrastThreshold=0.01,
                    edgeThreshold=10,
                    sigma=1.6,
                )
            except TypeError:
                _SIFT = sift_factory()
    return _SIFT


def _dense_keypoints(height: int, width: int, step: int, size: int) -> List[cv2.KeyPoint]:
    margin = max(size // 2 + 1, 4)
    if height <= 2 * margin or width <= 2 * margin:
        y_values = np.array([height / 2.0], dtype=np.float32)
        x_values = np.array([width / 2.0], dtype=np.float32)
    else:
        y_values = np.arange(margin, height - margin + 1, step, dtype=np.float32)
        x_values = np.arange(margin, width - margin + 1, step, dtype=np.float32)

    return [cv2.KeyPoint(float(x), float(y), float(size))
            for y in y_values for x in x_values]


def _fallback_dense_descriptors_with_locations(
        gray: np.ndarray, step: int, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Small HOG-like fallback with the same 128-D shape as SIFT."""
    gray_f = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=False)
    h, w = gray.shape
    half = size // 2
    descs = []
    locs = []
    for kp in _dense_keypoints(h, w, step, size):
        x = int(round(kp.pt[0]))
        y = int(round(kp.pt[1]))
        if y - half < 0 or y + half > h or x - half < 0 or x + half > w:
            continue
        patch_mag = mag[y - half:y + half, x - half:x + half]
        patch_ang = angle[y - half:y + half, x - half:x + half]
        hist = np.zeros((4, 4, 8), dtype=np.float32)
        cell = size // 4
        for cy in range(4):
            for cx in range(4):
                m = patch_mag[cy * cell:(cy + 1) * cell, cx * cell:(cx + 1) * cell]
                a = patch_ang[cy * cell:(cy + 1) * cell, cx * cell:(cx + 1) * cell]
                bins = np.floor(a * (8.0 / (2.0 * np.pi))).astype(np.int32) % 8
                hist[cy, cx] = np.bincount(bins.ravel(), weights=m.ravel(), minlength=8)
        descs.append(hist.ravel())
        locs.append(kp.pt)

    if not descs:
        return (np.zeros((0, 128), dtype=np.float32),
                np.zeros((0, 2), dtype=np.float32))
    desc = np.asarray(descs, dtype=np.float32)
    desc = _safe_l2_normalize(desc)
    desc = np.minimum(desc, 0.2)
    desc = _safe_l2_normalize(desc)
    return desc.astype(np.float32), np.asarray(locs, dtype=np.float32)


def _fallback_dense_descriptors(gray: np.ndarray, step: int, size: int) -> np.ndarray:
    desc, _ = _fallback_dense_descriptors_with_locations(gray, step, size)
    return desc


def _rootsift(desc: np.ndarray) -> np.ndarray:
    if desc.size == 0:
        return desc.astype(np.float32)
    desc = desc.astype(np.float32)
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), EPS)
    desc = np.sqrt(desc)
    desc = _safe_l2_normalize(desc)
    return desc.astype(np.float32)


def _call_cyvlfeat_dsift(gray_single: np.ndarray, step: int, size: int):
    """Call cyvlfeat.dsift across the small API differences seen in releases."""
    kwargs_to_try = [
        {"step": step, "size": size, "fast": True},
        {"step": [step, step], "size": size, "fast": True},
        {"step": step, "bin_size": size, "fast": True},
        {"step": [step, step], "bin_size": size, "fast": True},
        {"step": step, "fast": True},
        {"step": [step, step], "fast": True},
    ]
    last_error = None
    for kwargs in kwargs_to_try:
        try:
            return vlfeat_dsift(gray_single, **kwargs)
        except TypeError as exc:
            last_error = exc
    try:
        return vlfeat_dsift(gray_single)
    except TypeError:
        raise last_error


def _dense_sift_with_locations(
        image_path: str, step: int = BAG_STEP,
        size: int = SIFT_SIZE) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Compute dense RootSIFT descriptors and descriptor centers with a cache."""
    key = (os.path.abspath(image_path), int(step), int(size))
    cached = _DESCRIPTOR_CACHE.get(key)
    if cached is not None:
        return cached

    gray = _image_gray_u8(image_path)
    image_shape = (int(gray.shape[0]), int(gray.shape[1]))
    detector = _sift_detector()
    if detector is not False:
        keypoints = _dense_keypoints(gray.shape[0], gray.shape[1], step, size)
        keypoints, desc = detector.compute(gray, keypoints)
        if desc is None:
            desc = np.zeros((0, 128), dtype=np.float32)
            locs = np.zeros((0, 2), dtype=np.float32)
        else:
            locs = np.asarray([kp.pt for kp in keypoints], dtype=np.float32)
        desc = _rootsift(desc)
    elif vlfeat_dsift is not None:
        gray_single = gray.astype(np.float32) / 255.0
        frames, desc = _call_cyvlfeat_dsift(gray_single, step=step, size=size)
        desc = _rootsift(desc)
        locs = np.asarray(frames[:, :2], dtype=np.float32)
    else:
        desc, locs = _fallback_dense_descriptors_with_locations(gray, step, size)

    if locs.shape[0] != desc.shape[0]:
        locs = locs[:desc.shape[0]]
    _DESCRIPTOR_CACHE[key] = (desc.astype(np.float32),
                              locs.astype(np.float32),
                              image_shape)
    return _DESCRIPTOR_CACHE[key]


def _dense_sift(image_path: str, step: int = BAG_STEP, size: int = SIFT_SIZE) -> np.ndarray:
    desc, _, _ = _dense_sift_with_locations(image_path, step=step, size=size)
    return desc


def _sample_descriptors(desc: np.ndarray, count: int, key: object) -> np.ndarray:
    if desc.shape[0] <= count:
        return desc
    rng = _rng_for_key(key)
    idx = rng.choice(desc.shape[0], size=count, replace=False)
    return desc[idx]


def _nearest_centers(data: np.ndarray, centers: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
    data = np.asarray(data, dtype=np.float32)
    centers = np.asarray(centers, dtype=np.float32)
    if data.size == 0:
        return np.zeros((0,), dtype=np.int32)

    center_norms = np.sum(centers * centers, axis=1)[None, :]
    assignments = np.empty(data.shape[0], dtype=np.int32)
    for start in range(0, data.shape[0], chunk_size):
        block = data[start:start + chunk_size]
        block_norms = np.sum(block * block, axis=1)[:, None]
        distances = block_norms + center_norms - 2.0 * np.dot(block, centers.T)
        assignments[start:start + block.shape[0]] = np.argmin(distances, axis=1)
    return assignments


def _histogram_for_assignments(assignments: np.ndarray, vocab_size: int) -> np.ndarray:
    hist = np.bincount(assignments.astype(np.int32), minlength=vocab_size).astype(np.float32)
    hist /= max(float(np.sum(hist)), EPS)
    return hist


def _spatial_pyramid_histogram(assignments: np.ndarray, locs: np.ndarray,
                               image_shape: Tuple[int, int],
                               vocab_size: int) -> np.ndarray:
    """Return full-image plus 2x2 visual-word histograms."""
    if assignments.size == 0:
        feat_dim = vocab_size * sum(level * level for level in SPATIAL_PYRAMID_LEVELS)
        return np.ones((feat_dim,), dtype=np.float32) / float(feat_dim)

    height, width = image_shape
    xs = locs[:, 0]
    ys = locs[:, 1]
    pieces = []
    for level in SPATIAL_PYRAMID_LEVELS:
        weight = SPATIAL_PYRAMID_WEIGHTS.get(level, 1.0)
        for row in range(level):
            y0 = height * float(row) / float(level)
            y1 = height * float(row + 1) / float(level)
            for col in range(level):
                x0 = width * float(col) / float(level)
                x1 = width * float(col + 1) / float(level)
                if level == 1:
                    mask = np.ones(assignments.shape[0], dtype=np.bool_)
                else:
                    mask = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
                pieces.append(_histogram_for_assignments(assignments[mask], vocab_size) * weight)
    feat = np.concatenate(pieces).astype(np.float32)
    norm = np.linalg.norm(feat)
    if norm > EPS:
        feat /= norm
    return feat


def _pairwise_euclidean_block(test_block: np.ndarray, train: np.ndarray) -> np.ndarray:
    test_norms = np.sum(test_block * test_block, axis=1)[:, None]
    train_norms = np.sum(train * train, axis=1)[None, :]
    distances = test_norms + train_norms - 2.0 * np.dot(test_block, train.T)
    return np.maximum(distances, 0.0)


def _pairwise_chi2_block(test_block: np.ndarray, train: np.ndarray,
                         train_chunk_size: int = 512) -> np.ndarray:
    out = np.empty((test_block.shape[0], train.shape[0]), dtype=np.float32)
    for start in range(0, train.shape[0], train_chunk_size):
        train_block = train[start:start + train_chunk_size]
        numerator = (test_block[:, None, :] - train_block[None, :, :]) ** 2
        denominator = test_block[:, None, :] + train_block[None, :, :] + EPS
        out[:, start:start + train_block.shape[0]] = 0.5 * np.sum(
            numerator / denominator, axis=2)
    return out


def _looks_like_histogram(train_feats: np.ndarray, test_feats: np.ndarray) -> bool:
    return (train_feats.size > 0 and test_feats.size > 0 and
            np.min(train_feats) >= -1e-7 and np.min(test_feats) >= -1e-7 and
            train_feats.shape[1] >= 32)


def _global_part_for_distance(feats: np.ndarray) -> np.ndarray:
    """Use the zero-level pyramid segment for nearest-neighbor comparison."""
    if feats.ndim == 2 and feats.shape[1] % 5 == 0 and feats.shape[1] >= 160:
        return feats[:, :feats.shape[1] // 5]
    return feats


def _safe_l1_normalize(feats: np.ndarray) -> np.ndarray:
    sums = np.sum(feats, axis=1, keepdims=True)
    return feats / np.maximum(sums, EPS)


def _vote_from_neighbors(distances: np.ndarray, labels: List[str], k: int) -> str:
    k = max(1, min(k, distances.shape[0]))
    nearest = np.argpartition(distances, k - 1)[:k]
    nearest = nearest[np.argsort(distances[nearest])]

    label_order = {label: i for i, label in enumerate(_first_seen_categories(labels))}
    scores = defaultdict(float)  # type: Dict[str, float]
    closest = {}  # type: Dict[str, float]
    for idx in nearest:
        label = labels[int(idx)]
        dist = float(distances[int(idx)])
        scores[label] += 1.0 / (dist + 1e-6)
        closest[label] = min(closest.get(label, float("inf")), dist)

    return max(scores, key=lambda label: (
        scores[label],
        -closest[label],
        -label_order.get(label, 9999),
    ))


def _prepare_histogram_features(feats: np.ndarray) -> np.ndarray:
    feats = np.asarray(feats, dtype=np.float32)
    if feats.size == 0:
        return feats
    if np.min(feats) >= -1e-7:
        feats = feats / np.maximum(feats.sum(axis=1, keepdims=True), EPS)
        feats = np.sqrt(feats)
        feats = _safe_l2_normalize(feats)
    return feats.astype(np.float32)


def _cv2_one_vs_all_svm(train_feats: np.ndarray, train_labels: List[str],
                        test_feats: np.ndarray, categories: List[str]) -> List[str]:
    if not hasattr(cv2, "ml"):
        raise RuntimeError("OpenCV ml module is unavailable")

    scores = np.empty((test_feats.shape[0], len(categories)), dtype=np.float32)
    train_feats32 = np.asarray(train_feats, dtype=np.float32)
    test_feats32 = np.asarray(test_feats, dtype=np.float32)

    for cat_idx, cat in enumerate(categories):
        y = np.where(np.asarray(train_labels) == cat, 1, -1).astype(np.int32)
        svm = cv2.ml.SVM_create()
        svm.setType(cv2.ml.SVM_C_SVC)
        svm.setKernel(cv2.ml.SVM_LINEAR)
        svm.setC(SVM_C)
        svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS,
                             2000, 1e-5))
        svm.train(train_feats32, cv2.ml.ROW_SAMPLE, y)

        _, raw_train = svm.predict(train_feats32, flags=cv2.ml.StatModel_RAW_OUTPUT)
        _, raw_test = svm.predict(test_feats32, flags=cv2.ml.StatModel_RAW_OUTPUT)
        raw_train = raw_train.ravel().astype(np.float32)
        raw_test = raw_test.ravel().astype(np.float32)

        # OpenCV's raw-output sign convention can differ by build.  Calibrate
        # the direction on the training set so larger always means "more cat".
        pos_mean = float(np.mean(raw_train[y == 1])) if np.any(y == 1) else 0.0
        neg_mean = float(np.mean(raw_train[y == -1])) if np.any(y == -1) else 0.0
        scores[:, cat_idx] = raw_test if pos_mean > neg_mean else -raw_test

    return [categories[int(i)] for i in np.argmax(scores, axis=1)]


def _ridge_one_vs_all(train_feats: np.ndarray, train_labels: List[str],
                      test_feats: np.ndarray, categories: List[str]) -> List[str]:
    x_train = np.asarray(train_feats, dtype=np.float64)
    x_test = np.asarray(test_feats, dtype=np.float64)
    x_train = np.hstack([x_train, np.ones((x_train.shape[0], 1), dtype=np.float64)])
    x_test = np.hstack([x_test, np.ones((x_test.shape[0], 1), dtype=np.float64)])

    y = -np.ones((x_train.shape[0], len(categories)), dtype=np.float64)
    for cat_idx, cat in enumerate(categories):
        y[np.asarray(train_labels) == cat, cat_idx] = 1.0

    reg = 0.01
    a = np.dot(x_train.T, x_train) + reg * np.eye(x_train.shape[1])
    b = np.dot(x_train.T, y)
    weights = np.linalg.solve(a, b)
    scores = np.dot(x_test, weights)
    return [categories[int(i)] for i in np.argmax(scores, axis=1)]


def get_tiny_images(image_paths):
    """
    Build zero-mean, unit-length 16x16 grayscale tiny-image features.
    """
    feats = np.zeros((len(image_paths), TINY_IMAGE_SIZE * TINY_IMAGE_SIZE),
                     dtype=np.float32)
    for i, image_path in enumerate(image_paths):
        gray = _image_gray_u8(image_path)
        tiny = cv2.resize(gray, (TINY_IMAGE_SIZE, TINY_IMAGE_SIZE),
                          interpolation=cv2.INTER_AREA).astype(np.float32)
        tiny = tiny.ravel()
        tiny -= np.mean(tiny)
        norm = np.linalg.norm(tiny)
        if norm > EPS:
            tiny /= norm
        feats[i] = tiny
    return feats


def build_vocabulary(image_paths, vocab_size):
    """
    Sample dense RootSIFT descriptors from the training images and cluster them.
    """
    descriptor_blocks = []
    for image_path in image_paths:
        desc = _dense_sift(image_path, step=VOCAB_STEP, size=SIFT_SIZE)
        if desc.size == 0:
            continue
        sampled = _sample_descriptors(desc, VOCAB_SAMPLES_PER_IMAGE,
                                      (image_path, vocab_size, "vocab"))
        descriptor_blocks.append(sampled)

    if not descriptor_blocks:
        raise ValueError("No SIFT descriptors were found while building vocabulary")

    descriptors = np.vstack(descriptor_blocks).astype(np.float32)
    if descriptors.shape[0] > MAX_KMEANS_DESCRIPTORS:
        rng = _rng_for_key(("kmeans-total", descriptors.shape[0], vocab_size))
        keep = rng.choice(descriptors.shape[0], MAX_KMEANS_DESCRIPTORS,
                          replace=False)
        descriptors = descriptors[keep]

    if vocab_size > descriptors.shape[0]:
        raise ValueError("vocab_size is larger than the number of descriptors")

    cv2.setRNGSeed(RANDOM_SEED)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 1e-4)
    _, _, centers = cv2.kmeans(
        descriptors,
        int(vocab_size),
        None,
        criteria,
        KMEANS_ATTEMPTS,
        cv2.KMEANS_PP_CENTERS,
    )
    return centers.astype(np.float32)


def get_bags_of_sifts(image_paths, vocab_filename):
    """
    Quantize dense RootSIFT descriptors into spatial visual-word histograms.
    """
    with open(vocab_filename, "rb") as f:
        vocab = pickle.load(f)
    vocab = np.asarray(vocab, dtype=np.float32)

    pyramid_cells = sum(level * level for level in SPATIAL_PYRAMID_LEVELS)
    feats = np.zeros((len(image_paths), vocab.shape[0] * pyramid_cells), dtype=np.float32)
    for i, image_path in enumerate(image_paths):
        desc, locs, image_shape = _dense_sift_with_locations(
            image_path, step=BAG_STEP, size=SIFT_SIZE)
        if desc.size == 0:
            feats[i] = 1.0 / float(feats.shape[1])
            continue
        assignments = _nearest_centers(desc, vocab)
        feats[i] = _spatial_pyramid_histogram(
            assignments, locs, image_shape, vocab.shape[0])
    return feats


def nearest_neighbor_classify(train_image_feats, train_labels, test_image_feats,
                              metric='euclidean'):
    """
    Classify test features with a vectorized distance computation and k-NN vote.
    """
    train_feats = np.asarray(train_image_feats, dtype=np.float32)
    test_feats = np.asarray(test_image_feats, dtype=np.float32)
    train_labels = list(train_labels)

    if metric == "euclidean" and _looks_like_histogram(train_feats, test_feats):
        active_metric = "chi2"
    else:
        active_metric = metric

    if active_metric in {"chi2", "histogram"}:
        train_feats = _safe_l1_normalize(_global_part_for_distance(train_feats))
        test_feats = _safe_l1_normalize(_global_part_for_distance(test_feats))

    k = 7 if active_metric in {"chi2", "histogram"} else 5
    test_labels = []  # type: List[str]
    for start in range(0, test_feats.shape[0], 64):
        block = test_feats[start:start + 64]
        if active_metric in {"chi2", "histogram"}:
            distances = _pairwise_chi2_block(block, train_feats)
        elif active_metric == "cosine":
            train_norm = _safe_l2_normalize(train_feats)
            block_norm = _safe_l2_normalize(block)
            distances = 1.0 - np.dot(block_norm, train_norm.T)
        elif sklearn_pairwise is not None:
            distances = sklearn_pairwise.pairwise_distances(
                block, train_feats, metric=active_metric)
        else:
            distances = _pairwise_euclidean_block(block, train_feats)

        for row in distances:
            test_labels.append(_vote_from_neighbors(row, train_labels, k))
    return test_labels


def svm_classify(train_image_feats, train_labels, test_image_feats):
    """
    Train one-vs-all linear classifiers and predict the most confident class.
    """
    categories = _first_seen_categories(train_labels)
    train_feats = _prepare_histogram_features(train_image_feats)
    test_feats = _prepare_histogram_features(test_image_feats)

    if LinearSVC is not None:
        scores = np.empty((test_feats.shape[0], len(categories)), dtype=np.float32)
        for cat_idx, cat in enumerate(categories):
            y = np.where(np.asarray(train_labels) == cat, 1, -1)
            svm = LinearSVC(random_state=RANDOM_SEED, tol=1e-4,
                            loss='squared_hinge', C=SVM_C, max_iter=10000)
            svm.fit(train_feats, y)
            scores[:, cat_idx] = svm.decision_function(test_feats)
        return [categories[int(i)] for i in np.argmax(scores, axis=1)]

    try:
        return _cv2_one_vs_all_svm(train_feats, list(train_labels),
                                   test_feats, categories)
    except Exception:
        return _ridge_one_vs_all(train_feats, list(train_labels),
                                 test_feats, categories)
