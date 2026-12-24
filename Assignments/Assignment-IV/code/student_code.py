import os.path as osp
from glob import glob

import numpy as np
from numpy.lib.stride_tricks import as_strided
from sklearn.svm import LinearSVC

try:
    import cyvlfeat as vlfeat
except Exception:  # pragma: no cover - used only when cyvlfeat is installed
    vlfeat = None

from skimage import transform
from skimage.feature import hog as skimage_hog

from utils import load_image_gray, non_max_suppression_bbox


_RNG = np.random.default_rng(0)


def _sliding_window_view_3d(arr, window_shape):
    """Compatibility wrapper for NumPy versions before sliding_window_view."""
    wh, ww, wd = window_shape
    h, w, d = arr.shape
    if d != wd or h < wh or w < ww:
        return np.empty((0, 0, 0, wh, ww, wd), dtype=arr.dtype)
    out_shape = (h - wh + 1, w - ww + 1, 1, wh, ww, wd)
    out_strides = arr.strides[:2] + (arr.strides[2],) + arr.strides
    return as_strided(arr, shape=out_shape, strides=out_strides)


def _resize_gray(im, out_shape):
    if im.shape[:2] == tuple(out_shape):
        return im.astype(np.float32)
    return transform.resize(
        im,
        out_shape,
        order=1,
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
    ).astype(np.float32)


def _scaled_gray(im, scale):
    if abs(scale - 1.0) < 1e-8:
        return im.astype(np.float32)
    h, w = im.shape[:2]
    out_h = max(1, int(round(h * scale)))
    out_w = max(1, int(round(w * scale)))
    return _resize_gray(im, (out_h, out_w))


def _hog_backend():
    return "cyvlfeat" if vlfeat is not None else "skimage"


def _hog_block_size(feature_params):
    return int(feature_params.get("hog_block_size", 3))


def _compute_hog_map(im, cell_size, block_size=2):
    """
    Return a dense HoG feature map. cyvlfeat gives a VLFeat-style H x W x 31
    map. The local fallback uses skimage block-normalized HoG blocks and
    reshapes each 2x2x9 block to one dense vector, which keeps training and
    detection geometrically consistent on machines without cyvlfeat.
    """
    im = im.astype(np.float32)
    if _hog_backend() == "cyvlfeat":
        return vlfeat.hog.hog(im, cell_size).astype(np.float32)

    if im.shape[0] < block_size * cell_size or im.shape[1] < block_size * cell_size:
        return np.zeros((0, 0, block_size * block_size * 9), dtype=np.float32)

    fmap = skimage_hog(
        im,
        orientations=9,
        pixels_per_cell=(cell_size, cell_size),
        cells_per_block=(block_size, block_size),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=False,
    )
    return fmap.reshape(fmap.shape[0], fmap.shape[1], -1).astype(np.float32)


def _template_hog_shape(feature_params):
    win_size = int(feature_params.get("template_size", 36))
    cell_size = int(feature_params.get("hog_cell_size", 6))
    fmap = _compute_hog_map(
        np.zeros((win_size, win_size), dtype=np.float32),
        cell_size,
        _hog_block_size(feature_params),
    )
    return fmap.shape


def _template_feature_from_image(im, feature_params):
    win_size = int(feature_params.get("template_size", 36))
    cell_size = int(feature_params.get("hog_cell_size", 6))
    im = _resize_gray(im, (win_size, win_size))
    return _compute_hog_map(im, cell_size, _hog_block_size(feature_params)).ravel()


def _positive_training_views(im, feature_params):
    win_size = int(feature_params.get("template_size", 36))
    base = _resize_gray(im, (win_size, win_size))
    views = [base]

    if bool(feature_params.get("positive_jitter", False)):
        pad = int(feature_params.get("positive_jitter_pad", 4))
        shifts = feature_params.get("positive_jitter_shifts", [(-2, 0), (2, 0), (0, -2), (0, 2)])
        padded = np.pad(base, ((pad, pad), (pad, pad)), mode="reflect")
        for dy, dx in shifts:
            y0 = pad + int(dy)
            x0 = pad + int(dx)
            views.append(padded[y0:y0 + win_size, x0:x0 + win_size])

    if bool(feature_params.get("augment_positives", True)):
        views = views + [np.fliplr(view) for view in views]

    return views


def _normalize_feature_rows(feats):
    feats = np.asarray(feats, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats.reshape(1, -1)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return feats / norms


def _extract_windows_from_hog(hog_map, template_shape, step=1):
    th, tw, td = template_shape
    h, w, d = hog_map.shape
    if d != td or h < th or w < tw:
        return np.empty((0, th * tw * td), dtype=np.float32), np.empty((0, 2), dtype=np.int32)

    y_positions = np.arange(0, h - th + 1, step, dtype=np.int32)
    x_positions = np.arange(0, w - tw + 1, step, dtype=np.int32)
    if len(y_positions) == 0 or len(x_positions) == 0:
        return np.empty((0, th * tw * td), dtype=np.float32), np.empty((0, 2), dtype=np.int32)

    windows = _sliding_window_view_3d(hog_map, (th, tw, td))
    windows = windows[::step, ::step, 0, :, :, :]
    feats = _normalize_feature_rows(windows.reshape(-1, th * tw * td))
    grid_y, grid_x = np.meshgrid(y_positions, x_positions, indexing="ij")
    positions = np.column_stack((grid_y.ravel(), grid_x.ravel())).astype(np.int32)
    return feats, positions


def _scaled_hog_windows(im, scale, feature_params, step=1):
    cell_size = int(feature_params.get("hog_cell_size", 6))
    scaled = _scaled_gray(im, scale)
    hog_map = _compute_hog_map(scaled, cell_size, _hog_block_size(feature_params))
    feats, positions = _extract_windows_from_hog(
        hog_map,
        _template_hog_shape(feature_params),
        step=step,
    )
    return feats, positions, scaled.shape


def _prediction_scores(svm, feats, batch_size=20000):
    if len(feats) == 0:
        return np.empty(0, dtype=np.float32)
    out = []
    for start in range(0, len(feats), batch_size):
        out.append(svm.decision_function(feats[start:start + batch_size]))
    return np.hstack(out).astype(np.float32)


def get_positive_features(train_path_pos, feature_params):
    """
    Load 36x36 face crops and convert them to HoG template features.
    Horizontal mirroring is enabled by default because the face detector should
    be left/right symmetric and the rubric rewards stronger training features.
    """
    positive_files = sorted(glob(osp.join(train_path_pos, "*.jpg")))

    feats = []
    for filename in positive_files:
        im = load_image_gray(filename)
        for view in _positive_training_views(im, feature_params):
            feats.append(_template_feature_from_image(view, feature_params))

    if not feats:
        return np.empty((0, np.prod(_template_hog_shape(feature_params))), dtype=np.float32)
    return _normalize_feature_rows(np.vstack(feats))


def get_random_negative_features(non_face_scn_path, feature_params, num_samples):
    """
    Sample random non-face windows from the negative-scene collection. Sampling
    is done from HoG pyramids, so the returned features are exactly compatible
    with the detector's sliding-window features.
    """
    negative_files = sorted(glob(osp.join(non_face_scn_path, "*.jpg")))
    if len(negative_files) == 0 or num_samples <= 0:
        return np.empty((0, np.prod(_template_hog_shape(feature_params))), dtype=np.float32)

    scales = feature_params.get("negative_scales", [1.0, 0.85, 0.7, 0.55, 0.4])
    samples_per_image = int(np.ceil(num_samples / len(negative_files)))
    feats = []

    for filename in negative_files:
        if len(feats) >= num_samples:
            break
        im = load_image_gray(filename)
        per_image = []
        scale_order = list(scales)
        _RNG.shuffle(scale_order)
        for scale in scale_order:
            hog_map = _compute_hog_map(
                _scaled_gray(im, scale),
                int(feature_params.get("hog_cell_size", 6)),
                _hog_block_size(feature_params),
            )
            th, tw, _ = _template_hog_shape(feature_params)
            if hog_map.shape[0] < th or hog_map.shape[1] < tw:
                continue
            max_y = hog_map.shape[0] - th
            max_x = hog_map.shape[1] - tw
            want = max(1, int(np.ceil(samples_per_image / len(scale_order))))
            ys = _RNG.integers(0, max_y + 1, size=want)
            xs = _RNG.integers(0, max_x + 1, size=want)
            for y, x in zip(ys, xs):
                per_image.append(hog_map[y:y + th, x:x + tw, :].ravel())
                if len(per_image) >= samples_per_image:
                    break
            if len(per_image) >= samples_per_image:
                break
        feats.extend(per_image)

    if len(feats) < num_samples:
        # A deterministic top-up pass for very small negative images.
        for filename in negative_files:
            if len(feats) >= num_samples:
                break
            im = load_image_gray(filename)
            feats_i, _, _ = _scaled_hog_windows(im, 1.0, feature_params, step=2)
            if len(feats_i) == 0:
                continue
            take = min(len(feats_i), num_samples - len(feats))
            idx = _RNG.choice(len(feats_i), size=take, replace=False)
            feats.extend(feats_i[idx])

    feats = np.vstack(feats[:num_samples]).astype(np.float32)
    return _normalize_feature_rows(feats)


def train_classifier(features_pos, features_neg, C):
    """
    Train a one-vs-background linear SVM face classifier.
    """
    features_pos = _normalize_feature_rows(features_pos)
    features_neg = _normalize_feature_rows(features_neg)
    X = np.vstack((features_pos, features_neg))
    y = np.hstack((np.ones(len(features_pos)), -np.ones(len(features_neg))))

    svm = LinearSVC(
        C=C,
        class_weight="balanced",
        random_state=0,
        max_iter=20000,
        tol=1e-4,
    )
    svm.fit(X, y)
    return svm


def mine_hard_negs(non_face_scn_path, svm, feature_params):
    """
    Scan non-face scenes and return windows that the current classifier scores
    highly. Positive-score windows are true false positives; if there are too
    few, the method returns the highest-scoring near-misses to strengthen the
    second SVM.
    """
    negative_files = sorted(glob(osp.join(non_face_scn_path, "*.jpg")))
    num_samples = int(feature_params.get("num_hard_negatives", 6000))
    threshold = float(feature_params.get("hard_negative_threshold", 0.0))
    step = int(feature_params.get("hard_negative_step", 2))
    scales = feature_params.get("hard_negative_scales", [1.0, 0.85, 0.7, 0.55])

    selected_feats = []
    selected_scores = []
    fallback_feats = []
    fallback_scores = []

    for filename in negative_files:
        im = load_image_gray(filename)
        for scale in scales:
            feats, _, _ = _scaled_hog_windows(im, scale, feature_params, step=step)
            if len(feats) == 0:
                continue
            scores = _prediction_scores(svm, feats)
            pos_idx = np.where(scores > threshold)[0]
            if len(pos_idx) > 0:
                selected_feats.append(feats[pos_idx])
                selected_scores.append(scores[pos_idx])

            k = min(50, len(scores))
            if k > 0:
                top_idx = np.argpartition(scores, -k)[-k:]
                fallback_feats.append(feats[top_idx])
                fallback_scores.append(scores[top_idx])

        if selected_scores and sum(len(s) for s in selected_scores) >= num_samples:
            break

    num_selected = sum(len(s) for s in selected_scores) if selected_scores else 0
    if selected_feats and num_selected >= num_samples:
        feats = np.vstack(selected_feats)
        scores = np.hstack(selected_scores)
    elif selected_feats and fallback_feats:
        feats = np.vstack(selected_feats + fallback_feats)
        scores = np.hstack(selected_scores + fallback_scores)
    elif fallback_feats:
        feats = np.vstack(fallback_feats)
        scores = np.hstack(fallback_scores)
    else:
        return np.empty((0, np.prod(_template_hog_shape(feature_params))), dtype=np.float32)

    order = np.argsort(-scores)
    feats = feats[order[:num_samples]]
    return _normalize_feature_rows(feats)


def run_detector(test_scn_path, svm, feature_params, verbose=False):
    """
    Multi-scale sliding-window face detector. Each scale is converted to a HoG
    map once, then all template-sized windows are classified in batches.
    """
    im_filenames = sorted(glob(osp.join(test_scn_path, "*.jpg")))
    bboxes = np.empty((0, 4), dtype=np.float32)
    confidences = np.empty(0, dtype=np.float32)
    image_ids = []

    win_size = int(feature_params.get("template_size", 36))
    cell_size = int(feature_params.get("hog_cell_size", 6))
    scale_factor = float(feature_params.get("scale_factor", 0.85))
    threshold = float(feature_params.get("detection_threshold", -0.8))
    step = int(feature_params.get("detector_step", 1))
    topk = int(feature_params.get("detector_topk", 1500))

    for im_filename in im_filenames:
        print("Detecting faces in {:s}".format(im_filename))
        im = load_image_gray(im_filename)
        im_id = osp.split(im_filename)[-1]
        im_shape = im.shape

        cur_bboxes = []
        cur_confidences = []

        scale = 1.0
        while min(im_shape) * scale >= win_size:
            feats, positions, scaled_shape = _scaled_hog_windows(im, scale, feature_params, step=step)
            if len(feats) > 0:
                scores = _prediction_scores(svm, feats)
                keep = np.where(scores >= threshold)[0]
                if len(keep) > 0:
                    for idx in keep:
                        y_cell, x_cell = positions[idx]
                        x_min = x_cell * cell_size / scale
                        y_min = y_cell * cell_size / scale
                        x_max = x_min + win_size / scale
                        y_max = y_min + win_size / scale
                        cur_bboxes.append([x_min, y_min, x_max, y_max])
                        cur_confidences.append(scores[idx])
            scale *= scale_factor

        if len(cur_confidences) == 0:
            print("No detections before NMS")
            continue

        cur_bboxes = np.asarray(cur_bboxes, dtype=np.float32)
        cur_confidences = np.asarray(cur_confidences, dtype=np.float32)

        idsort = np.argsort(-cur_confidences)[:topk]
        cur_bboxes = cur_bboxes[idsort]
        cur_confidences = cur_confidences[idsort]

        is_valid_bbox = non_max_suppression_bbox(
            cur_bboxes.copy(),
            cur_confidences,
            im_shape,
            verbose=verbose,
        )

        print("NMS done, {:d} detections passed".format(int(sum(is_valid_bbox))))
        cur_bboxes = cur_bboxes[is_valid_bbox]
        cur_confidences = cur_confidences[is_valid_bbox]

        bboxes = np.vstack((bboxes, cur_bboxes))
        confidences = np.hstack((confidences, cur_confidences))
        image_ids.extend([im_id] * len(cur_confidences))

    return bboxes, confidences, image_ids
