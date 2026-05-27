import json
import os
import pickle
import random
import time
import numpy as np
from cyvlfeat.sift.dsift import dsift
from cyvlfeat.kmeans import kmeans_quantize
from sklearn.svm import LinearSVC
from utils import get_image_paths, load_image_gray


CATEGORIES = ['Kitchen', 'Store', 'Bedroom', 'LivingRoom', 'Office', 'Industrial', 'Suburb', 'InsideCity', 'TallBuilding', 'Street', 'Highway', 'OpenCountry', 'Coast', 'Mountain', 'Forest']
SEED = 7
STEP = 5


def data_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))


def assets_path():
    path = os.path.join(os.path.dirname(__file__), 'report_assets')
    if not os.path.isdir(path):
        os.makedirs(path)
    return path


def paths():
    random.seed(SEED)
    np.random.seed(SEED)
    return get_image_paths(data_path(), CATEGORIES, 100)


def histogram(assignments, size):
    if len(assignments) == 0:
        return np.zeros(size, dtype=np.float32)
    h = np.bincount(assignments.astype(np.int32), minlength=size).astype(np.float32)
    s = np.sum(h)
    if s > 1e-12:
        h = h / s
    return h


def spatial_features(image_paths, vocab_path):
    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    vocab = np.asarray(vocab, dtype=np.float32)
    size = vocab.shape[0]
    feats = np.zeros((len(image_paths), size * 5), dtype=np.float32)
    for i, path in enumerate(image_paths):
        img = load_image_gray(path)
        frames, descriptors = dsift(img, step=STEP, fast=True)
        if descriptors is None or len(descriptors) == 0:
            continue
        assignments = kmeans_quantize(descriptors.astype(np.float32), vocab)
        full = histogram(assignments, size) * 0.5
        h, w = img.shape
        xs = frames[:, 0]
        ys = frames[:, 1]
        cells = []
        for y0, y1 in [(0, h / 2.0), (h / 2.0, h + 1)]:
            for x0, x1 in [(0, w / 2.0), (w / 2.0, w + 1)]:
                mask = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
                cells.append(histogram(assignments[mask], size) * 0.5)
        vec = np.concatenate([full] + cells).astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 1e-12:
            vec = vec / norm
        feats[i] = vec
    return feats


def classify(train_feats, train_labels, test_feats):
    categories = sorted(list(set(train_labels)))
    scores = np.zeros((test_feats.shape[0], len(categories)), dtype=np.float32)
    for i, category in enumerate(categories):
        y = np.array([1 if label == category else -1 for label in train_labels], dtype=np.int32)
        svm = LinearSVC(random_state=SEED, tol=1e-5, loss='hinge', C=10.0, max_iter=5000)
        svm.fit(train_feats, y)
        scores[:, i] = svm.decision_function(test_feats)
    return [categories[i] for i in np.argmax(scores, axis=1)]


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def main():
    train_paths, test_paths, train_labels, test_labels = paths()
    vocab_path = os.path.join(os.path.dirname(__file__), 'vocab.pkl')
    start = time.time()
    train_feats = spatial_features(train_paths, vocab_path)
    test_feats = spatial_features(test_paths, vocab_path)
    feature_time = time.time() - start
    start = time.time()
    pred = classify(train_feats, train_labels, test_feats)
    classify_time = time.time() - start
    result = {'accuracy': accuracy(test_labels, pred), 'feature_time': feature_time, 'classify_time': classify_time, 'dimension': int(train_feats.shape[1])}
    with open(os.path.join(assets_path(), 'spatial_pyramid_results.json'), 'w') as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
