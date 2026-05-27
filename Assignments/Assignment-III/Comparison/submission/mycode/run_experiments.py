import argparse
import json
import os
import pickle
import random
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from utils import get_image_paths
import student_code as sc


CATEGORIES = ['Kitchen', 'Store', 'Bedroom', 'LivingRoom', 'Office', 'Industrial', 'Suburb', 'InsideCity', 'TallBuilding', 'Street', 'Highway', 'OpenCountry', 'Coast', 'Mountain', 'Forest']
ABBR = ['Kit', 'Sto', 'Bed', 'Liv', 'Off', 'Ind', 'Sub', 'Cty', 'Bld', 'St', 'HW', 'OC', 'Cst', 'Mnt', 'For']
SEED = 7


def root_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def data_path():
    return os.path.join(root_path(), 'data')


def assets_path():
    path = os.path.join(os.path.dirname(__file__), 'report_assets')
    if not os.path.isdir(path):
        os.makedirs(path)
    return path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def save_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def save_confusion(y_true, y_pred, name):
    cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)
    cmn = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cmn, interpolation='nearest', cmap=plt.cm.get_cmap('jet'))
    ax.set_title(name)
    ticks = np.arange(len(CATEGORIES))
    ax.set_xticks(ticks)
    ax.set_xticklabels(ABBR, rotation=45)
    ax.set_yticks(ticks)
    ax.set_yticklabels(CATEGORIES)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.subplots_adjust(left=0.22, bottom=0.16, right=0.88, top=0.9)
    path = os.path.join(assets_path(), name.lower().replace(' ', '_') + '.png')
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def timed(call):
    start = time.time()
    value = call()
    return value, time.time() - start


def fixed_paths(num_per_cat):
    set_seed(SEED)
    return get_image_paths(data_path(), CATEGORIES, num_per_cat)


def ensure_vocab(train_paths, vocab_size, name):
    path = os.path.join(os.path.dirname(__file__), name)
    if os.path.isfile(path):
        with open(path, 'rb') as f:
            vocab = pickle.load(f)
        if tuple(vocab.shape) == (vocab_size, 128):
            return path, 0.0, tuple(vocab.shape)
    vocab, elapsed = timed(lambda: sc.build_vocabulary(train_paths, vocab_size))
    with open(path, 'wb') as f:
        pickle.dump(vocab, f)
    return path, elapsed, tuple(vocab.shape)


def baseline(num_per_cat, vocab_size):
    train_paths, test_paths, train_labels, test_labels = fixed_paths(num_per_cat)
    result = {'num_per_category': num_per_cat, 'vocab_size': vocab_size, 'methods': {}}
    train_tiny, t1 = timed(lambda: sc.get_tiny_images(train_paths))
    test_tiny, t2 = timed(lambda: sc.get_tiny_images(test_paths))
    pred, t3 = timed(lambda: sc.nearest_neighbor_classify(train_tiny, train_labels, test_tiny))
    acc = accuracy(test_labels, pred)
    result['methods']['tiny_nn'] = {'accuracy': acc, 'feature_time': t1 + t2, 'classify_time': t3, 'confusion': save_confusion(test_labels, pred, 'Tiny NN')}
    vocab_path, vt, shape = ensure_vocab(train_paths, vocab_size, 'vocab.pkl')
    train_bow, b1 = timed(lambda: sc.get_bags_of_sifts(train_paths, vocab_path))
    test_bow, b2 = timed(lambda: sc.get_bags_of_sifts(test_paths, vocab_path))
    pred, nnt = timed(lambda: sc.nearest_neighbor_classify(train_bow, train_labels, test_bow, metric='chi2'))
    acc = accuracy(test_labels, pred)
    result['methods']['sift_nn'] = {'accuracy': acc, 'vocab_time': vt, 'vocab_shape': shape, 'feature_time': b1 + b2, 'classify_time': nnt, 'confusion': save_confusion(test_labels, pred, 'SIFT NN')}
    pred, svmt = timed(lambda: sc.svm_classify(train_bow, train_labels, test_bow))
    acc = accuracy(test_labels, pred)
    result['methods']['sift_svm'] = {'accuracy': acc, 'feature_time': 0.0, 'classify_time': svmt, 'confusion': save_confusion(test_labels, pred, 'SIFT SVM')}
    save_json(os.path.join(assets_path(), 'baseline_results.json'), result)
    return result


def validation_split(per_cat_train, per_cat_val):
    set_seed(SEED)
    train_paths = []
    val_paths = []
    train_labels = []
    val_labels = []
    for category in CATEGORIES:
        paths = []
        for part in ['train', 'test']:
            folder = os.path.join(data_path(), part, category)
            paths.extend([os.path.join(folder, p) for p in sorted(os.listdir(folder)) if p.endswith('.jpg')])
        random.shuffle(paths)
        train_paths.extend(paths[:per_cat_train])
        val_paths.extend(paths[per_cat_train:per_cat_train + per_cat_val])
        train_labels.extend([category] * per_cat_train)
        val_labels.extend([category] * per_cat_val)
    return train_paths, val_paths, train_labels, val_labels


def validation(vocab_sizes):
    train_paths, val_paths, train_labels, val_labels = validation_split(80, 20)
    rows = []
    train_tiny = sc.get_tiny_images(train_paths)
    val_tiny = sc.get_tiny_images(val_paths)
    pred = sc.nearest_neighbor_classify(train_tiny, train_labels, val_tiny)
    rows.append({'setting': 'tiny_nn', 'vocab_size': 0, 'nn_accuracy': accuracy(val_labels, pred), 'svm_accuracy': None, 'time': 0.0})
    for vocab_size in vocab_sizes:
        start = time.time()
        vocab_path, vt, shape = ensure_vocab(train_paths, vocab_size, 'vocab_{}.pkl'.format(vocab_size))
        train_bow = sc.get_bags_of_sifts(train_paths, vocab_path)
        val_bow = sc.get_bags_of_sifts(val_paths, vocab_path)
        pred_nn = sc.nearest_neighbor_classify(train_bow, train_labels, val_bow, metric='chi2')
        pred_svm = sc.svm_classify(train_bow, train_labels, val_bow)
        rows.append({'setting': 'sift', 'vocab_size': vocab_size, 'nn_accuracy': accuracy(val_labels, pred_nn), 'svm_accuracy': accuracy(val_labels, pred_svm), 'time': time.time() - start})
    save_json(os.path.join(assets_path(), 'validation_results.json'), rows)
    plot_vocab(rows)
    return rows


def plot_vocab(rows):
    xs = [r['vocab_size'] for r in rows if r['setting'] == 'sift']
    nn = [r['nn_accuracy'] for r in rows if r['setting'] == 'sift']
    svm = [r['svm_accuracy'] for r in rows if r['setting'] == 'sift']
    plt.figure(figsize=(7, 4))
    plt.plot(xs, nn, marker='o', label='BoSIFT + NN')
    plt.plot(xs, svm, marker='o', label='BoSIFT + SVM')
    plt.xlabel('Vocabulary size')
    plt.ylabel('Validation accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(assets_path(), 'vocabulary_size_accuracy.png'), dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['baseline', 'validation', 'all'], default='all')
    parser.add_argument('--num-per-cat', type=int, default=100)
    parser.add_argument('--vocab-size', type=int, default=200)
    parser.add_argument('--vocab-sizes', default='10,20,50,100,200,400')
    args = parser.parse_args()
    outputs = {}
    if args.mode in ['baseline', 'all']:
        outputs['baseline'] = baseline(args.num_per_cat, args.vocab_size)
    if args.mode in ['validation', 'all']:
        sizes = [int(x.strip()) for x in args.vocab_sizes.split(',') if x.strip()]
        outputs['validation'] = validation(sizes)
    save_json(os.path.join(assets_path(), 'run_summary.json'), outputs)
    print(json.dumps(outputs, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
