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
from utils import get_image_paths
import student_code as sc


CATEGORIES = ['Kitchen', 'Store', 'Bedroom', 'LivingRoom', 'Office', 'Industrial', 'Suburb', 'InsideCity', 'TallBuilding', 'Street', 'Highway', 'OpenCountry', 'Coast', 'Mountain', 'Forest']
SEED = 17


def root_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def data_path():
    return os.path.join(root_path(), 'data')


def assets_path():
    path = os.path.join(os.path.dirname(__file__), 'report_assets')
    if not os.path.isdir(path):
        os.makedirs(path)
    return path


def all_paths():
    data = {}
    for category in CATEGORIES:
        paths = []
        for part in ['train', 'test']:
            folder = os.path.join(data_path(), part, category)
            paths.extend([os.path.join(folder, p) for p in sorted(os.listdir(folder)) if p.endswith('.jpg')])
        data[category] = paths
    return data


def split_round(data, seed, per_cat):
    rng = random.Random(seed)
    train_paths = []
    test_paths = []
    train_labels = []
    test_labels = []
    for category in CATEGORIES:
        paths = list(data[category])
        rng.shuffle(paths)
        train = paths[:per_cat]
        test = paths[per_cat:per_cat * 2]
        train_paths.extend(train)
        test_paths.extend(test)
        train_labels.extend([category] * len(train))
        test_labels.extend([category] * len(test))
    return train_paths, test_paths, train_labels, test_labels


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def run_round(index, data, per_cat, vocab_size):
    seed = SEED + index * 31
    train_paths, test_paths, train_labels, test_labels = split_round(data, seed, per_cat)
    start = time.time()
    train_tiny = sc.get_tiny_images(train_paths)
    test_tiny = sc.get_tiny_images(test_paths)
    pred_tiny = sc.nearest_neighbor_classify(train_tiny, train_labels, test_tiny)
    tiny_time = time.time() - start
    vocab_file = os.path.join(assets_path(), 'cv_vocab_{}_{}.pkl'.format(index, vocab_size))
    start = time.time()
    vocab = sc.build_vocabulary(train_paths, vocab_size)
    with open(vocab_file, 'wb') as f:
        pickle.dump(vocab, f)
    vocab_time = time.time() - start
    start = time.time()
    train_bow = sc.get_bags_of_sifts(train_paths, vocab_file)
    test_bow = sc.get_bags_of_sifts(test_paths, vocab_file)
    bow_time = time.time() - start
    start = time.time()
    pred_nn = sc.nearest_neighbor_classify(train_bow, train_labels, test_bow, metric='chi2')
    nn_time = time.time() - start
    start = time.time()
    pred_svm = sc.svm_classify(train_bow, train_labels, test_bow)
    svm_time = time.time() - start
    return {'round': index, 'tiny_nn': accuracy(test_labels, pred_tiny), 'sift_nn': accuracy(test_labels, pred_nn), 'sift_svm': accuracy(test_labels, pred_svm), 'tiny_time': tiny_time, 'vocab_time': vocab_time, 'bow_time': bow_time, 'nn_time': nn_time, 'svm_time': svm_time}


def summarize(rows):
    summary = {}
    for key in ['tiny_nn', 'sift_nn', 'sift_svm']:
        values = np.array([row[key] for row in rows], dtype=np.float32)
        summary[key] = {'mean': float(np.mean(values)), 'std': float(np.std(values))}
    return summary


def save_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def plot_summary(summary):
    keys = ['tiny_nn', 'sift_nn', 'sift_svm']
    labels = ['Tiny NN', 'BoSIFT NN', 'BoSIFT SVM']
    means = [summary[k]['mean'] for k in keys]
    stds = [summary[k]['std'] for k in keys]
    plt.figure(figsize=(6, 4))
    plt.bar(np.arange(len(keys)), means, yerr=stds, capsize=5)
    plt.xticks(np.arange(len(keys)), labels, rotation=15)
    plt.ylim(0, 1)
    plt.ylabel('Accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join(assets_path(), 'cross_validation_summary.png'), dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--per-cat', type=int, default=100)
    parser.add_argument('--vocab-size', type=int, default=200)
    args = parser.parse_args()
    data = all_paths()
    rows = []
    for index in range(args.rounds):
        row = run_round(index, data, args.per_cat, args.vocab_size)
        rows.append(row)
        save_json(os.path.join(assets_path(), 'cross_validation_partial.json'), {'rows': rows, 'summary': summarize(rows)})
        print(json.dumps(row, indent=2, sort_keys=True))
    summary = summarize(rows)
    plot_summary(summary)
    output = {'rows': rows, 'summary': summary, 'rounds': args.rounds, 'per_category': args.per_cat, 'vocab_size': args.vocab_size}
    save_json(os.path.join(assets_path(), 'cross_validation_results.json'), output)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
