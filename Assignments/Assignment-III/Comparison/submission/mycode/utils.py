import os.path as osp
from glob import glob
from random import shuffle
import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def im2single(im):
    return im.astype(np.float32) / 255


def single2im(im):
    im = im * 255
    return im.astype(np.uint8)


def load_image(path):
    return im2single(cv2.imread(path))[:, :, ::-1]


def load_image_gray(path):
    img = load_image(path)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def get_image_paths(data_path, categories, num_train_per_cat=100, fmt='jpg'):
    train_image_paths = []
    test_image_paths = []
    train_labels = []
    test_labels = []
    for cat in categories:
        pth = glob(osp.join(data_path, 'train', cat, '*.{:s}'.format(fmt)))
        pth = sorted(pth)
        shuffle(pth)
        pth = pth[:num_train_per_cat]
        train_image_paths.extend(pth)
        train_labels.extend([cat] * len(pth))
        pth = glob(osp.join(data_path, 'test', cat, '*.{:s}'.format(fmt)))
        pth = sorted(pth)
        shuffle(pth)
        pth = pth[:num_train_per_cat]
        test_image_paths.extend(pth)
        test_labels.extend([cat] * len(pth))
    return train_image_paths, test_image_paths, train_labels, test_labels


def show_results(train_image_paths, test_image_paths, train_labels, test_labels, categories, abbr_categories, predicted_categories):
    cat2idx = {cat: idx for idx, cat in enumerate(categories)}
    y_true = [cat2idx[cat] for cat in test_labels]
    y_pred = [cat2idx[cat] for cat in predicted_categories]
    cm = confusion_matrix(y_true, y_pred)
    cm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]
    acc = np.mean(np.diag(cm))
    plt.figure()
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.get_cmap('jet'))
    plt.title('Confusion matrix. Mean of diagonal = {:4.2f}%'.format(acc * 100))
    tick_marks = np.arange(len(categories))
    plt.tight_layout()
    plt.xticks(tick_marks, abbr_categories, rotation=45)
    plt.yticks(tick_marks, categories)
    return acc, cm
