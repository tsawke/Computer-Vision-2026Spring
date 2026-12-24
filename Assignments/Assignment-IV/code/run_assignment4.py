import argparse
import json
import os
import os.path as osp
import shutil
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = osp.dirname(osp.abspath(__file__))
ASN_DIR = osp.abspath(osp.join(THIS_DIR, ".."))
if not osp.isdir(osp.join(ASN_DIR, "data")):
    parent_dir = osp.abspath(osp.join(ASN_DIR, ".."))
    if osp.isdir(osp.join(parent_dir, "data")):
        ASN_DIR = parent_dir
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import student_code as sc
from utils import evaluate_detections, load_image, visualize_hog


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def average_precision(confidences, tp, fp, label_filename):
    with open(label_filename, "r") as f:
        npos = sum(1 for _ in f)

    order = np.argsort(-confidences)
    tp_sorted = tp[order]
    fp_sorted = fp[order]
    rec = np.cumsum(tp_sorted) / max(npos, 1)
    prec = np.cumsum(tp_sorted) / np.maximum(np.cumsum(tp_sorted) + np.cumsum(fp_sorted), 1)

    mrec = np.hstack((0, rec, 1))
    mpre = np.hstack((0, prec, 0))
    for i in reversed(range(len(mpre) - 1)):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0] + 1
    ap = float(np.sum((mrec[idx] - mrec[idx - 1]) * mpre[idx]))
    return ap, rec, prec


def save_pr_curve(rec, prec, ap, out_file, title):
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, linewidth=2)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("{} AP={:.4f}".format(title, ap))
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_file, dpi=160)
    plt.close()


def save_detection_examples(bboxes, confidences, image_ids, tp, fp, gt_ids, gt_bboxes,
                            test_scn_path, out_dir, prefix, max_examples=8):
    ensure_dir(out_dir)
    gt_by_image = {}
    for gt_id, gt_box in zip(gt_ids, gt_bboxes):
        gt_by_image.setdefault(gt_id, []).append(gt_box)

    order = np.argsort(-confidences)
    picked = []
    for idx in order:
        im_id = image_ids[idx]
        if im_id not in picked:
            picked.append(im_id)
        if len(picked) >= max_examples:
            break

    for im_id in picked:
        im = load_image(osp.join(test_scn_path, im_id)).astype(np.uint8)
        idxs = [i for i, x in enumerate(image_ids) if x == im_id]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.imshow(im)
        for gt_box in gt_by_image.get(im_id, []):
            x1, y1, x2, y2 = gt_box
            ax.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color="yellow", linewidth=1.5)
        for det_idx in sorted(idxs, key=lambda j: -confidences[j])[:20]:
            x1, y1, x2, y2 = bboxes[det_idx]
            color = "lime" if tp[det_idx] else "red"
            ax.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color=color, linewidth=1.2)
        ax.axis("off")
        ax.set_title("{} {:.3f}".format(im_id, max(confidences[idxs])))
        plt.tight_layout()
        safe_name = im_id.replace("/", "_").replace("\\", "_")
        plt.savefig(osp.join(out_dir, "{}_{}".format(prefix, safe_name)), dpi=150)
        plt.close(fig)


def run_detector_and_eval(name, svm, feature_params, paths, results_dir):
    t0 = time.time()
    bboxes, confidences, image_ids = sc.run_detector(paths["test"], svm, feature_params)
    runtime = time.time() - t0

    gt_ids, gt_bboxes, gt_isclaimed, tp, fp, duplicate_detections = evaluate_detections(
        bboxes, confidences, image_ids, paths["labels"], draw=False
    )
    ap, rec, prec = average_precision(confidences, tp, fp, paths["labels"])

    np.savez_compressed(
        osp.join(results_dir, "{}_detections.npz".format(name)),
        bboxes=bboxes,
        confidences=confidences,
        image_ids=np.asarray(image_ids),
        tp=tp,
        fp=fp,
        duplicate_detections=duplicate_detections,
        gt_isclaimed=gt_isclaimed,
    )
    save_pr_curve(rec, prec, ap, osp.join(results_dir, "{}_pr_curve.png".format(name)), name)
    save_detection_examples(
        bboxes, confidences, image_ids, tp, fp, gt_ids, gt_bboxes,
        paths["test"], osp.join(results_dir, "detections"), name
    )

    return {
        "ap": ap,
        "runtime_sec": runtime,
        "num_detections": int(len(confidences)),
        "num_true_positive_detections": int(np.sum(tp)),
        "num_false_positive_detections": int(np.sum(fp)),
        "num_duplicate_detections": int(np.sum(duplicate_detections)),
        "max_recall": float(rec[-1]) if len(rec) else 0.0,
    }


def sync_submission(results_dir):
    submission_dir = osp.join(ASN_DIR, "submission")
    sub_code = osp.join(submission_dir, "code")
    sub_results = osp.join(submission_dir, "results")
    ensure_dir(sub_code)
    ensure_dir(sub_results)

    for filename in os.listdir(THIS_DIR):
        src = osp.join(THIS_DIR, filename)
        if osp.isfile(src) and filename.endswith((".py", ".ipynb")):
            shutil.copy2(src, osp.join(sub_code, filename))

    if osp.abspath(results_dir) != osp.abspath(sub_results):
        for filename in os.listdir(results_dir):
            src = osp.join(results_dir, filename)
            dst = osp.join(sub_results, filename)
            if osp.isdir(src):
                if osp.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            elif osp.isfile(src):
                shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-negatives", type=int, default=10000)
    parser.add_argument("--num-hard-negatives", type=int, default=8000)
    parser.add_argument("--c", type=float, default=5e-2)
    parser.add_argument("--cell-size", type=int, default=5)
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--positive-jitter", action="store_true")
    parser.add_argument("--scale-factor", type=float, default=0.85)
    parser.add_argument("--threshold", type=float, default=-0.8)
    parser.add_argument("--topk", type=int, default=1500)
    parser.add_argument("--hard-step", type=int, default=2)
    parser.add_argument("--skip-hard", action="store_true")
    args = parser.parse_args()

    data_dir = osp.join(ASN_DIR, "data")
    paths = {
        "pos": osp.join(data_dir, "caltech_faces", "Caltech_CropFaces"),
        "neg": osp.join(data_dir, "train_non_face_scenes"),
        "test": osp.join(data_dir, "test_scenes", "test_jpg"),
        "labels": osp.join(data_dir, "test_scenes", "ground_truth_bboxes.txt"),
    }
    results_dir = osp.join(ASN_DIR, "submission", "results")
    ensure_dir(results_dir)

    feature_params = {
        "template_size": 36,
        "hog_cell_size": args.cell_size,
        "hog_block_size": args.block_size,
        "augment_positives": True,
        "positive_jitter": args.positive_jitter,
        "negative_scales": [1.0, 0.85, 0.7, 0.55, 0.4],
        "num_hard_negatives": args.num_hard_negatives,
        "hard_negative_threshold": 0.0,
        "hard_negative_step": args.hard_step,
        "hard_negative_scales": [1.0, 0.85, 0.7, 0.55],
        "scale_factor": args.scale_factor,
        "detection_threshold": args.threshold,
        "detector_step": 1,
        "detector_topk": args.topk,
    }

    summary = {
        "feature_params": feature_params,
        "num_negative_examples": args.num_negatives,
        "svm_C": args.c,
        "hog_backend": sc._hog_backend(),
    }

    t0 = time.time()
    features_pos = sc.get_positive_features(paths["pos"], feature_params)
    summary["positive_features"] = list(features_pos.shape)
    summary["positive_feature_time_sec"] = time.time() - t0

    t0 = time.time()
    features_neg = sc.get_random_negative_features(paths["neg"], feature_params, args.num_negatives)
    summary["negative_features"] = list(features_neg.shape)
    summary["negative_feature_time_sec"] = time.time() - t0

    t0 = time.time()
    svm = sc.train_classifier(features_pos, features_neg, args.c)
    summary["initial_train_time_sec"] = time.time() - t0

    visualize_hog(svm, feature_params)
    plt.savefig(osp.join(results_dir, "hog_template_initial.png"), dpi=160)
    plt.close("all")

    summary["initial_detector"] = run_detector_and_eval("initial", svm, feature_params, paths, results_dir)

    if not args.skip_hard:
        t0 = time.time()
        hard_negs = sc.mine_hard_negs(paths["neg"], svm, feature_params)
        summary["hard_negative_features"] = list(hard_negs.shape)
        summary["hard_negative_mining_time_sec"] = time.time() - t0

        features_neg_2 = np.vstack((features_neg, hard_negs))
        t0 = time.time()
        svm_2 = sc.train_classifier(features_pos, features_neg_2, args.c)
        summary["hard_train_time_sec"] = time.time() - t0

        visualize_hog(svm_2, feature_params)
        plt.savefig(osp.join(results_dir, "hog_template_hard_negative.png"), dpi=160)
        plt.close("all")

        summary["hard_negative_detector"] = run_detector_and_eval(
            "hard_negative", svm_2, feature_params, paths, results_dir
        )

    with open(osp.join(results_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    sync_submission(results_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
