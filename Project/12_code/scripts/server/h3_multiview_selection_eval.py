import json
import os
import shutil
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from arguments import ModelParams, PipelineParams
from ext.grounded_sam import grouned_sam_output, load_model_hf, select_obj_ioa
from gaussian_renderer import GaussianModel, render
from scene import Scene
from segment_anything import SamPredictor, sam_model_registry


SCENE_PROMPTS = {
    "figurines": ["red apple"],
    "ramen": ["wavy noodles in bowl"],
    "teatime": ["cookies on a plate", "spoon handle"],
}


def mask_to_boundary(mask, dilation_ratio=0.02):
    import cv2

    h, w = mask.shape
    img_diag = np.sqrt(h**2 + w**2)
    dilation = int(round(dilation_ratio * img_diag))
    dilation = max(dilation, 1)
    new_mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    new_mask_erode = cv2.erode(new_mask, kernel, iterations=dilation)
    mask_erode = new_mask_erode[1 : h + 1, 1 : w + 1]
    return mask - mask_erode


def boundary_iou(gt, dt, dilation_ratio=0.02):
    dt = (dt > 128).astype("uint8")
    gt = (gt > 128).astype("uint8")
    gt_boundary = mask_to_boundary(gt, dilation_ratio)
    dt_boundary = mask_to_boundary(dt, dilation_ratio)
    intersection = ((gt_boundary * dt_boundary) > 0).sum()
    union = ((gt_boundary + dt_boundary) > 0).sum()
    return float(intersection / union) if union else 1.0


def load_mask(mask_path):
    if os.path.exists(mask_path):
        return np.array(Image.open(mask_path).convert("L"))
    return None


def resize_mask(mask, target_shape):
    return np.array(
        Image.fromarray(mask).resize(
            (target_shape[1], target_shape[0]), resample=Image.NEAREST
        )
    )


def calculate_iou(mask1, mask2):
    mask1_bool = mask1 > 128
    mask2_bool = mask2 > 128
    intersection = np.logical_and(mask1_bool, mask2_bool)
    union = np.logical_or(mask1_bool, mask2_bool)
    union_sum = np.sum(union)
    return float(np.sum(intersection) / union_sum) if union_sum else 1.0


def evaluate_scene(gt_root, pred_root):
    iou_scores = {}
    biou_scores = {}
    view_scores = {}

    for image_name in sorted(os.listdir(gt_root)):
        gt_image_path = os.path.join(gt_root, image_name)
        pred_image_path = os.path.join(pred_root, image_name)
        if not os.path.isdir(gt_image_path):
            continue

        for cat_file in sorted(os.listdir(gt_image_path)):
            cat_id = cat_file.split(".")[0]
            gt_mask_path = os.path.join(gt_image_path, cat_file)
            pred_mask_path = os.path.join(pred_image_path, cat_file)
            gt_mask = load_mask(gt_mask_path)
            pred_mask = load_mask(pred_mask_path)
            if gt_mask is None or pred_mask is None:
                continue
            if pred_mask.shape != gt_mask.shape:
                pred_mask = resize_mask(pred_mask, gt_mask.shape)

            iou = calculate_iou(gt_mask, pred_mask)
            biou = boundary_iou(gt_mask, pred_mask)
            iou_scores.setdefault(cat_id, []).append(iou)
            biou_scores.setdefault(cat_id, []).append(biou)
            view_scores.setdefault(cat_id, []).append(
                {
                    "view_idx": int(image_name),
                    "iou": round(float(iou), 6),
                    "biou": round(float(biou), 6),
                }
            )

    mean_iou_per_class = {
        cat_id: round(float(np.mean(values)), 6) for cat_id, values in iou_scores.items()
    }
    mean_biou_per_class = {
        cat_id: round(float(np.mean(values)), 6) for cat_id, values in biou_scores.items()
    }
    overall_mean_iou = round(float(np.mean(list(mean_iou_per_class.values()))), 6)
    overall_mean_biou = round(float(np.mean(list(mean_biou_per_class.values()))), 6)

    return {
        "mean_iou_per_class": mean_iou_per_class,
        "mean_biou_per_class": mean_biou_per_class,
        "overall_mean_iou": overall_mean_iou,
        "overall_mean_biou": overall_mean_biou,
        "per_class_view_scores": view_scores,
    }


def build_models():
    groundingdino_model = load_model_hf(
        "ShilongLiu/GroundingDINO",
        "groundingdino_swinb_cogcoor.pth",
        "GroundingDINO_SwinB.cfg.py",
    )
    sam = sam_model_registry["vit_h"](
        checkpoint="Tracking-Anything-with-DEVA/saves/sam_vit_h_4b8939.pth"
    )
    sam.to(device="cpu")
    return groundingdino_model, SamPredictor(sam)


def load_scene_args(model_path, cli_args):
    cfg_path = os.path.join(model_path, "cfg_args")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_args = eval(f.read())
    merged = vars(cfg_args).copy()
    for key, value in vars(cli_args).items():
        if value is not None:
            merged[key] = value
    merged["model_path"] = model_path
    return Namespace(**merged)


def policy_ids_from_votes(per_view_ids, min_votes):
    counts = {}
    for _, ids in per_view_ids:
        for obj_id in ids:
            counts[obj_id] = counts.get(obj_id, 0) + 1
    return sorted(obj_id for obj_id, votes in counts.items() if votes >= min_votes)


def prompt_failure_metrics(scene_eval, prompts):
    rows = {}
    values = []
    bvalues = []
    for prompt in prompts:
        iou = scene_eval["mean_iou_per_class"][prompt]
        biou = scene_eval["mean_biou_per_class"][prompt]
        rows[prompt] = {"iou": iou, "biou": biou}
        values.append(iou)
        bvalues.append(biou)
    return {
        "per_prompt": rows,
        "failure_subset_mean_iou": round(float(np.mean(values)), 6),
        "failure_subset_mean_biou": round(float(np.mean(bvalues)), 6),
    }


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_mask(mask, path):
    ensure_dir(os.path.dirname(path))
    Image.fromarray(mask).save(path)


def analyze_scene(
    scene_name,
    prompt_list,
    model,
    pipeline_group,
    cli_args,
    groundingdino_model,
    sam_predictor,
    output_root,
    threshold,
):
    model_path = f"output/lerf_mask/{scene_name}"
    scene_args = load_scene_args(model_path, cli_args)
    dataset = model.extract(scene_args)
    pipeline_params = pipeline_group.extract(scene_args)
    dataset.eval = True
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=scene_args.iteration, shuffle=False)

    classifier = torch.nn.Conv2d(gaussians.num_objects, dataset.num_classes, kernel_size=1)
    classifier.cuda()
    classifier.load_state_dict(
        torch.load(
            os.path.join(
                dataset.model_path,
                "point_cloud",
                f"iteration_{scene.loaded_iter}",
                "classifier.pth",
            )
        )
    )

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    views = scene.getTestCameras()

    gt_root = os.path.join("data", "lerf_mask", scene_name, "test_mask")
    baseline_pred_root = os.path.join("result", "lerf_mask", scene_name)
    baseline_eval = evaluate_scene(gt_root, baseline_pred_root)

    cached_views = []
    with torch.no_grad():
        for view_idx, view in enumerate(views):
            results = render(view, gaussians, pipeline_params, background)
            rendering = results["render"]
            rendering_obj = results["render_object"]
            logits = classifier(rendering_obj)
            probs = torch.softmax(logits, dim=0).detach()
            pred_obj = torch.argmax(logits, dim=0).detach()
            image = (
                (rendering.detach().permute(1, 2, 0) * 255)
                .cpu()
                .numpy()
                .astype("uint8")
            )
            cached_views.append(
                {
                    "view_idx": view_idx,
                    "probs": probs,
                    "pred_obj": pred_obj,
                    "image": image,
                }
            )
            del results, rendering, rendering_obj, logits
            torch.cuda.empty_cache()

    prompt_debug = {}
    policy_generated_files = {policy: [] for policy in ["union_all_views", "vote_ge2", "majority"]}
    policy_output_roots = {}

    for prompt in prompt_list:
        per_view_ids = []
        for cached in cached_views:
            text_mask, _ = grouned_sam_output(
                groundingdino_model,
                sam_predictor,
                prompt,
                cached["image"],
                device="cpu",
            )
            ids = select_obj_ioa(cached["pred_obj"], text_mask.to(cached["pred_obj"].device))
            ids_list = [int(x) for x in ids.detach().cpu().tolist()]
            per_view_ids.append((cached["view_idx"], ids_list))

        majority_threshold = max(2, (len(cached_views) + 1) // 2)
        policies = {
            "union_all_views": policy_ids_from_votes(per_view_ids, 1),
            "vote_ge2": policy_ids_from_votes(per_view_ids, 2),
            "majority": policy_ids_from_votes(per_view_ids, majority_threshold),
        }
        prompt_debug[prompt] = {
            "per_view_ids": [{"view_idx": idx, "ids": ids} for idx, ids in per_view_ids],
            "policy_selected_ids": policies,
        }

        for policy_name, selected_ids in policies.items():
            generated_root = os.path.join(output_root, "generated", policy_name, scene_name)
            for cached in cached_views:
                gt = load_mask(os.path.join(gt_root, str(cached["view_idx"]), f"{prompt}.png"))
                if gt is None:
                    continue
                if selected_ids:
                    pred = cached["probs"][selected_ids, :, :] > threshold
                    pred = pred.any(dim=0)
                    pred_mask = pred.detach().cpu().numpy().astype(np.uint8) * 255
                else:
                    pred_mask = np.zeros_like(gt, dtype=np.uint8)
                if pred_mask.shape != gt.shape:
                    pred_mask = resize_mask(pred_mask, gt.shape)
                out_path = os.path.join(
                    generated_root, str(cached["view_idx"]), f"{prompt}.png"
                )
                save_mask(pred_mask, out_path)
                policy_generated_files[policy_name].append(out_path)

    scene_results = {
        "baseline": {
            "full_scene": {
                "overall_mean_iou": baseline_eval["overall_mean_iou"],
                "overall_mean_biou": baseline_eval["overall_mean_biou"],
            },
            **prompt_failure_metrics(baseline_eval, prompt_list),
        },
        "prompt_debug": prompt_debug,
        "policies": {},
    }

    for policy_name in ["union_all_views", "vote_ge2", "majority"]:
        assembled_root = os.path.join(output_root, "assembled", policy_name, scene_name)
        if os.path.exists(assembled_root):
            shutil.rmtree(assembled_root)
        shutil.copytree(baseline_pred_root, assembled_root)
        for generated_path in policy_generated_files[policy_name]:
            view_dir = os.path.basename(os.path.dirname(generated_path))
            prompt_file = os.path.basename(generated_path)
            dst_path = os.path.join(assembled_root, view_dir, prompt_file)
            ensure_dir(os.path.dirname(dst_path))
            shutil.copy2(generated_path, dst_path)
        policy_output_roots[policy_name] = assembled_root

        scene_eval = evaluate_scene(gt_root, assembled_root)
        scene_results["policies"][policy_name] = {
            "full_scene": {
                "overall_mean_iou": scene_eval["overall_mean_iou"],
                "overall_mean_biou": scene_eval["overall_mean_biou"],
            },
            **prompt_failure_metrics(scene_eval, prompt_list),
        }

    return scene_results, policy_output_roots


def main():
    parser = ArgumentParser(
        description="Evaluate multi-view object-ID aggregation on the declared failure subset"
    )
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument(
        "--output-root",
        default="output/h3_multiview_selection_eval",
        type=str,
    )
    parser.add_argument(
        "--output-json",
        default="output/h3_multiview_selection_eval/summary.json",
        type=str,
    )
    parser.add_argument("--threshold", default=0.2, type=float)
    args = parser.parse_args()

    ensure_dir(args.output_root)
    ensure_dir(os.path.dirname(args.output_json))

    groundingdino_model, sam_predictor = build_models()

    scene_payload = {}
    policy_scene_roots = {}
    for scene_name, prompts in SCENE_PROMPTS.items():
        scene_result, scene_roots = analyze_scene(
            scene_name,
            prompts,
            model,
            pipeline,
            args,
            groundingdino_model,
            sam_predictor,
            args.output_root,
            args.threshold,
        )
        scene_payload[scene_name] = scene_result
        for policy_name, root in scene_roots.items():
            policy_scene_roots.setdefault(policy_name, {})[scene_name] = root

    aggregate = {
        "baseline": {"prompt_ious": [], "prompt_bious": []},
        "union_all_views": {"prompt_ious": [], "prompt_bious": []},
        "vote_ge2": {"prompt_ious": [], "prompt_bious": []},
        "majority": {"prompt_ious": [], "prompt_bious": []},
    }
    for scene_name, scene_result in scene_payload.items():
        for prompt_metrics in scene_result["baseline"]["per_prompt"].values():
            aggregate["baseline"]["prompt_ious"].append(prompt_metrics["iou"])
            aggregate["baseline"]["prompt_bious"].append(prompt_metrics["biou"])
        for policy_name, policy_result in scene_result["policies"].items():
            for prompt_metrics in policy_result["per_prompt"].values():
                aggregate[policy_name]["prompt_ious"].append(prompt_metrics["iou"])
                aggregate[policy_name]["prompt_bious"].append(prompt_metrics["biou"])

    aggregate_summary = {}
    baseline_iou = round(float(np.mean(aggregate["baseline"]["prompt_ious"])), 6)
    for policy_name, values in aggregate.items():
        mean_iou = round(float(np.mean(values["prompt_ious"])), 6)
        mean_biou = round(float(np.mean(values["prompt_bious"])), 6)
        rel_gain = (
            round((mean_iou - baseline_iou) / baseline_iou, 6) if baseline_iou else None
        )
        aggregate_summary[policy_name] = {
            "failure_subset_mean_iou": mean_iou,
            "failure_subset_mean_biou": mean_biou,
            "failure_subset_prompt_count": len(values["prompt_ious"]),
            "relative_gain_vs_baseline_iou": rel_gain,
        }

    payload = {
        "scene_prompts": SCENE_PROMPTS,
        "output_root": args.output_root,
        "policy_scene_roots": policy_scene_roots,
        "aggregate_summary": aggregate_summary,
        "scenes": scene_payload,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
