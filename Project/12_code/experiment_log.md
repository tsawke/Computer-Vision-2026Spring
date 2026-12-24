# Experiment Log

This file records only the final reportable runs. Every metric in the report is tied to
one of the run IDs below. Full datasets, checkpoints, and raw videos are kept outside the
code archive; lightweight reports, logs, patches, and selected figures are packaged here.

## Environment

| Item | Value |
|---|---|
| Upstream method | Gaussian Grouping |
| Upstream commit | `0ab60afed3385b717c985af1d30a20f7b0884c89` |
| Public-scene server env | Python 3.8, PyTorch 1.12.1+cu113, CUDA runtime 11.3 |
| Public-scene GPUs | L40 for train/render; RTX 2080 Ti for LERF-Mask identity rendering/evaluation |
| Local custom env | Windows `cv` conda env, Python 3.11, PyTorch 2.10.0+cu128, CUDA 12.8 nvcc |
| Local custom GPU | NVIDIA RTX 5070 Ti Laptop GPU, compute capability 12.0 |
| Key local patches | `patches/gaussian-grouping/windows_torch210_cuda128_extension_compat.patch` and `camera_utils_resize_object_masks.patch` |

## Run Table

| ID | Date | Scene | Stage | Config | Iters | Hardware | Main Result | Evidence |
|---|---|---|---|---|---:|---|---|---|
| R001 | 06-11/12 | figurines | pipeline smoke | 1k public-scene run | 1000 | RTX 2080 Ti | End-to-end training/render/eval path verified; not used as a paper comparison. | server logs `0611_R001_*`, `0612_R001_*` |
| R002 | 06-12 | figurines | baseline reproduction | official LERF-Mask 30k | 30000 | L40 + RTX 2080 Ti | mIoU 0.6880, mBIoU 0.6681. Paper reference is about 0.697 / 0.679. | `output/lerf_mask/figurines`, `figures/stage5/h3_multiview/` |
| R003 | 06-12 | ramen | baseline reproduction | official LERF-Mask 30k | 30000 | L40 + RTX 2080 Ti | mIoU 0.7745, mBIoU 0.6913. Paper reference is about 0.770 / 0.687. | `output/lerf_mask/ramen` |
| R004 | 06-12 | teatime | baseline reproduction | official LERF-Mask 30k | 30000 | L40 + RTX 2080 Ti | mIoU 0.7073, mBIoU 0.6690. Paper reference is about 0.717 / 0.661. | `output/lerf_mask/teatime` |
| R006 | 06-21 | custom_scene | capture + COLMAP | self-captured tabletop videos, 3 fps extraction | n/a | local CPU | 217 candidate frames, 213 sharp frames, COLMAP registered 213 / 213 images. | `custom_capture/reports/custom_capture_report.json`, `custom_colmap_registration_after_undistort.json` |
| R007 | 06-21 | custom_scene | pseudo-label + local build | deterministic red-can pseudo masks | n/a | RTX 5070 Ti | Red-can labels present on 206 / 213 frames; local CUDA extensions compiled and smoke-tested. | `custom_capture/reports/custom_pseudo_mask_report.json`, local toolchain report |
| R008 | 06-13 | bear | 3D object removal | official bear object-removal config | 30000 | L40 | Removal completed after empty-view-safe output handling. | `figures/stage4/bear/`, `bear_removal_real_result.mp4` |
| R009 | 06-13 | mipnerf360/kitchen | 3D object removal | official kitchen removal config | 30000 | L40 | Removal completed on the higher-memory GPU; visible artifacts retained for analysis. | `figures/stage4/kitchen/`, `kitchen_removal_real_result.mp4` |
| R010 | 06-13 | bear | 3D object inpainting | official bear inpaint config | 10000 finetune | L40 | Inpainting completed and produced the strongest qualitative editing example. | `figures/stage4/bear_inpaint/`, `bear_inpaint_real_result.mp4` |
| R011 | 06-13 | mipnerf360/kitchen | optional inpainting follow-up | official kitchen inpaint config | n/a | n/a | Not required for the final gate; kitchen removal and bear inpainting already cover downstream applications. | documented as a limitation/follow-up |
| R012 | 06-13 | failure subset | enhancement + ablation | cross-view object-ID aggregation | reused 30k checkpoints | RTX 2080 Ti | Failure-subset mean IoU improved from 0.1104 to 0.2640; mBIoU from 0.0730 to 0.2022. | `scripts/server/h3_multiview_selection_eval.py`, `figures/stage5/h3_multiview/` |
| R013 | 06-21 | custom_scene | local 10k training + 3D removal | `-r 8`, red-can id 1, threshold 0.3 | 10000 | RTX 5070 Ti | Train L1 0.0269, train PSNR 28.05 dB, 365,305 Gaussians, red-can 3D removal completed with visible artifacts. | `custom_capture/logs/local_train_custom_10k_r8.log`, `custom_scene_10k_3d_removal.mp4` |

## Baseline Per-Scene Metrics

| Scene | Ours mIoU | Ours mBIoU | Paper mIoU | Paper mBIoU | Difference |
|---|---:|---:|---:|---:|---|
| figurines | 0.6880 | 0.6681 | 0.697 | 0.679 | within about 1 point |
| ramen | 0.7745 | 0.6913 | 0.770 | 0.687 | slightly above paper reference |
| teatime | 0.7073 | 0.6690 | 0.717 | 0.661 | mIoU about 1 point lower, boundary IoU slightly higher |

## Enhancement Ablation

The enhancement reuses the trained checkpoints and changes only the object-ID selection
step for four predeclared failure prompts.

| Policy | red apple | wavy noodles | cookies on plate | spoon handle | Mean IoU | Mean BIoU |
|---|---:|---:|---:|---:|---:|---:|
| official single-view selection | 0.0000 | 0.1662 | 0.2227 | 0.0526 | 0.1104 | 0.0730 |
| `union_all_views` | 0.6473 | 0.1662 | 0.1898 | 0.0526 | 0.2640 | 0.2022 |
| `vote_ge2` | 0.6473 | 0.1662 | 0.2227 | 0.0000 | 0.2591 | 0.1969 |
| `majority` | 0.6473 | 0.1662 | 0.2227 | 0.0000 | 0.2591 | 0.1969 |

The report claim is intentionally narrow: the best policy repairs a brittle failure subset
without retraining, but it is not presented as a universal segmentation improvement.

## Custom Scene Gates

| Gate | Requirement | Result | Status |
|---|---|---:|---|
| captured videos | real self-captured scene | 3 videos | pass |
| sharp frames | at least 150 | 213 | pass |
| COLMAP registration | at least 95% | 213 / 213 = 100% | pass |
| sparse reconstruction | stable point cloud | 33,203 points, reprojection error 0.7127 px | pass |
| pseudo masks | target present in many views | 206 / 213 frames | pass |
| local training | grouped-Gaussian checkpoint | 10,000 iterations | pass |
| custom editing | at least one object edit | red-can 3D removal | pass with artifacts |

## Supplementary Evidence

The most relevant supplementary files are:

- `custom_scene_10k_3d_render_segmentation.mp4`
- `custom_scene_10k_3d_removal.mp4`
- `bear_removal_real_result.mp4`
- `bear_inpaint_real_result.mp4`
- `kitchen_removal_real_result.mp4`
- `segmentation_stage5_red_apple.mp4`
- `segmentation_stage5_cookies.mp4`
- `segmentation_stage5_spoon.mp4`

## Limitations Logged for the Report

- The cross-view aggregation improvement is strongest on the predeclared failure subset and
  can slightly hurt some full-scene averages.
- Kitchen inpainting remains an optional follow-up because bear inpainting and kitchen
  removal already satisfy the downstream-application requirement.
- The self-captured 10k custom removal works in 3D, but local blur, holes, and
  floating-opacity artifacts remain near the red-can footprint.
