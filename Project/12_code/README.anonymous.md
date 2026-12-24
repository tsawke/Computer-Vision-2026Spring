# CS308 Computer Vision Final Project 2026

Topic 5: Segmentation in 3D Gaussian Splatting

Team: *** (***), *** (***), *** (***), *** (***)

## Project Summary

This package contains the code, configuration, logs, patches, and selected figures for our final project:
Object-Level Segmentation and Editing in 3D Gaussian Splatting.

The project has four main parts:

1. Reproduce Gaussian Grouping on the three official LERF-Mask scenes: `figurines`, `ramen`, and `teatime`.
2. Validate downstream 3D editing with object removal and inpainting on public scenes.
3. Add a checkpoint-reusing enhancement: cross-view object-ID aggregation for brittle prompt-selection cases.
4. Run an end-to-end self-captured tabletop scene through frame filtering, COLMAP, pseudo-label generation, local 10k Gaussian Grouping training, rendering, and red-can 3D object removal.

## Package Layout

```text
12_code/
  README.md
  setup.md
  run_baseline.md
  run_improved.md
  dataset_plan.md
  experiment_log.md
  server_commands.md
  configs/
  custom_capture/
  figures/
  patches/
  scripts/
```

Large datasets, raw videos, checkpoints, and full render folders are intentionally not included in the code archive. The self-captured raw videos remain in the workspace under `Project/custom_capture/raw/`; lightweight reproducibility evidence is mirrored into `12_code/custom_capture/`.

## Reproduction Guide

1. Follow `setup.md` to prepare the Gaussian Grouping environment.
2. Use `run_baseline.md` for the public LERF-Mask reproduction commands.
3. Use `run_improved.md` for the cross-view aggregation enhancement and ablation.
4. Use `scripts/run_custom_scene_local.ps1` plus the helpers in `scripts/` to reproduce the custom scene route.

## Custom Scene Evidence

The packaged custom-scene evidence includes:

- `custom_capture/reports/custom_capture_report.json`
- `custom_capture/reports/custom_colmap_registration_after_undistort.json`
- `custom_capture/reports/custom_pseudo_mask_report.json`
- `custom_capture/logs/local_train_custom_10k_r8.log`
- `custom_capture/logs/local_removal_custom_10k_r8.log`
- selected custom figures under `figures/stage6_custom/`

Key custom-scene results:

- 217 candidate frames extracted from three phone videos.
- 213 sharp frames kept after blur filtering.
- COLMAP registered 213 / 213 images.
- Red-can pseudo labels were present on 206 / 213 frames.
- Local 10k Gaussian Grouping training reached train PSNR 28.05 dB.
- Red-can 3D object removal completed, with visible artifacts documented as a limitation.

## Final Deliverables

The official Blackboard deliverables are:

- `12_final.pdf`
- `12_sup.zip`
- `12_code.zip`

`12_submission.zip` is only a convenience wrapper that places these official deliverables at zip root and also includes the final presentation deck.
