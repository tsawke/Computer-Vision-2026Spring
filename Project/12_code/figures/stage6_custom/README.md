# Stage 6 Custom-Scene Outputs

This directory contains the self-captured custom-scene evidence used in the final report.

Generated assets:

- `custom_capture_contact_sheet.png`: filtered frame contact sheet from the three phone
  videos.
- `custom_colmap_reconstruction_status.png`: sparse reconstruction visualization and
  registration metrics.
- `custom_3d_training_segmentation_grid.png`: 10k Gaussian Grouping render / pseudo-mask /
  predicted-mask grid from the self-captured scene.
- `custom_3d_removal_before_after_grid.png`: red-can 3D removal before/after grid from
  the 10k custom checkpoint.
- `custom_segmentation_grid.png`: red-can pseudo-label examples.
- `custom_removal_before_after_grid.png`: backup 2D red-can removal sanity check.

The corresponding supplementary videos are:

- `../../12_sup/custom_scene_10k_3d_render_segmentation.mp4`
- `../../12_sup/custom_scene_10k_3d_removal.mp4`
- `../../12_sup/custom_scene_red_can_segmentation.mp4`
- `../../12_sup/custom_scene_red_can_removal_2d_inpaint.mp4`

Audit the current custom-scene package with:

```powershell
python scripts\audit_custom_scene_completion.py --project-root .. --json
```

Current scope: the self-captured scene clears capture, sharp-frame, COLMAP, pseudo-label,
local 10k Gaussian Grouping training, render, and 3D removal gates. The custom red-can
removal is artifact-prone around the can footprint, so the report treats those artifacts
as a limitation rather than hiding them.
