Supplementary package
=====================

This folder contains the supplementary media for CS308 Topic 5, Group 12.
The report is self-contained; these files provide playback evidence and backup visuals
for presentation / grading review.

1. Project
   - Group ID: 12
   - Topic: CS308 Topic 5 - Segmentation in 3D Gaussian Splatting
   - Commit used for code package: filesystem-snapshot
   - Code package provenance: filesystem snapshot of `Project/12_code`

2. File list
   - `presentation_deck_15min.pdf`
     Purpose: the 15-minute final presentation deck (LaTeX/Beamer, 16 slides, 16:9),
     rendered from `12_code/submission/slides_beamer.tex`
     Source scene / run ID: presentation deck (covers R002-R013)
   - `custom_scene_10k_3d_render_segmentation.mp4`
     Purpose: self-captured custom scene 10k Gaussian Grouping render / pseudo-mask /
     predicted-mask playback
     Source scene / run ID: custom_scene / R013
   - `custom_scene_10k_3d_removal.mp4`
     Purpose: self-captured custom scene red-can 3D object-removal playback from the 10k
     grouped-Gaussian checkpoint
     Source scene / run ID: custom_scene / R013
   - `custom_scene_red_can_segmentation.mp4`
     Purpose: backup self-captured custom scene red-can pseudo-label playback
     Source scene / run ID: custom_scene / R007
   - `custom_scene_red_can_removal_2d_inpaint.mp4`
     Purpose: backup self-captured custom scene red-can 2D removal sanity check
     Source scene / run ID: custom_scene / R013
   - `custom_scene_status_workflow.mp4`
     Purpose: lightweight backup clip for the Stage 6 workflow and runbook
     Source scene / run ID: custom-scene workflow checkpoint
   - `removal_before_after_bear.mp4`
     Purpose: lightweight Stage 4 bear removal playback backup
     Source scene / run ID: bear / R008
   - `bear_removal_real_result.mp4`
     Purpose: real Stage 4 bear object-removal concat video exported by the server edit script
     Source scene / run ID: bear / R008
   - `inpaint_before_after_bear.mp4`
     Purpose: lightweight Stage 4 bear inpaint playback backup
     Source scene / run ID: bear / R010
   - `bear_inpaint_real_result.mp4`
     Purpose: real Stage 4 bear object-inpaint concat video exported by the server edit script
     Source scene / run ID: bear / R010
   - `removal_before_after_kitchen.mp4`
     Purpose: lightweight Stage 4 kitchen removal playback backup
     Source scene / run ID: mipnerf360/kitchen / R009
   - `kitchen_removal_real_result.mp4`
     Purpose: real Stage 4 kitchen object-removal concat video exported by the server edit script
     Source scene / run ID: mipnerf360/kitchen / R009
   - `segmentation_stage5_red_apple.mp4`
     Purpose: lightweight Stage 5 red-apple recovery playback backup
     Source scene / run ID: figurines / R012
   - `segmentation_stage5_cookies.mp4`
     Purpose: lightweight Stage 5 cookies tradeoff playback backup
     Source scene / run ID: teatime / R012
   - `segmentation_stage5_spoon.mp4`
     Purpose: lightweight Stage 5 spoon tradeoff playback backup
     Source scene / run ID: teatime / R012
   - `bear_removal_grid.png`
     Purpose: Stage 4 downstream object-removal qualitative grid
     Source scene / run ID: bear / R008
   - `bear_inpaint_grid.png`
     Purpose: Stage 4 downstream inpaint qualitative grid
     Source scene / run ID: bear / R010
   - `kitchen_removal_grid.png`
     Purpose: Stage 4 downstream object-removal qualitative grid
     Source scene / run ID: mipnerf360/kitchen / R009
   - `h3_red_apple_grid.png`
     Purpose: Stage 5 H3 recovery example
     Source scene / run ID: figurines / R012
   - `h3_cookies_grid.png`
     Purpose: Stage 5 H3 tradeoff example
     Source scene / run ID: teatime / R012
   - `h3_spoon_grid.png`
     Purpose: Stage 5 H3 thin-structure tradeoff example
     Source scene / run ID: teatime / R012

3. Playback notes
   - The lightweight mp4 files are short compressed clips for quick playback.
   - The `*_real_result.mp4` files are real server edit-script concat videos from the
     successful public-scene downstream edit runs and are the preferred evidence for full
     3D editing review.
   - The custom-scene videos come from the self-captured tabletop sequence. The preferred
     custom evidence is now the 10k 3D render/segmentation video and the 10k 3D red-can
     removal video. The older 2D pseudo-label/removal clips are retained as lightweight
     sanity-check backups.

4. Known limits
   - The self-captured custom scene completed local 10k Gaussian Grouping training and
     red-can 3D removal on an RTX 5070 Ti. The custom removal is artifact-prone around the
     can footprint, so the high-quality inpaint/removal examples remain the validated
     public-scene `bear` and `kitchen` outputs listed above.
