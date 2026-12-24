# Slide Draft — Gaussian Grouping Final Presentation

Status: final speaker-note source assembled from tracked results and validated artifacts.

## Slide 1 — Title

Title:
- Object-Level Segmentation and Editing in 3D Gaussian Splatting

Subtitle:
- Reproduction, downstream editing, and a fair cross-view enhancement

Footer:
- *** (***), *** (***), *** (***), *** (***)

## Slide 2 — Task and Motivation

Key message:
- We want to move from “render a scene” to “understand and edit objects inside the scene.”

Talk track:
- 3DGS is fast and visually strong, but object-level interaction is harder.
- Gaussian Grouping is a good course project because it connects segmentation, language,
  and editing in one pipeline.

Suggested asset:
- one Stage 4 before/after grid or a short teaser video if available later

## Slide 3 — Baseline Pipeline

Key message:
- Our baseline stays faithful to Gaussian Grouping.

Talk track:
- pseudo-labels -> grouped Gaussians -> per-view identity render -> prompt-based mask selection
- downstream editing reuses the grouped representation
- important cluster fact: train/render on L40, text-mask render on `gpu022`

Suggested visual:
- redraw of the pipeline using the method section from `submission/report_draft.md`

## Slide 4 — Baseline Reproduction

Key message:
- We reproduced the official benchmark closely enough to support fair follow-on analysis.

Numbers:
- figurines: `0.6880 / 0.6681`
- ramen: `0.7745 / 0.6913`
- teatime: `0.7073 / 0.6690`

Talk track:
- all three scenes are within about one point of the paper references
- this establishes a credible baseline rather than a fragile partial reproduction

Evidence:
- baseline runs `R002`, `R003`, `R004` in `experiment_log.md`

## Slide 5 — What Failed

Key message:
- The biggest failure mode was brittle one-view prompt selection.

Failure subset:
- red apple `0.0000`
- wavy noodles `0.1662`
- cookies on a plate `0.2227`
- spoon handle `0.0526`
- subset mean IoU `0.1104`

Talk track:
- this subset was declared before H3
- it is the honest target for our improvement claim

Evidence:
- failure-prompt values come from the same baseline run set `R002`-`R004`

## Slide 6 — Our Enhancement

Key message:
- We did not retrain the backbone; we only changed cross-view object-ID aggregation.

Policies:
- `union_all_views`
- `vote_ge2`
- `majority`

Talk track:
- same checkpoints
- same evaluator
- only the failure-query PNGs are regenerated and reinserted into copied baseline roots

## Slide 7 — H3 Result

Headline:
- failure-subset mean IoU `0.1104 -> 0.2640` with `union_all_views`

Secondary:
- relative gain `+139.1%`

Talk track:
- the stronger teacher-plan target was `>= 0.1375`
- we clear it honestly
- this is a targeted gain, not a universal full-scene improvement

Evidence:
- tracked H3 evaluation run `R012`

Suggested asset:
- `figures/stage5/h3_multiview/figurines_red_apple_union_all_views_grid.png`

## Slide 8 — Ablation and Honesty

Table:
- `union_all_views`: `0.2640`
- `vote_ge2`: `0.2591`
- `majority`: `0.2591`

Talk track:
- `vote_ge2` and `majority` lose the thin `spoon handle`
- `cookies on a plate` regresses slightly
- this is why we scope the claim to the declared failure subset

Evidence:
- ablation numbers come from the same tracked H3 run `R012`

Suggested asset:
- `figures/stage5/h3_multiview/teatime_cookies_union_all_views_grid.png`
- `figures/stage5/h3_multiview/teatime_spoon_union_all_views_grid.png`

## Slide 9 — Downstream Editing

Key message:
- We also validated the official removal/inpainting path and fixed cluster-specific failures.

Results:
- `bear`: removal + inpaint complete
- `kitchen`: removal complete

Talk track:
- a conservative empty-test fix was required in both removal and inpaint scripts
- this matters because otherwise a pipeline bug would masquerade as a model failure

Evidence:
- downstream runs `R008`, `R009`, `R010`

Suggested assets:
- `figures/stage4/bear/bear_before_after_grid.png`
- `figures/stage4/bear_inpaint/bear_inpaint_before_after_grid.png`
- `figures/stage4/kitchen/kitchen_before_after_grid.png`

## Slide 10 — Custom Scene, Limits, and Next Steps

Custom-scene status:
- capture/COLMAP: `213` sharp frames, `213 / 213` registered, ratio `1.0000`,
  `33,203` points, `0.7127 px` reprojection error
- labels/training: red-can masks on `206 / 213` frames; RTX 5070 Ti, PyTorch
  `2.10.0+cu128`, CUDA `12.8`, `10k` iterations, final train PSNR `28.05 dB`
- outputs: 10k render/segmentation video and red-can 3D removal video
- evidence: `R006`, `R007`, `R013`

Limits:
- custom 3D removal works, but leaves local blur/hole artifacts near the can footprint
- high-quality edits remain `bear` and `kitchen`; H3 is targeted, not universal

Closing line:
- reproduction + edits + H3 gain + real custom 3DGS validation
