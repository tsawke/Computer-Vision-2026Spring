# Report Outline (mapped 1:1 to the official template; English; PDF; one per group)

Grading map: Intro 10 · Related work 5 · Approach 10 · Experimental results 20 ·
Conclusion 5 · References 5 · Clarity 5 · Contributions add/deduct.

**Title**: e.g. "Object-Level Segmentation and Editing in 3D Gaussian Splatting:
Reproduction, Mask Refinement, and Real-World Validation"
+ all member names and SIDs.

## 1. Introduction (10 pts)
- Problem: open-vocabulary object-level segmentation of 3DGS scenes and its downstream
  editing uses (scene editing, understanding, embodied AI).
- Challenges: no 3D labels → must lift noisy 2D masks; cross-view ID consistency;
  Gaussians are unordered/overlapping; editing leaves artifacts.
- Our work (bullet list, honest): (1) reproduce Gaussian Grouping on 3 LERF-Mask scenes
  + 1 Mip-NeRF360 scene; (2) two downstream apps (removal + inpainting); (3) custom
  real-world scene end-to-end; (4) cross-view object-ID aggregation enhancement with ablation.

## 2. Related works (5 pts)
- 3DGS (Kerbl et al. 2023); object/semantic segmentation in radiance fields & 3DGS
  (Gaussian Grouping, SAGA, Feature-3DGS, LERF, FlashSplat); 2D foundations
  (SAM, GroundingDINO, DEVA); 3D editing (removal/inpainting, LaMa).
- 1–2 sentences each, our own words, cite everything.

## 3. Method (10 pts)
- 3.1 Baseline in our own words: SAM+DEVA pseudo-labels with cross-view ID association →
  per-Gaussian Identity Encoding (16-d) rendered like color → 2D identity classification
  loss + 3D KNN regularization → grouped Gaussians enable removal/inpainting/editing.
  One pipeline figure (ours, redrawn — not copied).
- 3.2 Our enhancement: cross-view object-ID aggregation on the declared failure prompts
  (best arm: `union_all_views`), plus the ablation against `vote_ge2` / `majority`.
  Motivation: one-view Grounded-SAM selection is brittle (`figurines/red apple` 0.000).
- 3.3 Assumptions/simplifications (e.g., fixed num_classes, single GPU, reduced iters where stated).

## 4. Experiments (20 pts)
- 4.1 Datasets: LERF-Mask ×3 + Mip-NeRF360 ×1 + custom scene (capture protocol,
  COLMAP stats, sample images).
- 4.2 Implementation details: cluster GPU, torch/CUDA, commit hash, iters, hyperparams,
  per-scene runtime, disk usage.
- 4.3 Metrics: mIoU, mBIoU, per-object IoU; downstream qualitative criteria (multi-view
  consistency, artifact A/B protocol); custom-data evaluation protocol.
- 4.4 Design & results:
  * T1 baseline reproduction vs paper numbers (honest deltas + discussion);
  * T2 baseline vs improved (`union_all_views`, same checkpoints, same eval logic);
  * T3 ablation (`union_all_views` vs `vote_ge2` vs `majority`);
  * F1 qualitative segmentation grid; F2 downstream before/after; F3 custom-scene
    pipeline figure; F4 failure cases (≥3, with causes);
  * analysis paragraphs after every table/figure.

## 5. Conclusion (5 pts)
What we achieved / what worked / what failed / limitations (mask quality ceiling,
ID granularity, reflective objects, compute) / future work.

## References (5 pts)
All papers + repos + datasets, consistent format. (3DGS, Gaussian Grouping, SAM, DEVA,
GroundingDINO, LERF, Mip-NeRF360, COLMAP, LaMa, + fallbacks if used.)

## Contributions (add/deduct!)
Task-level list per member + explicit percentages summing to 100%.
