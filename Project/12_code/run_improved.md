# Enhancement Runbook (Baseline vs Improved)

## Implemented H3 checkpoint (2026-06-13)

The final tracked Stage-5 arm is **query/object-ID selection robustness**, not retraining.

- **Baseline**: the archived official Stage 3 prediction roots under `result/lerf_mask/<scene>`.
- **Improved**: regenerate only the four predeclared failure-query PNGs with cross-view
  Grounded-SAM object-ID aggregation, overwrite those files inside copied baseline roots,
  and recompute IoU / BIoU with the same evaluator logic.
- **Best policy**: `union_all_views`
- **Headline result**: failure-subset mean IoU `0.1104 -> 0.2640` (`+139.1%` relative),
  mBIoU `0.0730 -> 0.2022`

Tracked server entry points:

```bash
# copy/mirror from Project/scripts/server/ to ~/cs308/code/ first, then:
bash ~/cs308/code/run_h3_multiview_eval.sh
```

Tracked outputs:
- server log: `~/cs308/logs/0613_h3_multiview_eval.log`
- server JSON: `~/cs308/tmp/h3_multiview_selection_eval.json`
- local qualitative figures: `figures/stage5/h3_multiview/*`

The sections below are **archived alternative ideas from before H3 was locked in**.
They remain useful for future follow-ons, but the only executed and reportable Stage-5 arm
for this repo is the tracked cross-view selection checkpoint above.

## Design principle

Low-risk, measurable, explainable. We do NOT change the core 3DGS training; we improve the
**inputs** (pseudo-label quality) and **outputs** (rendered mask / selected Gaussians) of
the segmentation pipeline, so baseline-vs-improved is a fair, same-backbone comparison.

## E1 (primary): pseudo-label cleaning + rendered-mask post-processing → mIoU / mBIoU

**Baseline**: official Gaussian Grouping — DEVA/SAM pseudo-masks as-is; rendered identity
map evaluated directly.

**Improved** (each component is one ablation switch):
- **P1 pseudo-label filtering**: drop/repair low-quality DEVA masks before training —
  tiny fragments (< area threshold), masks whose ID flickers across adjacent views
  (temporal consistency vote), and frames where SAM confidence is low.
- **P2 rendered-mask cleaning**: on the rendered ID map — connected-component analysis
  keeping dominant components, hole filling, morphological open/close.
- **P3 boundary refinement**: refine mask boundaries against the RGB render
  (guided filter / joint bilateral; optional SAM re-prompt with mask prior).

**Metrics**: mIoU and mBIoU on LERF-Mask (figurines/ramen/teatime), plus **per-object IoU**
breakdown. Target: ≥20% relative improvement on an honestly-defined subset — most likely
the *failure queries* (objects with baseline IoU < 50) or mBIoU on thin-structure objects.
Report the full-set delta too, even if small.

## E2 (secondary): 3D Gaussian selection cleanup for object removal → artifact reduction

**Baseline**: remove Gaussians by identity classification as in the official removal script.

**Improved**: before removal, refine the selected Gaussian set with 3D neighborhood
majority voting (KNN over Gaussian centers) + statistical outlier rejection, so floaters
mislabeled as the object are also removed and boundary Gaussians aren't over-deleted.

**Metrics** (honest, defined before running):
- floater count / leftover-Gaussian count inside the removed object's 3D bbox,
- % of views with visible artifacts (blind A/B judgment by 2 team members, fixed protocol),
- before/after multi-view renders.

## Ablation table (report §4.4)

| Config | P1 | P2 | P3 | figurines mIoU/mBIoU | ramen | teatime | failure-subset IoU |
|--------|----|----|----|----------------------|-------|---------|--------------------|
| Baseline | – | – | – | | | | |
| +P1 | ✓ | – | – | | | | |
| +P1+P2 | ✓ | ✓ | – | | | | |
| Full | ✓ | ✓ | ✓ | | | | |

## Honesty rules

- Identical training schedule, seeds, iterations, and eval protocol for both arms.
- If a component hurts, keep it in the table and analyze why.
- If the 20% relative gain only holds on a subset, state the subset definition explicitly
  in the report and show the full-set numbers alongside.
- For the final H3 checkpoint, keep the claim scoped to the predeclared four-prompt failure
  subset and explicitly mention the small teatime regression.

## Implemented H3 ablation snapshot

| Config | red apple | wavy noodles in bowl | cookies on a plate | spoon handle | failure-subset mean IoU |
|--------|-----------|----------------------|--------------------|--------------|-------------------------|
| Baseline | 0.0000 | 0.1662 | 0.2227 | 0.0526 | **0.1104** |
| `union_all_views` | 0.6473 | 0.1662 | 0.1898 | 0.0526 | **0.2640** |
| `vote_ge2` | 0.6473 | 0.1662 | 0.2227 | 0.0000 | **0.2591** |
| `majority` | 0.6473 | 0.1662 | 0.2227 | 0.0000 | **0.2591** |

## Run commands

```bash
# P1 runs require regenerating pseudo-labels then retraining:
python scripts/filter_pseudo_labels.py --in data/lerf_mask/${SCENE}/object_mask \
    --out data/lerf_mask/${SCENE}/object_mask_filtered --min-area 0.001 --vote-window 5
python train.py -s data/lerf_mask/${SCENE} -m output/${SCENE}_p1 ...
# P2/P3 are post-hoc on rendered masks (no retraining):
python scripts/refine_masks.py --pred output/${SCENE}_baseline/test/ours_30000/objects \
    --rgb output/${SCENE}_baseline/test/ours_30000/renders --components --guided-filter
python script/eval_lerf_mask.py ...   # same eval for every arm
```
