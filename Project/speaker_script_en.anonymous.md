# Speaker Script (English) — 15-minute Final Presentation

**Project:** Object-Level Segmentation and Editing in 3D Gaussian Splatting
**Deck:** `submission/slides_beamer.pdf` (17 slides, 16:9)
**Target:** ~15 minutes talk + 3 minutes Q&A
**Team (equal contribution, 25% each):** *** (***), *** (***), *** (***), *** (***)

> Timing cues are in **[mm:ss]** elapsed. Aim to be on Slide 9 by ~7:30 and on Slide 13 by ~11:30. If you are running long, compress Slides 10–11 (ablation / full-scene) — the key numbers are already on screen.

---

## Slide 1 — Title  *[00:00–00:25]*

Good afternoon. We are Group 12, and our project is *Object-Level Segmentation and Editing in 3D Gaussian Splatting*, which is Topic 5. The four of us — ***, ***, ***, and *** — contributed equally, 25% each. In one sentence: we reproduce Gaussian Grouping, validate its 3D editing, add one fair improvement, and then push the whole pipeline through a scene we captured ourselves.

## Slide 2 — Task and Motivation  *[00:25–01:20]*

Let's start with the problem. 3D Gaussian Splatting is fast and photorealistic, but a raw scene is just a "soup" of millions of Gaussians — there is no notion of objects. We want to ask "which Gaussians make up the objects?" and then select it, remove it, or inpaint it. The hard part is threefold: the supervision is only noisy 2D pseudo-labels; the object identity has to stay consistent across many viewpoints; and editing *amplifies* any segmentation error into a visible hole or floating blob. Gaussian Grouping addresses this by lifting 2D pseudo-labels into grouped 3D Gaussians, so the scene becomes editable at the object level. That is our starting point.

## Slide 3 — Our Four Deliverables  *[01:20–02:05]*

Our work has four concrete deliverables. One: reproduce the baseline on all three LERF-Mask scenes, within about one mIoU point of the paper. Two: validate the official editing path — removal and inpainting — on the bear and kitchen scenes. Three: add one *fair* enhancement that reuses the frozen checkpoints with no retraining. And four: take a scene we captured with a phone all the way through capture, COLMAP, pseudo-labels, local training, and a real 3D object removal.

## Slide 4 — Baseline Pipeline  *[02:05–03:10]*

Here is the baseline, kept faithful to the original method. Left to right: 2D pseudo-labels from SAM and DEVA; train grouped 3D Gaussians for 30k iterations, where each Gaussian also carries a learned identity; render per-view identity logits; use a text prompt with Grounded-SAM to select which object ID matches the query; and finally reuse that grouped representation for editing. One reproducibility lesson is worth calling out: we had to split the cluster work — training and rendering on an L40, but the evaluation script pinned to a 2080 Ti because it would not compile on the L40's CUDA architecture.

## Slide 5 — Environment and Hardware  *[03:10–04:05]*

A quick word on our setup, because most of the work was actually done **locally**. Our primary environment was a Windows laptop with an RTX 5070 Ti, running PyTorch 2.10 with CUDA 12.8. On that laptop we ran the *entire* self-captured custom scene — COLMAP, the local 10k Gaussian Grouping training, rendering, and the 3D removal — plus all of the report, slides, and figures. Getting Gaussian Grouping to build on this brand-new GPU architecture required a tracked compatibility patch. The shared GPU cluster — an L40 and a 2080 Ti — was used only as *support*, to reproduce the three public LERF-Mask scenes. So: laptop first, cluster only where we needed more memory or the original CUDA stack.

## Slide 6 — Baseline Reproduction  *[04:05–05:00]*

These are our reproduction numbers.	 all land within roughly one mIoU point of the paper's reference values. The point is not the numbers themselves — it's that the baseline is *credible*. Because the reproduction is solid, every comparison we make later, baseline versus improved, is fair: same cluster, same codebase, same evaluator. These come from tracked runs R002 through R004.

## Slide 7 — Where It Fails  *[05:00–05:55]*

Before changing anything, we isolated a small set of hard cases: prompts where the baseline IoU was below 0.25. There were only four of them, with a mean IoU of 0.1104, so the baseline is mostly working, but these cases reveal where it is brittle. The clearest one is “red apple” in figurines, which gets zero. The important point is that the model did learn the apple in 3D; the failure comes from the single reference view used for selection, which simply did not pick the right object ID.

## Slide 8 — Our Enhancement  *[05:55–07:00]*

So here is our key insight. The 3D identity field is already multi-view consistent — it is only the *selection* that looks at a single view. The baseline runs Grounded-SAM on one reference view and propagates that ID everywhere, so one unlucky view sends the whole prompt to zero. Our fix is purely post-hoc: we collect the candidate object IDs from *every* view and aggregate them, with three policies — union of all views, vote of at least two, and majority. Crucially, we do not retrain anything and we reuse the exact same evaluator. We only regenerate the four failure-query masks and drop them into *copies* of the baseline output, so any improvement is attributable to selection robustness alone.

## Slide 9 — Enhancement Result  *[07:00–07:55]*

And it works. The failure-subset mean IoU goes from 0.1104 to 0.2640 — a relative gain of 139 percent — with no retraining. The single biggest driver is on the right: red apple jumps from zero to 0.65. The harder target in our plan was 0.1375, and we clear it honestly. This is the result we are proudest of, precisely because it is a free, post-hoc fix to a frozen model.

## Slide 10 — Ablation and Honesty  *[07:55–08:50]*

But we want to be honest about the cost. Union of all views is the best policy. The voting policies also fix red apple, but they kill the thin "spoon handle" prompt, dropping it to zero. And even union slightly regresses the cookies prompt. This is exactly why we scope our claim to the *declared failure subset* rather than claiming a universal win. Thin structures stay genuinely hard.

## Slide 11 — Full-Scene Side Effects  *[08:50–09:35]*

The full-scene view tells the same honest story. Repairing red apple lifts the entire figurines scene strongly — from 0.69 to 0.78. Ramen is untouched. But teatime drops by a hair. So the method is clearly useful, but it is not uniformly positive across every scene — and a fair evaluation should surface that. Again, no retraining, no evaluator change.

## Slide 12 — Downstream Editing  *[09:35–10:40]*

Switching to editing. We validated the official removal and inpainting path on three results: bear removal, bear inpainting, and kitchen removal. You can see the object cleanly removed, and for inpainting the background is plausibly filled. There is an engineering point: the official scripts assumed a non-empty test split when assembling the comparison videos, and on our cluster that split was empty, so they crashed at the very end. We made the video export safe under empty splits — otherwise a pure output-assembly bug would have looked like a model failure. Runs R008 to R010.

## Slide 13 — Custom Scene, End-to-End  *[10:40–11:45]*

Now the part that closes the loop: a scene we captured ourselves and ran entirely on the laptop. The full pipeline — frame extraction and blur filtering, COLMAP, deterministic red-can pseudo-labels, local training, and 3D removal. The reconstruction is strong: all 213 filtered frames registered, a registration ratio of one-point-zero, and a sub-pixel reprojection error of 0.71 pixels. We then trained a 10k grouped-Gaussian model locally, reaching a training PSNR of 28 dB with 365 thousand Gaussians.

## Slide 14 — Custom Segmentation and Removal  *[11:45–12:40]*

Here are the custom-scene results. On the left, the 10k model's predicted red-can masks track our pseudo-labels across the top, high, and low orbits. On the right is the actual 3D removal: we select the red-can group, delete those Gaussians, and re-render. I want to be candid — this is a real 3D edit, not a 2D mask trick, and you can see residual blur and small holes where the can used to sit. We report that as a genuine limitation. The likely causes are pseudo-label noise, the shorter 10k schedule, and the fact that pure removal does not hallucinate new table texture the way inpainting would.

## Slide 15 — Metrics and Reproducibility  *[12:40–13:25]*

A quick word on rigor. Our metrics are the standard ones — mIoU and boundary IoU for segmentation, relative IoU gain for the enhancement, PSNR and L1 for the custom reconstruction, and the standard COLMAP statistics. And everything is traceable: every number on every previous slide maps to a tracked run ID, from R002 to R013, all logged in our experiment log. We never changed the evaluator between the baseline and improved comparisons.

## Slide 16 — Limitations and Next Steps  *[13:25–14:10]*

To summarize the limits honestly: our enhancement is targeted, not universal; thin structures like the spoon handle stay hard; the custom 3D removal is artifact-prone; and we left kitchen inpainting as optional follow-up. The natural next steps are a full 30k schedule on the custom scene, an inpainting stage to clean up the custom removal, and turning our hard-union selection into a confidence-weighted one.

## Slide 17 — Summary  *[14:10–15:00]*

To wrap up: we reproduced the baseline to within about one point of the paper, delivered a fair 139-percent gain on the declared failure subset with no retraining, validated removal and inpainting on two public scenes, and closed the loop with a fully self-captured 3D scene at 100-percent COLMAP registration — most of it on a single laptop. The four of us contributed equally, 25 percent each. Reproduction, editing, a fair gain, and real custom validation — that's the project. Thank you.

---

### Q&A quick-reference (not on slides)

- **Why does `union_all_views` beat voting?** Voting needs an ID to appear in several views; thin or rarely-clean objects (spoon handle) never reach quorum, so they drop to zero. Union only needs one good view, which is exactly the single-view failure we are fixing.
- **Why only 10k iterations on the custom scene?** It was a local laptop run on a new GPU architecture; 10k was enough to demonstrate grouping and a real 3D edit. A 30k schedule is the next step.
- **Is the custom pseudo-label a language model?** No — for full local reproducibility it is a deterministic HSV red-target extractor with morphology and largest-component selection.
- **What was the hardest engineering issue?** The CUDA architecture splits: L40 vs 2080 Ti for the eval script on the cluster, and building the extensions for the laptop's RTX 5070 Ti (`sm_120`).
