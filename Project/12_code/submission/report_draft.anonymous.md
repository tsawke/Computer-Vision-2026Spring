# Object-Level Segmentation and Editing in 3D Gaussian Splatting

<!--
Team: *** (***), *** (***), *** (***), *** (***)
-->

**Student Name:** ***, ***, ***, ***  
**Student ID:** ***, ***, ***, ***  

**Course:** CS308 Computer Vision (2026 Spring) · Final Project — Topic 5: Segmentation in 3D Gaussian Splatting

> **Abstract.** We study object-level segmentation and editing inside 3D Gaussian
> Splatting (3DGS) by reproducing and extending *Gaussian Grouping* [R2]. Our work has four
> tracked deliverables. First, we reproduce the official Gaussian Grouping baseline on all
> three LERF-Mask scenes, landing within roughly one mIoU point of the published numbers.
> Second, we validate the official downstream editing path (object removal and inpainting)
> on the `bear` and `mipnerf360/kitchen` scenes, fixing a conservative empty-test bug in the
> upstream edit scripts. Third, we add one fair, checkpoint-reusing enhancement —
> cross-view object-ID aggregation — that lifts a *predeclared* failure subset from mean IoU
> `0.1104` to `0.2640` (`+139.1%` relative) **without retraining the backbone**. Fourth, we
> close the loop on real data: we capture a tabletop scene with a phone, reconstruct it with
> COLMAP (`213 / 213` images registered), train a 10k grouped-Gaussian model locally on an
> RTX 5070 Ti (train PSNR `28.05 dB`), and perform a 3D red-can object removal. Throughout,
> we keep every claim narrow and auditable: each quantitative result maps to a tracked run
> ID, and we report the residual artifacts of the custom edit as an honest limitation rather
> than hiding them.

## 1. Introduction

3D Gaussian Splatting (3DGS) [R1] reconstructs a scene as a large set of anisotropic 3D
Gaussians that can be rendered in real time with high visual fidelity. It has quickly become
a practical representation for novel-view synthesis. However, a raw 3DGS scene is a flat
"soup" of primitives with no notion of *objects*: there is no built-in way to ask "which
Gaussians belong to the red apple?" and therefore no principled way to select, recolor,
remove, or inpaint a single object. Object-level scene understanding is the natural next
step once a scene can be reconstructed efficiently.

*Gaussian Grouping* [R2] targets exactly this gap. It augments every Gaussian with a learned
*identity* feature and supervises those features with 2D pseudo-labels lifted from
foundation models (SAM [R3], Grounding DINO [R4], and DEVA [R5] for cross-frame tracking).
After training, Gaussians that belong to the same physical object share a grouping code, so
the scene becomes editable at the object level: object-specific rendering, removal, and
inpainting all become possible.

In practice the pipeline is fragile in several places, and these fragilities — not the
headline idea — are what determine whether a reproduction succeeds:

- It depends on **noisy 2D pseudo-labels**. If the masks for an object are incomplete or
  inconsistent, the lifted 3D identity is wrong.
- Object identities must **stay consistent across views**. The text-prompt selection step
  in the official evaluation chooses object IDs from a *single* reference view and
  propagates them to all test views, which is brittle when that one view is unlucky.
- Downstream editing **amplifies segmentation errors** into visible artifacts: a slightly
  wrong group boundary becomes a hole or a floating blob after object removal.
- The official codebase has **environment- and cluster-specific assumptions** (CUDA
  architecture, empty test splits) that can make a logically correct result fail to
  reproduce.

Our project therefore focused on four concrete goals:

1. **Reproduce** the Gaussian Grouping baseline honestly on the official LERF-Mask
   benchmark, with metrics close to the paper.
2. **Validate** at least two downstream editing applications (removal and inpainting)
   using the official edit scripts.
3. **Extend** the project beyond pure reproduction by adding one *fair, tracked*
   enhancement that reuses the preserved checkpoints rather than retraining.
4. **Audit custom data end-to-end**: run a real self-captured scene through capture →
   COLMAP → pseudo-labeling → local 3D Gaussian Grouping training → rendering → object
   removal, so that the custom-data story is reproducible rather than aspirational.

Our final reproduced baseline is within about one mIoU point of the paper on all three
LERF-Mask scenes. Our tracked Stage-5 enhancement improves the predeclared failure subset
from mean IoU `0.1104` to `0.2640` (`+139.1%` relative) **without retraining the backbone**,
while we keep the claim narrow: the win is concentrated in a brittle one-view selection
failure case, and not every hard prompt improves. The self-captured scene closes the project
loop: it trains to a 10k grouped-Gaussian checkpoint locally on an RTX 5070 Ti and supports
red-can 3D object removal, with honestly reported residual artifacts.

## 2. Related Work

This project sits at the intersection of four lines of work.

**3D scene representation with Gaussian Splatting.** 3DGS [R1] represents a scene with
explicit, differentiable 3D Gaussians and a tile-based rasterizer, achieving real-time,
high-quality novel-view synthesis from posed images. Compared with implicit NeRF-style
fields, the explicit point-like representation is faster to render and, crucially for this
project, *easier to edit* because individual primitives can be selected and modified
directly. Mip-NeRF 360 [R7] established the unbounded "360°" scenes (such as `kitchen`) that
we reuse for downstream editing.

**Object-level and open-vocabulary 3D understanding.** Attaching semantics to a reconstructed
scene is an active area. LERF [R6] embeds CLIP-style language features into a radiance field
so the scene can be queried by text. Gaussian Grouping [R2] takes a more explicit route: it
learns a per-Gaussian identity embedding and a small classification head so that objects
become discrete, selectable groups, and it ships the LERF-Mask benchmark used for our
quantitative evaluation.

**2D foundation models as pseudo-label generators.** Because dense 3D object labels are
expensive, Gaussian Grouping bootstraps supervision from 2D models. Segment Anything (SAM)
[R3] produces class-agnostic masks; Grounding DINO [R4] grounds free-form text to boxes for
open-set detection; and DEVA [R5] propagates and associates masks across frames so that the
same physical object keeps a consistent label through a video. Our enhancement directly
targets the failure mode of the *selection* step built on these models.

**3D editing pipelines.** Object removal and inpainting turn segmentation quality into a
visible downstream task. The official Gaussian Grouping edit scripts remove an object by
deleting its grouped Gaussians and re-rendering; inpainting then fills the exposed region,
with the 2D follow-on relying on LaMa [R9]. Reconstruction of our custom scene uses COLMAP
[R8] for structure-from-motion. For these editing routes, *pipeline stability* matters as
much as raw IoU, which motivates several of our engineering fixes.

## 3. Method

We did **not** propose a new training objective. Following the course guidance, we describe
the existing Gaussian Grouping method in our own words, state exactly how we reproduced it,
and then describe and justify the one targeted improvement we added on top of the preserved
checkpoints.

### 3.1 Baseline Pipeline

Our baseline follows Gaussian Grouping [R2] as closely as possible. Conceptually it has four
stages:

1. **Pseudo-labels.** For each LERF-Mask scene we use the official data layout and the
   official 2D pseudo-label path (SAM + DEVA association) so that every training image has a
   set of consistent object-identity masks.
2. **Grouped-Gaussian training.** We train with the official 30k-iteration schedule and
   configuration. In addition to color and geometry, each Gaussian carries an identity
   embedding; a lightweight linear classifier maps embeddings to object IDs, supervised by
   the pseudo-labels and a 3D regularization term that encourages spatially close Gaussians
   to share an identity.
3. **Identity rendering + prompt selection.** We render per-view object-identity logits with
   the official `render_lerf_mask.py`, then use a text prompt (via Grounded-SAM on a single
   reference view) to choose which learned object ID corresponds to the queried object. The
   chosen ID is propagated to all test views and evaluated against the official LERF-Mask
   masks with the same IoU / boundary-IoU logic.
4. **Reuse for editing.** The trained grouped representation is reused directly for
   downstream object removal and inpainting (Section 3.2).

The practical execution path on our cluster was constrained by the CUDA toolchain:

- `train.py` and `render.py` ran on an **L40** after a multi-architecture rebuild of the
  rasterizer / k-NN stack.
- `render_lerf_mask.py` and the official evaluation ran on **`gpu022` (RTX 2080 Ti, 11 GB)**,
  because torch `1.12.1` + CUDA `11.3` could not JIT the L40 `compute_89` path for that
  particular script. Discovering and pinning this split was essential for reproducibility.

### 3.2 Downstream Editing Path

We validated the official edit scripts on two scenes: `bear` (removal **and** inpainting)
and `mipnerf360/kitchen` (removal). Object removal selects the target object ID in the
learned 3D identity field, deletes the associated Gaussians, and re-renders the affected
views; inpainting additionally fills the exposed background.

Both downstream scenes exposed a conservative but important bug: the official scripts assumed
that **at least one test view existed** when assembling the concatenated comparison / video
outputs. On our cluster both editing scenes effectively had empty test splits, so the
scripts crashed at the output-assembly stage even though the 3D edit itself was correct. We
patched the removal and inpainting scripts to **skip concat/video export safely when no
views are rendered**. This matters methodologically: without the fix, a pure output-assembly
bug would have masqueraded as a model failure.

### 3.3 Our Enhancement: Cross-View Object-ID Aggregation

Our Stage-5 enhancement does **not** retrain the backbone. Instead, it targets one of the
clearest failure modes we observed in Section 4: the text-prompt object-ID selection in
`render_lerf_mask.py` uses Grounded-SAM on a **single reference view** and then propagates
the chosen IDs to all test views. This is brittle — if the first view does not contain a
clean, complete instance of the queried object, the *entire* scene's prediction for that
prompt can collapse to IoU `0.0`.

The key observation is that the trained 3D identity field is already multi-view consistent;
only the *selection* is single-view. So we can repair selection robustness purely as a
post-hoc step over the frozen checkpoint. We implemented a tracked evaluation helper that:

1. Reuses the preserved Stage-3 checkpoints (no retraining, no new Gaussians).
2. Reuses the archived official baseline prediction roots under `result/lerf_mask/<scene>`.
3. Regenerates **only** the four predeclared failure-query masks using cross-view ID
   aggregation: it collects the candidate object IDs selected on every view and combines
   them, instead of trusting a single view.
4. Overwrites only those masks inside *copied* baseline roots, leaving everything else
   identical.
5. Re-evaluates with the **same** official IoU / boundary-IoU logic, so the comparison is
   apples-to-apples.

We evaluated three aggregation policies:

- `union_all_views` — take the union of object IDs selected by any view;
- `vote_ge2` — keep an ID if at least two views select it;
- `majority` — keep an ID selected by a majority of views.

The best arm is `union_all_views`, which repairs the catastrophic `figurines / red apple`
failure while keeping the evaluation fair. Because nothing is retrained and only four masks
change, any improvement is attributable solely to selection robustness.

## 4. Experiments

### 4.1 Datasets and Assets

**Quantitative scenes (LERF-Mask benchmark [R2]).** We evaluate on the three official
LERF-Mask scenes with ground-truth test masks and text prompts:

- `figurines`
- `ramen`
- `teatime`

**Qualitative / downstream scenes.** For the editing applications we use:

- `bear` (the Gaussian Grouping editing scene), for removal and inpainting;
- `mipnerf360/kitchen` (Mip-NeRF 360 [R7]), for removal.

**Custom data (self-captured).** For the end-to-end custom-data audit we captured a real
tabletop scene: three 4K/60fps phone videos covering a top orbit, a high-angle orbit, and a
low near-horizontal orbit. The scene contains a **red can** as the custom target and a gray
mug as a distractor. Raw videos are kept outside the code package under
`../custom_capture/raw/`; the lightweight reproducibility evidence is packaged inside
`12_code/custom_capture/reports/` and mirrored in the workspace under
`../custom_capture/reports/`. The measured processing result is:

- **frame extraction:** `3 fps`, `217` candidate frames from the three videos;
- **blur filtering:** `213` sharp frames kept at `3840x2160`;
- **COLMAP working input:** the sharp frames resized to `1920x1080`;
- **COLMAP registration:** `213 / 213` images registered, ratio `1.0000`;
- **sparse model:** `33,203` points, mean track length `9.4251`, mean reprojection error
  `0.7127 px`;
- **pseudo-label target:** a deterministic red-can mask, present on `206 / 213` frames after
  conservative border and connected-component filtering;
- **local toolchain:** PyTorch `2.10.0+cu128`, CUDA `12.8` nvcc, VS Build Tools 2022, RTX
  `5070 Ti` laptop GPU (`sm_120`);
- **Gaussian Grouping training:** `10,000` iterations at `-r 8`, `256` object classes,
  final train L1 `0.0269`, train PSNR `28.05 dB`;
- **final custom checkpoint:** `365,305` Gaussians at `iteration_10000`;
- **downstream custom edit:** red-can 3D object removal using selected object id `1` and
  removal threshold `0.3`.

These custom-scene gates are recorded as `R006` (capture / COLMAP), `R007` (pseudo-label
preflight), and `R013` (local 10k custom training, rendering, and 3D removal) in
`experiment_log.md`. We used a deterministic HSV red-target extractor (thresholding,
morphology, border-connected rejection, largest-component selection) rather than a language
model for the local pseudo labels, because the Windows path was designed to be fully
reproducible without downloading the entire Grounded-SAM / DEVA stack. The rule is
intentionally conservative: it produces clean labels for the red can while leaving the gray
mug as an unlabeled distractor.

### 4.2 Implementation Details

Our **primary working environment was a local Windows laptop**, which ran the entire
self-captured custom-scene pipeline as well as all report / slide / figure builds. A shared
GPU cluster was used only as support for the three public LERF-Mask scenes.

**Local laptop (primary environment):**

- GPU: `NVIDIA GeForce RTX 5070 Ti Laptop GPU`, compute capability `12.0` (`sm_120`).
- Conda environment `cv`, Python `3.11`, PyTorch `2.10.0+cu128`, CUDA `12.8` nvcc.
- Windows compiler: Visual Studio Build Tools 2022 under `C:\VSBT`; CUDA build path via
  conda-forge `cuda-nvcc=12.8` with `TORCH_CUDA_ARCH_LIST=12.0`.
- Upstream compatibility patch (tracked at
  `patches/gaussian-grouping/windows_torch210_cuda128_extension_compat.patch`): replace the
  CUDA-side `torch/extension.h` includes with lighter ATen headers for the two custom
  extensions, add `Library\lib` to the linker path for `cudart.lib`, and resize object masks
  with nearest-neighbor interpolation when image / mask sizes differ.
- Verified local kernels: `simple_knn._C.distCUDA2()` was smoke-tested on CUDA before
  training.
- Used for: custom-scene COLMAP reconstruction, local 10k Gaussian Grouping training,
  identity rendering, red-can 3D removal, and all report / slide / figure assembly.

**Server cluster (public-scene support; tracked in `configs/environment.yml` and
`configs/gpu_info.txt`):**

- Gaussian Grouping commit: `0ab60afed3385b717c985af1d30a20f7b0884c89`; Torch `1.12.1`,
  CUDA runtime `11.3`.
- L40 is safe for `train.py` and `render.py` after a multi-architecture rebuild.
- L40 is **not** safe for `render_lerf_mask.py` under the current torch/CUDA stack, so that
  script and the LERF-Mask evaluation run on `gpu022` (`RTX 2080 Ti, 11264 MiB`).
- Downstream heavy editing should prefer larger-memory GPUs.

For auditability, every quantitative claim in Section 4.4 maps directly to a tracked run ID
in `experiment_log.md`: baseline reproduction `R002`–`R004`, downstream editing `R008`–`R010`,
the Stage-5 enhancement / ablation `R012`, and the custom-scene
capture / COLMAP / pseudo-label / training / edit gates `R006`, `R007`, and `R013`.

### 4.3 Metrics

We use the standard LERF-Mask and reconstruction metrics so that our numbers are directly
comparable to the paper and to the upstream tooling.

- **mIoU (mean Intersection-over-Union).** For each text prompt, IoU is the intersection of
  the predicted and ground-truth object masks divided by their union; mIoU averages IoU over
  all prompts in a scene. This is our primary segmentation-quality metric. Higher is better.
- **mBIoU (mean boundary IoU).** Boundary IoU restricts the IoU computation to a thin band
  around the mask boundary, so it is sensitive to how well an object's *silhouette* is
  recovered (thin structures, edges). We report it alongside mIoU because object editing is
  especially sensitive to boundary quality.
- **Relative IoU gain.** For the enhancement we report the relative change of the
  failure-subset mean IoU, `(improved − baseline) / baseline`, to make the size of the repair
  explicit.
- **PSNR (Peak Signal-to-Noise Ratio)** and **L1**. For the custom-scene reconstruction we
  report the training-view photometric reconstruction quality (L1 and PSNR in dB). Higher
  PSNR / lower L1 means a sharper reconstruction; these are training-view diagnostics for a
  short custom schedule, not a held-out benchmark.
- **COLMAP reconstruction metrics.** For the custom scene we report the **registration
  ratio** (fraction of input images successfully registered into the main sparse model),
  the **number of sparse points**, the **mean track length** (how many images observe an
  average 3D point), and the **mean reprojection error** in pixels. These quantify how
  trustworthy the recovered camera poses are before any Gaussian training.

We did not modify the evaluator between the baseline and improved arms, so all
baseline-vs-improved deltas are produced by the same official IoU / boundary-IoU code.

### 4.4 Experimental Design and Results

Our experiments are organized to answer four questions in order: (i) does the baseline
reproduce? (ii) where does it fail? (iii) does the proposed enhancement fix the declared
failures fairly, and at what cost on the full set? and (iv) does the method survive on real
self-captured data end-to-end?

#### 4.4.1 Baseline Reproduction

Table 1. Baseline reproduction on the official 30k setup.

| Scene | Our mIoU | Our mBIoU | Paper ref. (approx.) | Notes |
|---|---:|---:|---:|---|
| figurines | 0.6880 | 0.6681 | 0.697 / 0.679 | close to paper; `red apple` collapses to 0.0 |
| ramen | 0.7745 | 0.6913 | 0.770 / 0.687 | essentially on target |
| teatime | 0.7073 | 0.6690 | 0.717 / 0.661 | close overall; thin-structure weakness remains |

These scene-level numbers come directly from the official evaluation runs `R002`, `R003`,
and `R004` recorded in `experiment_log.md` Section 1. All three scenes land within roughly
one mIoU point of the paper references, which establishes a *credible* baseline rather than a
fragile partial reproduction and justifies fair baseline-vs-improved comparisons on the same
cluster and codebase.

#### 4.4.2 Predeclared Failure Subset

Before running the enhancement, we declared the Stage-5 failure subset as the prompts with
baseline IoU `< 0.25`. Declaring the subset *first* prevents cherry-picking the improvement.

| Scene | Prompt | Baseline IoU | Baseline BIoU |
|---|---|---:|---:|
| figurines | red apple | 0.0000 | 0.0000 |
| ramen | wavy noodles in bowl | 0.1662 | 0.1176 |
| teatime | cookies on a plate | 0.2227 | 0.1217 |
| teatime | spoon handle | 0.0526 | 0.0526 |

The per-query values are the exact weak-prompt rows from the same baseline run set
`R002`–`R004`. Baseline failure-subset mean IoU = `0.1104`; the harder target set in our plan
was `>= 0.1375`. The dominant failure is `figurines / red apple` at exactly `0.0000`, a
textbook single-view selection miss.

#### 4.4.3 Enhancement Results and Ablation

Table 2. Cross-view object-ID aggregation on the predeclared failure subset.

| Config | red apple | wavy noodles in bowl | cookies on a plate | spoon handle | failure-subset mean IoU | failure-subset mean BIoU | relative IoU gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.0000 | 0.1662 | 0.2227 | 0.0526 | 0.1104 | 0.0730 | -- |
| `union_all_views` | 0.6473 | 0.1662 | 0.1898 | 0.0526 | 0.2640 | 0.2022 | +139.1% |
| `vote_ge2` | 0.6473 | 0.1662 | 0.2227 | 0.0000 | 0.2591 | 0.1958 | +134.7% |
| `majority` | 0.6473 | 0.1662 | 0.2227 | 0.0000 | 0.2591 | 0.1958 | +134.7% |

All Table-2 values come from the single tracked Stage-5 evaluation run `R012`, which reused
the archived Stage-3 checkpoints and the official baseline prediction roots. The best arm,
`union_all_views`, clears the harder target honestly (`0.2640 >= 0.1375`). The gain is **not
uniform**, and we report that explicitly:

- The major win is `figurines / red apple`, which rises from `0.0000` to `0.6473`.
- `ramen / wavy noodles in bowl` stays unchanged.
- `teatime / cookies on a plate` regresses slightly under `union_all_views`.
- `vote_ge2` and `majority` are hurt by the thin `spoon handle` prompt (it drops to `0.0`).

Our honest claim is therefore:

> Cross-view ID aggregation substantially improves the **predeclared failure subset**,
> especially for catastrophic single-view selection misses, but it is not a universal
> full-scene improvement.

<figure class="report-figure report-figure-medium">
  <img
    src="../figures/stage5/h3_multiview/figurines_red_apple_union_all_views_grid.png"
    alt="Representative Stage-5 result for the figurines red apple failure case."
  />
  <figcaption>
    <strong>Figure 1.</strong> Representative Stage-5 result: <code>union_all_views</code>
    repairs the catastrophic <code>figurines/red apple</code> selection failure
    (IoU <code>0.0000 → 0.6473</code>) without retraining the backbone. This qualitative grid
    is part of the tracked <code>R012</code> output bundle synced under
    <code>figures/stage5/h3_multiview/</code>.
  </figcaption>
</figure>

<figure class="report-figure report-figure-medium">
  <img
    src="../figures/stage5/h3_multiview/teatime_cookies_union_all_views_grid.png"
    alt="Stage-5 result for the teatime cookies prompt."
  />
  <figcaption>
    <strong>Figure 2.</strong> The <code>teatime/cookies on a plate</code> prompt regresses
    slightly under <code>union_all_views</code> (IoU <code>0.2227 → 0.1898</code>): unioning
    candidate IDs across views can pull in nearby plate fragments. This is part of why we
    scope the claim to the declared failure subset (run <code>R012</code>).
  </figcaption>
</figure>

<figure class="report-figure report-figure-medium">
  <img
    src="../figures/stage5/h3_multiview/teatime_spoon_union_all_views_grid.png"
    alt="Stage-5 result for the teatime spoon handle prompt."
  />
  <figcaption>
    <strong>Figure 3.</strong> The thin <code>teatime/spoon handle</code> prompt is the hard
    case for voting policies: <code>vote_ge2</code> and <code>majority</code> drop it to
    <code>0.0</code>, while <code>union_all_views</code> at least preserves the baseline
    <code>0.0526</code>. Thin structures remain the main weakness (run <code>R012</code>).
  </figcaption>
</figure>

#### 4.4.4 Full-Scene Side Effects

Table 3. Full-scene effect of the best policy (`union_all_views`).

| Scene | Baseline mIoU / mBIoU | Improved mIoU / mBIoU | Delta |
|---|---|---|---|
| figurines | 0.6880 / 0.6681 | 0.7804 / 0.7458 | strong positive |
| ramen | 0.7745 / 0.6913 | 0.7745 / 0.6913 | unchanged |
| teatime | 0.7073 / 0.6690 | 0.7040 / 0.6663 | small regression |

These full-scene deltas are also from `R012`; no retraining or evaluator change was
introduced between the baseline and improved arms. The pattern explains why the subset
definition matters: repairing `red apple` lifts the whole `figurines` scene strongly, but the
same union rule slightly hurts `teatime`. The method is clearly useful, but the full-set story
is mixed rather than uniformly positive — which is exactly what an honest, fair evaluation
should surface.

#### 4.4.5 Downstream Editing Results

We validated the official edit path as follows:

| Scene | Removal | Inpaint | Notes |
|---|---|---|---|
| bear | yes | yes | both complete after the empty-test safeguards; H2 figures exported |
| kitchen | yes | not run | removal complete on L40; inpainting left as optional follow-up |

The table maps to downstream runs `R008` (`bear` removal), `R009` (`kitchen` removal), and
`R010` (`bear` inpaint). `R011` is intentionally pending because the Stage-4 gate was already
satisfied once `bear` inpainting completed cleanly. The most report-ready grids are shown
below: Stage-4 `bear` removal, Stage-4 `bear` inpainting, and Stage-4 `mipnerf360/kitchen`
removal.

<figure class="report-figure report-figure-wide">
  <img
    src="../figures/stage4/bear/bear_before_after_grid.png"
    alt="Bear scene removal before and after grid."
  />
  <figcaption>
    <strong>Figure 4.</strong> Stage-4 object removal on <code>bear</code>, exported from the
    preserved successful outputs after the empty-test safeguards were applied to the official
    edit script. Derived from the successful <code>R008</code> rerun outputs.
  </figcaption>
</figure>

<figure class="report-figure report-figure-wide">
  <img
    src="../figures/stage4/bear_inpaint/bear_inpaint_before_after_grid.png"
    alt="Bear scene inpainting before and after grid."
  />
  <figcaption>
    <strong>Figure 5.</strong> Stage-4 inpainting on <code>bear</code>, using the same
    preserved grouped checkpoint and the tracked empty-test-safe downstream path. Unlike pure
    removal, inpainting hallucinates plausible background where the object used to be. Derived
    from the successful <code>R010</code> outputs.
  </figcaption>
</figure>

<figure class="report-figure report-figure-wide">
  <img
    src="../figures/stage4/kitchen/kitchen_before_after_grid.png"
    alt="Kitchen scene removal before and after grid."
  />
  <figcaption>
    <strong>Figure 6.</strong> Stage-4 object removal on <code>mipnerf360/kitchen</code>,
    rerun from the existing checkpoint on a higher-memory GPU without retraining the scene.
    Derived from the successful <code>R009</code> outputs.
  </figcaption>
</figure>

#### 4.4.6 Custom Self-Captured Scene (End-to-End)

This subsection is the real-data audit. The full pipeline — capture, blur filtering, COLMAP
reconstruction, deterministic pseudo-labeling, local Gaussian Grouping training, rendering,
and 3D removal — was executed locally and is summarized in Figure 7.

<figure class="report-figure report-figure-wide">
  <img
    src="../figures/stage6_custom/custom_pipeline_actual.png"
    alt="End-to-end custom-scene pipeline from capture to 3D removal."
  />
  <figcaption>
    <strong>Figure 7.</strong> End-to-end custom-scene pipeline: phone capture → frame
    extraction and blur filtering → COLMAP structure-from-motion → deterministic red-can
    pseudo-labels → local 10k Gaussian Grouping training → identity rendering → red-can 3D
    object removal. Gates <code>R006</code>, <code>R007</code>, and <code>R013</code>.
  </figcaption>
</figure>

<figure class="report-figure report-figure-wide">
  <img
    src="../figures/stage6_custom/custom_capture_contact_sheet.png"
    alt="Contact sheet of self-captured custom scene frames."
  />
  <figcaption>
    <strong>Figure 8.</strong> Self-captured custom-scene frames after filtering. The three
    rows show the top, high-angle, and low-angle orbit segments used for COLMAP and
    pseudo-label generation (<code>213</code> sharp frames kept from <code>217</code>
    candidates).
  </figcaption>
</figure>

<figure class="report-figure report-figure-wide">
  <img
    src="../figures/stage6_custom/custom_colmap_reconstruction_status.png"
    alt="COLMAP sparse reconstruction and registration metrics for the self-captured scene."
  />
  <figcaption>
    <strong>Figure 9.</strong> COLMAP reconstruction on the self-captured scene: all filtered
    frames register into the main sparse component (<code>213 / 213</code>, ratio
    <code>1.0000</code>, <code>33,203</code> points, <code>0.7127 px</code> mean reprojection
    error), clearing the declared <code>&gt;= 95%</code> registration gate.
  </figcaption>
</figure>

After reconstruction we trained the grouped representation for 10k iterations and rendered
the predicted red-can identity masks. Figure 10 shows that the learned 3D masks closely
follow the deterministic pseudo masks across all three orbit types.

<figure class="report-figure report-figure-wide">
  <img
    src="../figures/stage6_custom/custom_3d_training_segmentation_grid.png"
    alt="Custom scene 10k Gaussian Grouping render and segmentation grid."
  />
  <figcaption>
    <strong>Figure 10.</strong> Self-captured custom scene after 10k Gaussian Grouping
    training (train PSNR <code>28.05 dB</code>, <code>365,305</code> Gaussians). The 3D
    predicted red-can masks track the deterministic pseudo masks across top, high-angle, and
    low-angle views.
  </figcaption>
</figure>

Finally we used the trained grouped representation for red-can object removal. This is a real
3D Gaussian edit, not a 2D mask playback: the edit script selects class id `1` in the learned
3D object logits, removes the associated Gaussians, and re-renders the same views. As expected
for an imperfect 10k custom scene, removal leaves local hole / floating-opacity artifacts near
the can footprint. We keep these artifacts visible as evidence for failure analysis rather
than hiding them.

<figure class="report-figure report-figure-wide">
  <img
    src="../figures/stage6_custom/custom_3d_removal_before_after_grid.png"
    alt="Custom scene red-can 3D removal before and after grid."
  />
  <figcaption>
    <strong>Figure 11.</strong> Custom red-can 3D removal after local 10k training. The red
    can is removed from the grouped 3D representation; the residual blur and local opacity
    artifacts show where the short custom schedule and pseudo-label noise still limit edit
    quality (run <code>R013</code>).
  </figcaption>
</figure>

#### 4.4.7 Failure Analysis

The most important failure modes we observed are:

1. **Single-view prompt-selection brittleness.** The original pipeline can fail completely if
   the one view used by Grounded-SAM does not expose the right object instance cleanly. This
   is the failure our Stage-5 enhancement targets, and it is responsible for the
   `figurines / red apple` collapse to `0.0`.
2. **Cluster-dependent execution fragility.** A result can be logically correct yet
   unreproducible if the GPU path is wrong (`render_lerf_mask.py` on L40) or if the node is
   unreliable. Pinning the `gpu022` split was a real part of the work.
3. **Downstream empty-test assumptions.** The official edit scripts were not robust to empty
   rendered test branches in our setup, which would have made Stage 4 look like a model
   failure rather than a conservative output-assembly bug.
4. **Custom-scene edit artifacts.** The local 10k custom run successfully learns the red-can
   grouping and removes the target in 3D, but the removal output exposes local blur, holes,
   and floating opacity around the can footprint. The most likely causes are pseudo-label
   noise near specular / printed regions, the limited 10k schedule (vs. 30k for the public
   scenes), and the fact that pure removal — unlike inpainting — does not hallucinate new
   table texture to fill the exposed region.

## 5. Conclusion

We tackled object-level segmentation and editing inside 3D Gaussian Splatting by reproducing
and extending Gaussian Grouping. We reproduced the official baseline on all three LERF-Mask
scenes within roughly one mIoU point of the paper, validated two downstream editing routes
(removal and inpainting) after fixing a conservative empty-test bug, and implemented a fair,
tracked Stage-5 enhancement that reuses the preserved checkpoints and lifts the *predeclared*
failure subset from mean IoU `0.1104` to `0.2640` (`+139.1%` relative) without retraining.

The main technical takeaway is that **cross-view object-ID selection robustness matters**: a
single catastrophic prompt-selection miss can dominate the failure cases, and a lightweight
post-hoc aggregation can recover a large fraction of that error for free.

The main **limitation** is scope. Our best improvement is narrow and honest rather than
universal — it helps the declared failure subset (and the `figurines` scene) but slightly
regresses `teatime`; `kitchen` inpainting remains an optional follow-up; and the self-captured
custom removal is visibly artifact-prone. Even so, the final project includes a real custom
capture, 100% COLMAP registration, local 10k custom Gaussian Grouping training, a custom 3D
red-can removal, and completed public-scene 3D editing evidence. Natural next steps are a
full 30k schedule on the custom scene, an inpainting follow-on for the custom removal, and
extending cross-view aggregation into a confidence-weighted selection rather than a hard
union.

## References

[R1] Bernhard Kerbl, Georgios Kopanas, Thomas Leimkuhler, and George Drettakis. 2023.
*3D Gaussian Splatting for Real-Time Radiance Field Rendering.* ACM Transactions on
Graphics 42(4). Project/code: <https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/>

[R2] Mingqiao Ye, Martin Danelljan, Fisher Yu, and Lei Ke. 2024. *Gaussian Grouping:
Segment and Edit Anything in 3D Scenes.* ECCV 2024. Official code and LERF-Mask benchmark:
<https://github.com/lkeab/gaussian-grouping>

[R3] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura
Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollar, and
Ross Girshick. 2023. *Segment Anything.* arXiv:2304.02643. Official code:
<https://github.com/facebookresearch/segment-anything>

[R4] Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang, Jie Yang, Chunyuan Li,
Jianwei Yang, Hang Su, Jun Zhu, and Lei Zhang. 2023. *Grounding DINO: Marrying DINO with
Grounded Pre-Training for Open-Set Object Detection.* arXiv:2303.05499. Official code:
<https://github.com/IDEA-Research/GroundingDINO>

[R5] Ho Kei Cheng, Seoung Wug Oh, Brian Price, Alexander Schwing, and Joon-Young Lee.
2023. *Tracking Anything with Decoupled Video Segmentation.* ICCV 2023. Official code:
<https://github.com/hkchengrex/Tracking-Anything-with-DEVA>

[R6] Justin Kerr, Chung Min Kim, Ken Goldberg, Angjoo Kanazawa, and Matthew Tancik. 2023.
*LERF: Language Embedded Radiance Fields.* ICCV 2023. Project/code: <https://lerf.io>

[R7] Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan, and Peter
Hedman. 2022. *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields.* CVPR 2022.
Project/code: <https://jonbarron.info/mipnerf360/>

[R8] Johannes Lutz Schonberger and Jan-Michael Frahm. 2016. *Structure-from-Motion
Revisited.* CVPR 2016. Official project/code: <https://github.com/colmap/colmap>

[R9] Roman Suvorov, Elizaveta Logacheva, Anton Mashikhin, Anastasia Remizova, Arsenii
Ashukha, Aleksei Silvestrov, Naejin Kong, Harshith Goka, Kiwoong Park, and Victor
Lempitsky. 2021. *Resolution-robust Large Mask Inpainting with Fourier Convolutions.*
WACV 2022 / arXiv:2109.07161. Project/code: <https://advimman.github.io/lama-project/>

## Contributions

The four members contributed **equally (25% each)**; the percentages below sum to `100` and
match the final commit / run history. Each member owned one major stage of the pipeline and
shared the cross-cutting reproducibility, figure, and packaging work.

| Member (SID) | Tasks actually done | % |
|---|---|---:|
| *** (***) | the core local 3D Gaussian Splatting engineering and the self-captured custom scene (capture, COLMAP, local 10k training, and 3D removal), plus the main report writing and documentation | 25 |
| *** (***) | the server/cluster environment (the L40 vs 2080 Ti CUDA-path split), baseline reproduction on all three LERF-Mask scenes, the official IoU / boundary-IoU evaluation, and the metric tables | 25 |
| *** (***) | the cross-view object-ID aggregation enhancement and ablation, and the downstream 3D editing (removal / inpaint with the empty-test fix) on the public scenes | 25 |
| *** (***) | supplementary media assembly, qualitative figure exports, slide rendering, and the final packaging, validation, and submission-checklist work | 25 |
