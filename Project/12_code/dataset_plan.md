# Dataset Plan

## A. Provided scenes (quantitative core)

| Scene | Source | Role | Notes |
|-------|--------|------|-------|
| figurines | LERF-Mask | quantitative (mIoU/mBIoU) | official GT annotations |
| ramen | LERF-Mask | quantitative | |
| teatime | LERF-Mask | quantitative | |
| counter (or kitchen/garden) | Mip-NeRF360 | qualitative + downstream editing | single-scene download only |

LERF-Mask: download per `gaussian-grouping/docs/dataset.md` (includes GT masks for 6 test
queries per scene). Mip-NeRF360: from https://jonbarron.info/mipnerf360/ — pull ONE scene.

## B. Custom real-world scene (required contribution)

**Scene design**: a tabletop scene with 4–6 distinct objects (different colors/shapes,
one with thin structure to probe limits), on a textured table, against a non-plain
background. Object-centric 360° capture is the highest-success-rate setup for 3DGS.

**Capture protocol** (write this verbatim into report §4.1):
- Phone camera, **fixed exposure + fixed focus** (AE/AF lock), 4K video.
- Slow orbit ×2 heights (~30° and ~50° elevation), ~60–90 s per orbit; plus 10 top-down
  stills. Avoid motion blur: move slowly, good diffuse lighting, no specular table.
- Extract ~150–250 frames: `ffmpeg -i scene.mp4 -vf "fps=2" frames/%04d.jpg`
  (or `bash scripts/extract_custom_frames.sh scene.mp4 frames 2` in this repo).
- Drop blurry frames with the tracked helper:
  `python3 scripts/filter_blurry_frames.py frames frames_sharp --threshold 80 --report-json custom_capture_report.json`
- Run the local readiness gate before upload:
  `python3 scripts/check_custom_capture_readiness.py frames_sharp --report-json custom_capture_report.json`
- Local 5070 Ti laptop one-shot prep:
  `conda run -n cv python scripts\check_local_custom_env.py`, then
  `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_custom_scene_local.ps1`
- Upload target on the server: `~/cs308/code/gaussian-grouping/data/custom_scene/input/`
  so the official `python convert.py -s data/custom_scene` path works unchanged.
- H4 pass/fail gate before training: at least `150` sharp frames kept, no exposure jumps,
  one object boundary clearly separated from the background, and COLMAP registration
  `>= 95%` of frames.

**Processing**:
1. COLMAP (on server): `feature_extractor` → `exhaustive_matcher` → `mapper` →
   repo's `convert.py`. Success check: ≥95% images registered, sane sparse cloud. A tracked
   local checker now exists at `scripts/check_colmap_registration.py`, and the server
   wrapper `scripts/server/stage6_custom_scene_pipeline.sh` now enforces that gate before
   pseudo-label generation or training continue. For regression-only reruns of all
   tracked H4 checks together, use `bash scripts/run_h4_smoke_suite.sh` on clean `HEAD`.
2. Pseudo-masks: same DEVA/SAM pipeline as provided scenes.
3. Train Gaussian Grouping with the same config; segment; run object removal on 1–2 objects.

**Fallbacks**: COLMAP fails → re-capture with slower motion / more texture; still fails →
smaller scene with a single dominant object; record every failed attempt as report material
(the assignment explicitly values "the process of trying and validating").

**Evaluation on custom data**: qualitative multi-view segmentation renders + editing
results; optionally annotate GT masks on 5 held-out views with LabelMe → small honest
mIoU number; failure cases (reflective/thin objects) shown explicitly.

**Current 2026-06-21 custom-scene result**:
- Raw videos: `../custom_capture/raw/custom_scene_1.mp4`, `_2.mp4`, `_3.mp4`.
- Frame gate: `217` candidate frames, `213` sharp frames kept.
- COLMAP gate: `213 / 213` registered images, ratio `1.0000`.
- Target mask: deterministic red-can pseudo labels present on `206 / 213` frames.
- Local training: PyTorch `2.10.0+cu128`, CUDA `12.8`, VS Build Tools 2022, RTX 5070 Ti;
  Gaussian Grouping trained for `10k` iterations at `-r 8`.
- Final 10k metrics: train L1 `0.0269`, train PSNR `28.05 dB`, final point cloud
  `365,305` Gaussians.
- Supplementary media: custom 10k 3D render/segmentation playback and custom 3D red-can
  removal under `../12_sup/`; older 2D sanity-check clips are retained as backups.
- Remaining gap: custom 3D removal is artifact-prone near the red-can footprint; a future
  extension could run a longer schedule or full inpaint stage.

**Claim gate before final report update**: run
`python3 scripts/audit_custom_scene_completion.py --project-root .. --json`. The report
may claim the self-captured capture/COLMAP/pseudo-label/training/edit path after this
audit passes and the corresponding training/removal logs remain present.

## C. Disk budget (server)

LERF-Mask ~2–4 GB · 1 Mip-NeRF360 scene ~2–4 GB · custom ~1 GB · weights ~4 GB ·
outputs ~1–2 GB/scene → total ≈ 20–30 GB. Anything >5 GB: team approval before download.
