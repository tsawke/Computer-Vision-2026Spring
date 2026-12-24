# Final Submission Checklist — due 2026-06-21 EOD (Blackboard)

## Files (exact naming!)

- [x] `12_final.pdf` — the report (PDF only; actual group id `12`)
- [x] `12_sup.zip` — supplementary (videos etc.) **+ README describing contents**
- [x] `12_code.zip` — code as a single zip
- [x] Optional final pass: `bash scripts/assemble_blackboard_deliverables.sh --metadata-json submission/final_metadata.json 12`
- [x] Optional current-draft preflight: `python3 scripts/check_h5_draft_readiness.py`
- [ ] Optional clean-HEAD draft rebuild smoke: `bash scripts/smoke_test_h5_draft_readiness.sh`
- [ ] Optional quick regression: `bash scripts/smoke_test_metadata_workspace_root.sh`
- [ ] Optional rehearsal on clean `HEAD`: `bash scripts/smoke_test_final_assembly.sh`
- [ ] Optional one-command smoke suite on clean `HEAD`: `bash scripts/run_h5_smoke_suite.sh`

## Report self-check (before export)

- [x] Fill a real metadata file from `submission/final_metadata.example.json`
- [x] Apply it with `python3 scripts/apply_final_metadata.py path/to/final_metadata.json --rebuild-report-pdf --rebuild-deck`
- [x] If tracked finalization edits were committed after that, rerun `python3 scripts/apply_final_metadata.py ... --rebuild-report-pdf --rebuild-deck` once so the supplementary-source commit line matches final `HEAD`
- [x] Run `python3 scripts/verify_applied_metadata.py path/to/final_metadata.json`
- [x] All member names + SIDs on title page
- [x] Follows template sections 1–5 + References + Contributions
- [x] Contributions section: explicit % per member, sums to 100, matches commit history
- [x] Every number traceable to experiment_log.md run ID
- [x] Paper-vs-ours reproduction table with honest discussion of gaps
- [x] ≥1 ablation table, ≥1 qualitative comparison figure, ≥1 custom-data figure,
      ≥1 failure-case figure
- [x] Limitations: when doesn't it work, why, what next (explicitly graded!)
- [x] No copied text from papers/repos; all methods described in our own words
- [x] All references cited (papers, repos, datasets) and pointed to from the text
- [x] Report is self-contained (graders may not open the supplementary)
- [x] Run `python3 scripts/check_report_readiness.py` for the tracked section/table/figure/run-ID audit
- [x] Run `python3 scripts/audit_final_placeholders.py` and resolve every final-facing hit

## Custom-scene checkpoint

- [x] Before any live Stage 6 resume, run `python3 scripts/probe_server_access.py`
- [ ] Optional clean-HEAD Stage 6 tooling regression: `bash scripts/run_h4_smoke_suite.sh`
- [x] Self-captured videos present under `../custom_capture/raw/`
- [x] Extract and filter custom frames: `217` candidate frames, `213` sharp frames kept
- [x] Run COLMAP gate: `213 / 213` registered images, ratio `1.0000`
- [x] Generate custom red-can pseudo labels: present on `206 / 213` frames
- [x] Compile local Windows CUDA extensions on RTX 5070 Ti:
      `simple-knn` and `diff-gaussian-rasterization`
- [x] Train self-captured custom scene for `10k` iterations at `-r 8`:
      train L1 `0.0269`, PSNR `28.05 dB`
- [x] Run custom red-can 3D object removal from the 10k checkpoint
- [x] Export custom figures under `figures/stage6_custom/`
- [x] Export custom supplementary media:
      `custom_scene_10k_3d_render_segmentation.mp4`,
      `custom_scene_10k_3d_removal.mp4`,
      `custom_scene_red_can_segmentation.mp4`, and
      `custom_scene_red_can_removal_2d_inpaint.mp4`
- [x] Keep report/slides wording honest: custom 10k training and 3D removal are complete,
      while removal artifacts are documented as a limitation

## Code zip contents

- [x] our scripts/ + configs/ + modified files (clearly marked vs upstream)
- [x] synced server helper scripts / tracked patches / handoff notes required for reproduction included (`scripts/server/`, `patches/gaussian-grouping/`, `codex_handoff/`)
- [x] README with reproduction steps (setup.md + run_baseline.md + run_improved.md)
- [x] `configs/environment.yml` + `configs/gpu_info.txt`
- [x] build the final code zip from the intended commit with `scripts/package_code_zip.sh`
- [x] Confirm `12_code.zip` contains `CODE_PACKAGE_METADATA.json` with the real group id and packaged source snapshot
- [x] run `python3 scripts/validate_submission.py submission/dist 12` before export
- [x] NO datasets, NO checkpoints, NO credentials in the packaged code archive

## Supplementary zip

- [x] segmentation / failure-case playback clips (compressed, ≤ a few hundred MB total)
- [x] downstream editing before/after videos
- [x] custom-scene 10k 3D render/segmentation and 3D removal videos from the real
      self-captured scene, plus backup 2D sanity-check clips
- [x] README.txt listing every file (start from `submission/README_sup_template.txt`)
- [x] Confirm packaged `README.txt` has the real group id / commit after `scripts/package_sup_zip.sh`
- [x] build the supplementary zip with `scripts/package_sup_zip.sh`

## Presentation (same day 14:00–16:00)

- [x] Slides exported as PDF + PPTX; standalone mp4 backups provided in `12_sup.zip`
- [ ] Optional live-presentation polish: embed selected mp4 backups into the PPTX if desired
- [x] Run `python3 scripts/check_slide_readiness.py` for the tracked slide/content/export audit
- [x] If title/footer metadata changed, rerun `bash scripts/rebuild_draft_deck.sh`
- [ ] Timed rehearsal done (≤15:00); Q&A answers rehearsed
- [ ] Laptop + adapter + USB backup

## Server hygiene (after submission)

- [x] Back up final checkpoints/eval JSONs (cluster does NOT keep user data) with `backup_final_artifacts.sh`
- [ ] Kill idle jobs; clean scratch
