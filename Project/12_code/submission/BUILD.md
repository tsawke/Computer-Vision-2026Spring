# Submission Build Notes

Current checked-in content sources:

- `submission/report_draft.md` — source draft for the final report PDF
- `submission/report_style.css` — local print stylesheet for the report PDF export
- `submission/slides_draft.md` — source draft for the final presentation deck

Current generated H5 report draft:

- `submission/dist/draftgroup_final.pdf`
- export helper: `scripts/export_report_pdf.sh`

Current generated H5 deck draft:

- `submission/dist/cs308_gaussian_grouping_deck_draft.pptx`
- `submission/dist/cs308_gaussian_grouping_deck_draft.pdf`
- build workspace: `outputs/manual-20260614-h5deck/presentations/h5-slides-draft/`
- QA artifacts: `preview/`, `layout/`, `qa/contact-sheet.png`, `qa/build-manifest.json`

Current draft packaging smoke-test outputs:

- `submission/dist/draftgroup_code.zip`
- `submission/dist/draftgroup_sup.zip`
- `outputs/manual-20260614-h5deck/sup_src/`
- smoke helpers: `scripts/smoke_test_h5_draft_readiness.sh`,
  `scripts/smoke_test_metadata_workspace_root.sh`,
  `scripts/smoke_test_final_assembly.sh`, `scripts/run_h5_smoke_suite.sh`

Current Stage 6 reality check:

- Real custom-scene capture assets are now present under `../custom_capture/raw/`.
  The current local result keeps `213` sharp frames from `217` candidates, registers
  `213 / 213` images in COLMAP, compiles the local CUDA extensions on an RTX 5070 Ti,
  trains the self-captured scene to `10k`, and provides custom 3D render/segmentation plus
  3D red-can removal media in `../12_sup/`.
- The local custom route uses PyTorch `2.10.0+cu128`, CUDA `12.8`, VS Build Tools 2022,
  and the tracked upstream compatibility patch
  `patches/gaussian-grouping/windows_torch210_cuda128_extension_compat.patch`.
- Before any live server Stage 6 resume, run `python3 scripts/probe_server_access.py`.
- For a clean-`HEAD` regression-only rerun of all tracked H4 tooling checks, run
  `bash scripts/run_h4_smoke_suite.sh`.
- If server access returns and a server rerun is desired, upload the filtered frames to
  `~/cs308/code/gaussian-grouping/data/custom_scene/input/` before running
  `python convert.py -s data/custom_scene` or
  `~/cs308/code/stage6_custom_scene_pipeline.sh`.
- For the current self-captured evidence gate, run
  `python scripts\audit_custom_scene_completion.py --project-root .. --json` and require
  `"ok": true` after packaging.

Use these helpers when the final report / media assets exist:

0. Draft report PDF export

Rebuild the current report PDF draft from the checked-in markdown + CSS:

```bash
bash scripts/export_report_pdf.sh \
  submission/report_draft.md \
  submission/dist/draftgroup_final.pdf
```

1. Draft slide PDF fallback

If the local office export path is unstable, rebuild the PDF companion from the validated
slide previews:

```bash
python3 scripts/export_slide_preview_pdf.py \
  outputs/manual-20260614-h5deck/presentations/h5-slides-draft/preview \
  submission/dist/cs308_gaussian_grouping_deck_draft.pdf
```

2. Code zip

```bash
bash scripts/package_code_zip.sh <groupid> submission/dist
```

The helper packages the current `12_code/` filesystem snapshot rather than relying on
`git archive`, because the course requires a code zip and does not require a git-based
submission package.

The packaged code zip now also includes a root-level provenance file:

```text
<groupid>_code/CODE_PACKAGE_METADATA.json
```

The validator checks that this metadata records:
- the requested `group_id`
- packaged provenance
- `source_mode = filesystem_snapshot`

3. Draft supplementary media refresh

If you want lightweight local mp4 backups built from the tracked qualitative PNGs before
packaging, run:

```bash
bash scripts/build_draft_sup_media.sh
```

This writes short draft playback clips into the ignored H5 supplementary source folder:

```bash
outputs/manual-20260614-h5deck/sup_src/
```

4. Supplementary zip

Prepare a source folder such as `submission/sup_src/` that already contains:
- `README.txt`
- compressed videos / images for segmentation, downstream editing, and any honest
  custom-scene or public fallback evidence

The current ignored draft supplementary source lives at:

```bash
outputs/manual-20260614-h5deck/sup_src/
```

Then run:

```bash
bash scripts/package_sup_zip.sh <groupid> submission/sup_src submission/dist
```

The packaging helper now stages the source folder and auto-stamps `README.txt` inside the
zip with:
- `Group ID: <groupid>`
- `Commit used for code package: <current provenance short id>`

5. Apply final metadata

When the real member roster / SIDs / contribution split are known, fill a copy of:

```bash
submission/final_metadata.example.json
```

Then apply it to the tracked drafts before the final export pass:

```bash
python3 scripts/apply_final_metadata.py path/to/final_metadata.json \
  --rebuild-report-pdf \
  --rebuild-deck
```

When `--workspace-root` is used for an isolated copy or git worktree, relative metadata
paths are resolved against that workspace root (matching the verifier behavior), so
`submission/final_metadata.example.json` refers to the selected workspace's copy rather
than the caller's current shell directory.

This updates the tracked `README.md`, `submission/report_draft.md`,
`submission/slides_draft.md`, the draft deck title slide source, `contribution_log.md`,
and the draft supplementary `README.txt` source. With the rebuild flags shown above, it
also refreshes:
- `submission/dist/draftgroup_final.pdf`
- `submission/dist/cs308_gaussian_grouping_deck_draft.pptx`
- `submission/dist/cs308_gaussian_grouping_deck_draft.pdf`

If you only need to refresh the deck exports later, the standalone helper is:

```bash
bash scripts/rebuild_draft_deck.sh
```

That rebuild now also refreshes:
- `submission/dist/artifact-build-manifest.json`

Because `scripts/package_code_zip.sh` packages `HEAD` only and
`scripts/verify_applied_metadata.py` checks the supplementary-source `README.txt`
commit line against the current `HEAD`, the safest final order is:
1. apply metadata
2. review the tracked edits
3. commit the tracked finalization edits
4. rerun `scripts/apply_final_metadata.py --rebuild-report-pdf --rebuild-deck`
5. run the metadata verifier
6. run the final assembly

6. Placeholder audit

Before the last export pass, scan the final-facing drafts for unresolved placeholders:

```bash
python3 scripts/audit_final_placeholders.py
```

Expected remaining hits before submission are the real manual blockers, such as team names,
SIDs, contribution percentages, any still-draft group id in packaged artifacts, or a deck
title slide that was not rebuilt after metadata changes.

7. Metadata consistency check

After applying real metadata, verify that the README/report/slides/deck source/
contribution log/supplementary README all agree:

```bash
python3 scripts/verify_applied_metadata.py path/to/final_metadata.json
```

The verifier also checks the rebuilt report PDF for the expected member names. The draft
deck PDF is currently image-backed, so its source slide checks remain authoritative.

8. Report structure / evidence audit

Before the last export pass, you can also run the tracked report-specific audit:

```bash
python3 scripts/check_report_readiness.py
```

This checks the checked-in report draft for:
- the required major sections
- the current baseline / enhancement / full-scene tables
- the custom-scene + qualitative figure anchors
- the key executed run IDs (`R002`-`R004`, `R008`-`R010`, `R012`)

It is intentionally complementary to `scripts/audit_final_placeholders.py`: this audit is
about report structure and evidence traceability, not unresolved names / group ids.

9. Current draft preflight

For the current checked-in `draftgroup` workspace, you can run a one-command H5 preflight:

```bash
python3 scripts/check_h5_draft_readiness.py
```

Because the code zip is built from `HEAD` only, this preflight is meant for a clean
checkpoint commit plus a freshly rebuilt `submission/dist/draftgroup_code.zip`, not for a
dirty tracked worktree mid-edit.

This combines:
- `scripts/check_report_readiness.py`
- `scripts/check_slide_readiness.py`
- `scripts/validate_submission.py submission/dist draftgroup`
- `scripts/audit_final_placeholders.py --json`

and passes only when:
- the report audit is green
- the slide audit is green
- the current `draftgroup` deliverables still validate
- the packaged code zip commit matches the current repo `HEAD`
- the only remaining placeholder findings are the expected external blockers
  (real member names/SIDs, contribution placeholders, and the draft group id)

10. Draft rebuild smoke test

For a stronger clean-`HEAD` proof that the checked-in current draft can regenerate its
own artifacts from source, run:

```bash
bash scripts/smoke_test_h5_draft_readiness.sh
```

This creates an isolated git worktree, copies in the ignored H5 deck/supplementary
workspace, rebuilds:
- `submission/dist/draftgroup_final.pdf`
- `submission/dist/cs308_gaussian_grouping_deck_draft.{pptx,pdf}`
- `submission/dist/artifact-build-manifest.json`
- `submission/dist/draftgroup_sup.zip`
- `submission/dist/draftgroup_code.zip`

and then runs `python3 scripts/check_h5_draft_readiness.py` inside that isolated
workspace.

11. Slide structure / export audit

Before the last export pass, you can also run the tracked slide-specific audit:

```bash
python3 scripts/check_slide_readiness.py
```

This checks:
- the 10-slide checked-in speaker-note draft structure
- the current baseline / H3 / downstream / custom-scene content anchors
- the executed run-ID coverage (`R002`-`R004`, `R008`-`R010`, `R012`) in the slide draft
- the exported deck manifest's slide/preview/layout counts
- the fallback deck PDF page count (`10`)

Like the report audit, this complements rather than replaces placeholder/metadata checks.

12. Workspace-root smoke test

For a faster regression check that specifically targets relative metadata-path resolution
under `--workspace-root`, run:

```bash
bash scripts/smoke_test_metadata_workspace_root.sh
```

This creates an isolated copied workspace, changes only the copied sample metadata group
id to `relgroup99`, rebuilds the copied report PDF, and verifies that the apply/verify
tools both resolve `submission/final_metadata.example.json` against the selected workspace
instead of the caller's shell cwd.

12. Final validation

After placing `groupid_final.pdf` into `submission/dist/`, run:

```bash
python3 scripts/validate_submission.py submission/dist <groupid>
```

The validator now also:
- rejects unreadable/corrupted zip archives without crashing
- checks that the packaged supplementary `README.txt` matches the requested group id
- checks that the packaged supplementary `README.txt` contains a concrete packaged commit

13. One-shot final assembly

When the real member names / SIDs / contribution split have been filled and the audit is
expected to pass, you can assemble the Blackboard-named deliverables in one command:

```bash
bash scripts/assemble_blackboard_deliverables.sh \
  --metadata-json path/to/final_metadata.json \
  <groupid>
```

By default this will:
- run `scripts/check_report_readiness.py`
- run `scripts/check_slide_readiness.py`
- copy the chosen report PDF to `submission/dist/<groupid>_final.pdf`
- rebuild `submission/dist/<groupid>_sup.zip`
- rebuild `submission/dist/<groupid>_code.zip`
- run `scripts/audit_final_placeholders.py`
- run `scripts/validate_submission.py`
- write `submission/dist/<groupid>_deliverables_manifest.json`

For draft smoke tests only, the audit can be bypassed explicitly:

```bash
bash scripts/assemble_blackboard_deliverables.sh \
  --skip-audit \
  --metadata-json path/to/final_metadata.json \
  <groupid> \
  submission/dist/draftgroup_final.pdf \
  outputs/manual-20260614-h5deck/sup_src \
  /tmp/cs308_final_assemble
```

The option order is flexible, so `--skip-audit` and `--metadata-json` can be passed in
either order.

14. Strict smoke test

From a clean tracked `HEAD`, you can rehearse the full sample-metadata finalization path:

```bash
bash scripts/smoke_test_final_assembly.sh
```

This creates an isolated git worktree from `HEAD`, applies the sample metadata, commits
the tracked finalization edits on a temp branch, reruns metadata application so the
supplementary-source commit line matches the temp `HEAD`, then runs strict assembly and
final validation for sample group id `group42`.

15. Combined H5 smoke suite

To run both tracked H5 smoke/regression checks from one command on a clean tracked `HEAD`:

```bash
bash scripts/run_h5_smoke_suite.sh
```

This runs:
1. `scripts/smoke_test_metadata_workspace_root.sh`
2. `scripts/smoke_test_final_assembly.sh`

16. Server backup

Before cleanup, mirror the current logs / JSONs / selected outputs:

```bash
# copy to ~/cs308/code/ first if needed
bash ~/cs308/code/backup_final_artifacts.sh --dry-run
bash ~/cs308/code/backup_final_artifacts.sh --include-checkpoints
```

The validation script is intentionally strict about file names so Blackboard-ready
deliverables are checked with the same names used in the checklist.

Current status note: the group-12 deliverables should be rebuilt after every report,
slide, code, or supplementary-media change. The current content sources include the
custom-scene capture/COLMAP/pseudo-label figures and supplementary custom media. Before
submission, regenerate `submission/dist/12_final.pdf`, `submission/dist/12_sup.zip`,
`submission/dist/12_code.zip`, copy them to the `Project/` root, and rerun
`scripts/validate_submission.py` plus `scripts/audit_custom_scene_completion.py`.
