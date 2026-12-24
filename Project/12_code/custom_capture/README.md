# Self-Captured Custom Scene

The real capture videos used in the final report are:

```text
custom_capture/raw/custom_scene_1.mp4  # top view
custom_capture/raw/custom_scene_2.mp4  # high angle
custom_capture/raw/custom_scene_3.mp4  # low near-horizontal angle
```

Recommended capture:

- 90-150 seconds, 4K 30fps preferred.
- Fixed exposure and fixed focus.
- Tabletop scene with 4-6 matte, high-contrast objects.
- Include one red target object and one yellow/blue secondary object.
- Two slow orbits: low angle first, high angle second.
- Avoid transparent, glossy, reflective, or mostly black objects.

Current processed status:

- 217 extracted candidate frames at 3 fps
- 213 sharp frames kept
- 213 / 213 COLMAP registration at 1920x1080
- red-can pseudo masks present on 206 / 213 frames
- local RTX 5070 Ti route completed: 100-iter smoke plus 10k Gaussian Grouping training
- final 10k train PSNR: 28.05 dB
- custom red-can 3D removal completed, with visible local residual artifacts

To rerun the local processing from `Project/12_code`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_custom_scene_local.ps1
python scripts\audit_custom_scene_completion.py --project-root ..
```

Training/render/removal logs are under `custom_capture/logs/`; readiness and toolchain
reports are under `custom_capture/reports/`.
