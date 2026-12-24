# Presentation Outline — 15 min + 3 min Q&A (40 pts; 2026-06-21 14:00–16:00)

Rule of thumb: ~1 slide/min, video-heavy, numbers only where they land a point.

| # | Slide | Time | Content |
|---|-------|------|---------|
| 1 | Title + team | 0:30 | members, topic, one-line claim |
| 2 | Task & motivation | 1:30 | what 3DGS segmentation is; why it matters (editing/embodied AI); demo teaser GIF |
| 3 | Baseline pipeline | 2:00 | one diagram: SAM+DEVA masks → Identity Encoding → grouped Gaussians; say it in our own words |
| 4 | Reproduction results | 2:00 | T1 table: ours vs paper on figurines/ramen/teatime; honest deltas; mask render grid |
| 5 | Our enhancement | 2:00 | observed failure → cross-view object-ID aggregation (`union_all_views`); before/after mask close-ups |
| 6 | Ablation & numbers | 1:30 | T2/T3; highlight `0.110 -> 0.264` on the predeclared failure subset and show the teatime tradeoff honestly |
| 7 | Downstream apps | 2:00 | removal + inpainting before/after orbit videos; artifacts pointed out honestly |
| 8 | Custom scene | 2:00 | capture protocol photo → COLMAP → segmentation → removal; one failure shown |
| 9 | Failure cases & limits | 1:00 | 2–3 cases with causes |
| 10 | Conclusion + contributions | 0:30 | achievement list; member contribution slide |

Total ≈ 15:00. Buffer: slides 4/6 can each shed 30 s live.

## Logistics
- Pre-render all videos as mp4 (no live demos over SSH); local backup + USB.
- Each member presents the part they actually did (consistent with contribution table).
- One full timed rehearsal on 06-20.
