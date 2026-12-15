# Before/after figures for the homography pull requests

Before is the harness row `B0`: the keypoint estimator of `master` in its best configuration. After is `P-final`: the line estimator of this branch with the weights trained through `tv.train` (sha256 `12f1cccc…`). Every number comes from saved outputs:

- the held-out session's runs and per-frame scores in `<storage>/runs/{B0,P-final}/` and `<storage>/scores/{B0,P-final}/` (commit `a6a0f1d`). Nothing was rescored, tuned or selected on held-out data.
- two new pipeline runs on the example video for figure 4, described there.

`<storage>` is `/mnt/storage/tactifoot_research/homography_bench`. The selection rules below come from the brief and were fixed before any picture was opened. `<storage>/pr_figures/picks.json` records every pick and every printed number.

```bash
nice -n 10 .venv/bin/python experiments/homography_joint/pr_figures.py              # all figures
nice -n 10 .venv/bin/python experiments/homography_joint/pr_figures.py frames limits  # some of them
```

The figure names are `frames`, `per-clip`, `stability`, `demo` and `limits`. Each figure needs only its saved outputs, so no GPU. The whole run takes about 1 minute.

Drawing conventions:

- The estimate's pitch markings are magenta in both columns: the SoccerNet line classes of `hbench.lines`, projected through the frame's `final` matrix.
- The truth is the human line annotation of the frame (GSR `lines`, SN-Calib labels): thin white polylines through the annotated points, with the points as dots. GSR's rebuilt camera is not drawn, because it is fitted to people's boxes and is not independent of the line labels.
- "Position error" is the protocol's per-frame error `e_f` on `feet`, in metres: GSR's people, `final` track.

## 1. `frames_heldout.jpg` (PR 1), 1804 × 2640, 471 KB

**Rule as applied.**

1. Take every GSR test frame with truth where neither row failed. A failed frame has no `e_f` and cannot be ranked: no matrix, a singular one, or a scored point beyond the horizon. That leaves 31,656 frames.
2. Sort the frames by B0 `e_f` − P-final `e_f`, ascending; ties go by clip, then frame.
3. Take the frames at the nearest ranks ⌈p/100 · N⌉ for p = 5, 25, 50, 75 and 95.

The five picks fell in five different clips, so the repeat rule never applied.

| percentile | rank | clip | frame (0-based; image = frame + 1) | before (m) | after (m) | before − after (m) |
|---|---|---|---|---|---|---|
| 5 | 1,583 | SNGS-195 | 114 | 0.24 | 0.34 | −0.105 |
| 25 | 7,914 | SNGS-199 | 733 | 0.20 | 0.22 | −0.019 |
| 50 | 15,828 | SNGS-125 | 519 | 0.36 | 0.34 | +0.023 |
| 75 | 23,742 | SNGS-116 | 612 | 0.55 | 0.46 | +0.088 |
| 95 | 30,074 | SNGS-134 | 275 | 0.91 | 0.40 | +0.510 |

Panels are 900 px wide. The JPEG quality is 56, the highest that fits 500 KB.

What the figure shows: on a typical frame both estimators lie on the lines. The difference lives in the tails (figures 2, 3 and 5).

## 2. `per_clip_heldout.png` (PR 1), 1600 × 720, 40 KB

There is one point per GSR test clip (49), on the `final` track, from `metrics.json` `per_clip`. x is before, y is after, with the diagonal.

- **AUC5:** after better on 46 clips, equal on 0, worse on 3. The 3 are SNGS-124, SNGS-188 and SNGS-194, as `HELDOUT.md` lists.
- **Jitter D1b p95 (log axes):** after better on 49 clips, equal on 0, worse on 0.
- "Equal" means |after − before| ≤ 0.0005, the printed precision.

The points are blue. The x-axis label (before) is grey and the y-axis label (after) is blue. The counts box sits in each panel's empty half so that it hides no point.

## 3. `stability_heldout.webp` (1280 × 360, 2.26 MB) and `stability_heldout.png` (1600 × 600, 117 KB) (PR 1)

**Rule.** Sort the 49 per-clip differences of jitter D1b p95 (B0 − P-final, `final` track), ascending with ties by clip name, and take the middle one (index 24). That is **SNGS-123**: B0 0.100 m, P-final 0.038 m, difference 0.062 m.

- **WebP:** frames 275–474 of 750, the 8 s around the clip's middle (frame 375). Before is on the left and after on the right, 640 × 360 each. The markings come from each row's `final` matrices.
  - **Done differently: 12.5 fps, not 25.** At 25 fps the file stayed above 2.5 MB down to quality 30, even with the grass blurred. The script keeps every second frame and shows it for 80 ms, so the real speed is preserved. The pick is the first setting that fits, in the order listed by `WEBP_TRIES` in the script: 12.5 fps, quality 40.
  - **The footage, not the markings, is blurred** with a Gaussian of 1 px. Grass texture costs most of the file.
- **PNG:** the per-frame quantity behind D1b over the whole clip. For each triple of frames (t − 1, t, t + 1) it is the length of the second difference of each D1 image point's pitch position, in metres per frame², averaged over the 15 points. This is `detail_final.npz` `d1b`, plotted against t in seconds on a log axis. D1b p95 itself is the 95th percentile over every point and triple; each row's value is in the legend. The 8 s of the animation are shaded.

## 4. `default_pipeline_demo.webp` (1280 × 360, 2.32 MB) and `default_pipeline_demo.jpg` (2408 × 904, 485 KB) (PR 2)

**The runs.** Both process the whole of `data/videos/broadcast_60s.mp4` (1,499 frames, 25 fps), the clip `examples/06_cli.sh` uses, through `tactifoot init` and `tactifoot run`. They share the detector (`models/detector_yolo11l.pt`, sha256 `05d706cf…`), ByteTrack with the run file's defaults, and `examples/06_cli.sh`'s render settings: `video_game` annotator, ball trail 1 s, radar on with 2 s tails, visible area and velocity arrows. Both also set `teams=null`, as that example does. Each is rendered by its own package's `render_video` with the minimap on, after the post-process.

- **Before:** the code of `master` at `9c9deee`, from a temporary detached worktree, removed afterwards.
  - The keypoint weights `models/pitch_yolo11m_pose.pt` (sha256 `5be9954a…`) with `keypoints.conf=0.1` and `keypoints.resize=square`, as `examples/06_cli.sh` at `9c9deee` sets them.
  - `homography={min_confidence: 0.3, ransac_threshold: 2.0, refine_with_lines: true, smoothing_window: 1}`.
  - `postprocess=[{type: smooth_homographies}]`, the whole-video smoothing that `master`'s run file documents ("first: lag-free homographies (homography smoothing_window: 1)").
- **After:** this worktree's package (`c2bff0c`) with `lines.weights=models/pitch_lines_r18s2w640_tvtrain.pt` (sha256 `12f1cccc…`, the `P-final` weights) and its defaults, plus `postprocess=[{type: smooth_homographies}]` (the RTS pass).
- **Done differently:**
  - Both runs used this worktree's venv (Python 3.13). The before run put `master`'s `src` first on `PYTHONPATH` instead of building a venv from `master`'s lock.
  - The two renderers are each branch's own and draw the pitch lines in different styles: solid white on `master`, dashed on this branch.

Commands (the script is `<storage>/pr_figures/demo/run_demo.sh`; GPU lock held while it ran, about 5 minutes):

```bash
git worktree add --detach <storage>/pr_figures/master-9c9deee 9c9deee
systemd-run --user --slice=x5.slice --nice=10 <storage>/pr_figures/demo/run_demo.sh
git worktree remove --force <storage>/pr_figures/master-9c9deee
```

**Rule as applied.**

- **WebP:** the same 8 s in both, frames 649–848 (25.96–33.92 s), around the video's middle (frame 749). The size rule was the same as in figure 3; it ended at 12.5 fps, quality 30. No blur here, because the rendered overlays carry text.
- **JPEG:** frames ⌊0.25 · 1499⌋ = 374 (15.0 s), ⌊0.5 · 1499⌋ = 749 (30.0 s) and ⌊0.75 · 1499⌋ = 1124 (45.0 s). Before is in the top row, after in the bottom row, each panel 800 × 450. JPEG quality 88.

## 5. `known_limits.jpg` (PR 2), 1804 × 1608, 449 KB

**(a) An opposite-side view with a wrong matrix: SN-Calib valid image 00209.**

- Before: no matrix.
- After: a matrix that reads the view as a main-side one, line accuracy@5 0.00.

**Done differently.** The rule says to use the first example the research documents name. The only named ones are the GSR valid clips of `VIEW_RULE.md` (SNGS-055: 2 frames, SNGS-089: 5). Neither shows the failure; both are artefacts of GSR's rebuilt camera.

| clip | frames the view rule flags | what is there | after `e_f` | before `e_f` |
|---|---|---|---|---|
| SNGS-055 | 21, 43 | Single flagged frames between main-view frames; the camera fit is near its 3 px residual limit (2.95, 1.86 px). | 3.8 and 3.9 m, on the lines | failed |
| SNGS-089 | 6–10 | The camera fit is exact (residual 0.0 px). Both estimators lie on the annotated lines (checked on frame 6). Their error falls steadily from frame 0 (P-final 13.8 m) to frame 15 (9.6 m) through main- and opposite-flagged frames alike, which points to a truth problem at the start of the clip. | 17.6 m (frame 6) | 19.3 m (frame 6) |

Pictures were opened while this was being checked: first SNGS-055 frame 21, under the rule as written, then SNGS-089 frame 6, under "the first flagged frame with a gross error (`e_f` > 10 m)".

So the closest mechanical rule from the brief was applied: the first example in dataset order that shows it.

- **The set:** SN-Calib valid. It is the set where ADR 0005 counts the 50 opposite views, and it is not held out.
- **The rule:** the first image in name order whose oracle fit to its human labels (the saved `J-oracle-lines` calib-valid run, `by_camera.camera`) is "opposite", where P-final returns a matrix whose own direction is not "opposite".
- `picks.json` (`gsr_frames_view_rule_names`) lists all seven GSR frames with both rows' errors.

**(b) A single image along the pitch with no matrix: SN-Calib test image 00032.**

- Before: no matrix.
- After: no matrix.

The research documents name no image. The rule: the first SN-Calib test image in name order where P-final's `final` matrix is missing and the oracle fit to its human labels gives an "along" view.

- **Computed here:** the oracle fit was run only on the P-final-less images it took to find one (6, in name order), and only to name the view. Nothing was scored. These calls are the one new computation on held-out data.

**(c) The GSR test frame at the 1st percentile of figure 1's ranking: SNGS-135 frame 437.**

- Nearest rank 317 of 31,656.
- Before 0.30 m, after 0.61 m (before − after −0.31 m).

JPEG quality 84.

## Checks

Every file was opened and looked at after its final render. Labels are legible, lines visible, no panel is empty, and all sizes are within the limits:

- JPEGs at most 500,000 bytes;
- PNGs at most 200 KB;
- WebPs at most 2,500,000 bytes.
