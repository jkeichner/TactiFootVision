# Review round 1 (electronics-4806180): protocol of the additional experiments

Written 2026-12-24, before any score of the new variants was computed on any split.

## Data

| Name | Clips | Role |
|---|---|---|
| development | SoccerNet-Tracking train, 57 clips, matches 4, 6, 9 | every choice is made here |
| held-out A | SoccerNet-Tracking test, 49 clips, matches 7, 8, 11 | scored before in the paper; new variants are scored once after the freeze |
| held-out B | SoccerNet game state reconstruction (GSR) valid, 58 clips, matches 2, 3, 5 | not used in the paper so far; scored once after the freeze |
| held-out C | SoccerNet-v3 test games (55), action images only, annotated boxes | other competitions; no tracks, so crop level only |
| detected | held-out A, YOLO11l detections (confidence 0.3) and ByteTrack of 2026-12-22 | the detector was trained without matches 2, 3, 5, 7, 8, 11 |

Held-out B: GSR valid was used elsewhere in TactiFootVision (track joining and roles). No configuration of the paper was chosen on it.
A and B use frames 1, 6, ..., 746, players and goalkeepers of the two teams, k-means (K = 2, n_init = 10, seed 0) and one label swap per clip.
In C, all action images of one match half are clustered together; halves with fewer than 40 boxes are left out. The unit of the bootstrap and of the tests is the match.

## Questions

1. Shirt segmentation (R1). Two shirt regions: `pose` (hull of shoulders and hips from ViTPose-B, dilated by 5% of the box width, inside the SAM2 mask) and `parse` (upper clothes and dress of SegFormer-B2 trained on ATR). Descriptors: mean Lab colour, 32-bin RGB histogram (raw and standardized), 8-bin histogram of Koshkina et al., CLIP + RGB, SigLIP + RGB. A region under 16 pixels or with a side under 4 pixels falls back to the center crop.
2. Black background in SAM2 crops (R1). Histogram with and without the black pixels, crossed with the embedding input: black fill, fill with the mean player color, no fill (same bounds).
3. Goalkeepers (R1). Accuracy on outfield players only, with k-means fitted on all players and fitted again without goalkeepers.
4. Why r = 0.2 (R2). Development only: r = 0.1, 0.15, 0.25 in addition to the published grid, for CLIP + RGB, SigLIP + RGB and the histogram; the share of player and shirt pixels in each crop; the same window moved vertically (centers at 0.2, 0.3, 0.4, 0.6 of the box height); the share of feature variance explained by the team.
5. SigLIP, CLIP and ResNet-18 without a histogram on held-out A and B (R2).
6. Detected boxes and tracks (R2). Boxes of the classes player and goalkeeper are clustered, false detections included. A detection is matched to the annotation with Hungarian matching at IoU >= 0.5. Reported: coverage, false detections, accuracy on matched team boxes, box accuracy after voting and averaging over the detected tracks, and the same quantity for annotated tracks.
7. More matches (R2): the frozen configurations on B and C.

## Selection on development

`shirt_color`: the colour descriptor (no embedding) on `pose` or `parse` with the highest mean crop-level accuracy. `shirt_embedding`: the same among CLIP + RGB and SigLIP + RGB. All variants are reported; only the selected ones enter the tests.

## Statistics

Mean per-clip difference, 95% percentile bootstrap (10,000 resamples of clips within match; matches in C), two-sided Wilcoxon signed-rank tests, Holm correction within each held-out set. The comparisons are listed in `frozen.json`, committed after development and before held-out scoring.

## Addendum, 2026-12-25: follow-up for the response letter

Written before the runs below. All scores above were already known, so everything here is exploratory: intervals are unadjusted and no configuration is chosen on it.

1. Why CLIP + RGB drops between r = 0.2 and r = 0.4 (development only, `width.py`, `width_score.py`). Three explanations, one intervention each, on the boxes usable at r = 0.2:
   - remaining background: `f{r}` keeps the window r and fills everything outside the SAM2 mask of the player with the mean color of the player pixels in the window. If background is the cause, accuracy at r = 0.3 and 0.4 returns to the level of r = 0.2.
   - width or height: `w{a}h{b}` changes one side of the window only.
   - visible detail: `l{r}` keeps the window r, downsampled to the pixel size of the r = 0.2 crop.
   Diagnostics on the plain grid: accuracy of a linear classifier with held-out tracks (is the team still in the features?), k-means started from the two team means and its inertia against the inertia of the chosen partition (is the team split the optimum of k-means?), and what the chosen partition agrees with.
2. Where the loss with detected boxes comes from (held-out A, `chain.py`). The same matched boxes are scored with annotated boxes and tracks, detected boxes averaged over annotated identities, detected boxes of the two teams averaged over ByteTrack tracks, and the full detector output.
3. Intervals for the four requested comparisons (`followup.py`): goalkeepers left out of the fit, background left out of the histogram, no histogram, detected boxes and tracks.
4. Real SAM2 mask for Figure 1 (SNMOT-146, frame 511, track 21) and times of pose, parsing and the torso pipeline on the six clips and with the rules of the timing table (`mask_timing.py`).
