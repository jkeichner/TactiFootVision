# Opposite-side view flag: the rule and the bar, fixed before the head is trained

Written on 2026-11-16, before any view head was trained or scored. Nothing below changes after the first look at a valid number.

## Data and labels

- **Train: SN-Calib train**, with the view labels of pitch-keypoints 01's label rule (`<joint>/data/label_rule/calib_train_fits.csv`, column `view`). That gives 12,116 "main side", 2,020 "along the pitch" and 540 "opposite side" images. The 1,787 "unresolved" images stay out. Games come from the column `game`.
- **Valid: SN-Calib valid.** Each image's view comes from the oracle fit to its human line labels (`J-oracle-lines`, `by_camera.camera`, the same direction rule). That gives 2,147 main, 199 along and 49 opposite images. The 367 unsolved images stay out.
- **GSR valid** has 7 opposite frames by the same rule on its truth matrices, out of 43,500 frames in 2 clips (SNGS-055: 2, SNGS-089: 5). Too few to score; reported, not used.
- **Nothing from test or calib-test** is read.

## The head

- **Features.** The primary weights' frozen encoder (`package_runs/lines-r18s2w640/weights/final.pt`) on the network's own input (640 × 360). The `layer4` map is average-pooled to a 3 × 4 grid, which keeps where the stands, the boards and the far touchline sit. The `layer3` map is pooled globally. Together they give 6,400 numbers. The FPN and the heatmap head are not used, and nothing in the network is trained.
- **Classifier.** Multinomial logistic regression on the standardised features, three classes (main, along, opposite), class weights balanced.
  - The L2 strength C is picked from {0.001, 0.01, 0.1, 1} by out-of-fold log loss on train: 5 folds, grouped by game.
  - Refit on all of train with that C.
- **Threshold on P(opposite).** Taken from the out-of-fold train scores: the lowest threshold at which at most 1 % of main-side train images are flagged.
  - Caveat: the encoder was trained on the main and along images of train, but not on its opposite ones. So the train scores may be easier than valid's; valid is the honest check.

## The bar (SN-Calib valid, at that threshold)

- **Works:**
  - recall of opposite-side images ≥ 0.80;
  - **and** false alarms ≤ 2 % of main-side images.

  Both are point estimates. 95 % Wilson intervals are reported beside them, and with 49 opposite images the recall's interval is wide.
- **Along views** flagged as opposite are reported too, but are not part of the bar: a refused along view costs a matrix, a flagged main view costs most of them.
- **If it works:** the head is wired into the package, as the owner's item I describes.
- **If it does not:** the numbers go into ADR 0005's "knowingly unsolved" paragraph, with what would be needed.

## Correction, 2026-11-16 (the text above is unchanged)

The valid counts above (2,147 main, 199 along, 49 opposite) are wrong for this rule.

- **Where they came from.** `by_camera.py`, which counts only the images whose labels determine a homography (`lines.determined`).
- **What the head was scored on.** `view_head.py` scores every image whose oracle line fit gives a matrix, without that filter: 2,282 main, 200 along and 50 opposite (680 unsolved). Those are the counts in `results/view_head.json`, ADR 0005 and the report.
- **The difference.** It is that filter alone (recounted on 2026-11-16). The result does not change: 8 of 50 opposite images flagged.
