# The football detectors on a clip-grouped split of `football_yolo`

Measured on 22 December 2026. This record replaces the validation figures that earlier versions of notebook 03 (and, for YOLO11m, notebook 00) showed for two detectors trained on `football_yolo`: YOLO11m 0.452 and RF-DETR base 0.455 mAP50-95. Neither model is the package's example detector (`detector_yolo11l.pt`), which this record does not score.

**The result in one sentence:** the new split shares no frame and no clip between its parts, but both models were trained on images of all 16 clips, so no figure below says how well they do on a match they have not seen.

## What was wrong with the old split

- **The 0.452 and 0.455 are scores on the old `valid` split** (193 images). `data.yaml` names `valid` as `test` too, and the separate `test` folder holds the same 193 images and labels, byte for byte. There was never a test score.
- **All 16 clips of `valid` are also in `train`,** and 12 of its 187 source frames are too, as other augmented copies.
- **`valid` chose the checkpoints.** Both models are the best epoch on `valid`, so even its images outside `train` are not untouched.

## The new split

`resplit` pools the 1,452 distinct images (1,259 of `train` and 193 of `valid`) and keeps each clip in one part:

```python
import tactifoot_vision as tv
from tactifoot_vision.data import source_clip

old = tv.load_dataset("data/datasets/football_yolo")
new = old.resplit(0.7, 0.15, 0.15, seed=0, group_by=source_clip)
new.to_yolo("data/datasets/football_yolo_by_clip")
print(new.split_leakage().summary())  # 0 shared frames, 0 shared clips
```

| Part | Images | Source frames | Clips | Images in the old `train` | Images not in it |
|---|---|---|---|---|---|
| train | 994 | 717 | 8 | 842 | 152 |
| valid | 227 | 80 | 4 | 201 | 26 |
| test | 231 | 77 | 4 | 216 | 15 |

- `source_clip` reads file names. Three of the eight "clips" in the new `train` are families of numbered images (584 images) whose names do not say which video they come from.
- The 458 images of the new `valid` and `test` are Roboflow copies of 157 source frames, mostly three per frame.
- **The split separates clips, not matches.** By their names, the eight clips of `valid` and `test` show Lech Poznań against four opponents, in four or five matches: the Kauno Žalgiris clips name the two teams in one order in `valid` (one clip) and in the other order in `test` (two clips). The Śląsk and Zagłębie matches (four of the eight clips) also have clips in the new `train`. The 584 numbered images of `train` name no match, so they may show any of them.
- `to_yolo` links to the old images, so the old folder has to stay where it is. The labels are the old ones. The export cut 32 of the 30,670 boxes at the image edge, by at most 8 px.

## Scores

mAP50-95, with mAP50 in brackets. The models are the ones trained on the old split; nothing was retrained. The second row repeats the first with today's library versions; the 0.001 between them was not looked into.

| Images scored | Images | Clips | YOLO11m | RF-DETR base |
|---|---|---|---|---|
| Old `valid`, as shown in notebook 03 | 193 | 16 | 0.452 (0.782) | 0.455 (0.833) |
| Old `valid`, measured again | 193 | 16 | 0.451 (0.782) | 0.454 (0.833) |
| New `valid` | 227 | 4 | 0.494 (0.802) | 0.495 (0.856) |
| New `valid`, without the old training images | 26 | 4 | 0.497 (0.823) | 0.504 (0.841) |
| New `test` | 231 | 4 | 0.492 (0.807) | 0.492 (0.856) |
| New `test`, without the old training images | 15 | 4 | 0.439 (0.767) | 0.437 (0.828) |
| New `valid` and `test` | 458 | 8 | 0.493 (0.804) | 0.493 (0.856) |
| New `valid` and `test`, only the old training images | 417 | 8 | 0.496 (0.803) | 0.495 (0.859) |
| New `valid` and `test`, without the old training images | 41 | 8 | 0.473 (0.807) | 0.474 (0.835) |

Per class, mAP50-95 on the new `valid` and `test` together:

| Images scored | Model | ball | goalkeeper | player | referee |
|---|---|---|---|---|---|
| All 458 | YOLO11m | 0.185 | 0.585 | 0.612 | 0.591 |
| | RF-DETR base | 0.241 | 0.544 | 0.608 | 0.578 |
| 41 without the old training images | YOLO11m | 0.249 | 0.580 | 0.559 | 0.502 |
| | RF-DETR base | 0.284 | 0.520 | 0.551 | 0.541 |

The 41 images hold 49 balls and 34 goalkeepers; the 15 of `test` among them hold 10 and 11.

## How to read them

- **The new scores are higher because they are mostly training scores,** and because the parts hold other clips. 417 of the 458 images were trained on. The rise from 0.45 to 0.49 is not an improvement.
- **The rows without training images are not clean either.** Their 41 images come from the old `valid`, which chose the checkpoints, and from clips the models were trained on. Eight of the 41 also have another copy of their source frame in the old `train`. Without those eight, mAP50-95 of either model changes by less than 0.001, and YOLO11m's mAP50 falls from 0.807 to 0.787. On the few images of one part the change is larger: RF-DETR base goes from 0.437 to 0.421 mAP50-95 on `test`.
- **Eight clips from four or five matches stand behind the largest row, four clips behind each part.** Over the eight clips, the score of one clip runs from 0.28 to 0.58 for YOLO11m and from 0.31 to 0.61 for RF-DETR base. A difference of a few hundredths between two rows means nothing.
- **On mAP50-95 the two models cannot be ranked.** They differ by at most 0.007 in every row. On mAP50, RF-DETR base is 0.02 to 0.06 ahead in every row, with the same reservations.

Retraining both models on the new `train` would give scores on clips they have not seen. It has not been done. By name, three of the four `test` clips (184 of its 231 images) come from matches with no named clip in the new `train`, so a score on them would say something about unseen matches. It would have these limits:

- there are three such clips, by name from two matches, and Lech Poznań plays in both;
- `valid`, which would choose the checkpoint, may share the Kauno Žalgiris match with `test`;
- the numbered images of `train` may show the same matches.

## How it was measured

`tv.evaluate` at its defaults (confidence 0.01), each model at its own input size, on one RTX 4070 Ti SUPER, at commit 0083e5f, with ultralytics 8.4.201, **rfdetr 1.3.0**, supervision 0.25.1 and torch 2.15.0.

| Model | Checkpoint, SHA-256 |
|---|---|
| YOLO11m | `7183d342353752a067035bcee46062fc50f81261258257296d7cbc0dd3a5baf7` |
| RF-DETR base | `2ea64decbf5bcc15318ea429874ba95c2e7c3738c5ab0e9adbb55a3daa5ce2a2` |

The dataset and the checkpoints are not published.
