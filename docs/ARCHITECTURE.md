# TactiFoot Vision architecture

`tactifoot_vision` is an importable Python package (think `cv2` or
`supervision`): one short import, discoverable submodules, and the same
interface across interchangeable backends.

```python
import tactifoot_vision as tv
```

## Two modes, one core

The package has two independent front-ends
([ADR 0001](adr/0001-notebook-and-cli-are-independent-front-ends.md)):

* **Notebook mode**: plain Python imports. No run file and no config object
  sit between the user and the classes.
* **CLI mode**: the `tactifoot` command. `cli.py` and `run_file.py` only
  translate text into calls of the same functions and classes.

Steps that need the whole video are post-processes on a saved
`PipelineResult`, not a second pass inside `Pipeline.run`
([ADR 0002](adr/0002-whole-video-steps-are-post-processes-on-a-saved-result.md)).
`Pipeline.run` makes one pass over the frames and ends with the steps that
need data only that pass has (the team vote over the sampled crops).

Only the constructors, functions and `TrainConfig` hold default values and
validate values. The CLI declares no defaults (`argparse.SUPPRESS`; a missing
option is not passed), `tactifoot train` generates its flags from
`TrainConfig.model_fields`, the `run` flags come from the signatures of
`Pipeline.run` and `PipelineResult.export`, and run file keys are checked
against the target signatures. A new field, parameter or changed default
reaches both modes without editing `cli.py` or `run_file.py`.

## Functional areas → modules

| Area | Module | Main entry points |
|---|---|---|
| Data preparation | `tv.data` | `load_dataset`, `load_pitch_lines`, `Dataset` (`from_clips`, `subset`, `resplit`, `merge`, `with_split`, `summary`, `split_leakage` → `SplitLeakage`, `to_yolo`, `to_coco`), `source_frame`, `source_clip`, `load_labelled_clip` / `synthetic_pitch_clip` → `LabelledClip` (`UNKNOWN_TEAM`), `broadcast_homographies`, `VideoReader`, `extract_frames`, `load_statsbomb`, `download_demo` → `DemoData` |
| Data augmentation | `tv.augment` | `Compose`, `OneOf`, geometric and photometric transforms, `augment_dataset` |
| Model training | `tv.models` (+ `tv.train`) | `load_model`, `train`, `Model.train`, `TrainConfig`, `TrainResult` |
| Model inference | `tv.models`, `tv.tracking`, `tv.teams`, `tv.pitch`, `tv.pipeline` | `Model.predict`, `create_tracker`, `TeamClassifier`, `HomographyEstimator`, `Pipeline.run` → `PipelineResult` |
| Evaluation | `tv.evaluation` (+ `Model.evaluate`) | `evaluate`, `evaluate_detector`, `evaluate_lines`, `evaluate_tracking`, `evaluate_tracking_clips` → `TrackingMetrics`, `evaluate_homography` / `evaluate_homography_clips` → `HomographyMetrics`, `evaluate_teams` / `evaluate_teams_clips` → `TeamMetrics`, `compare_with_statsbomb`, `save_statsbomb_comparison`, `evaluate_probabilities`, `compare_probabilities` |
| Match analysis | `tv.analysis` | `attack_direction`, `ball_carriers`, `possession`, `passes`, `pass_counts`, `carrier_table`, `velocities`, `space_control` → `SpaceControl`, `shot_geometry` |
| Results visualisation | `tv.viz` | `FrameAnnotator`, `PitchRadar`, `warp_to_pitch`, `pitch_to_birds_eye`, `render_video`, `draw_annotations`, `show`, plotting helpers |
| CLI mode | `tv.run_file`, `tactifoot` | `run_file.load` → `RunFile` (`sections`, `run`, `build_pipeline`, `render_video`); `tactifoot init/run/train/evaluate/compare-statsbomb/info` |

Swappable component families sit behind one abstract base class and a
name registry (`tactifoot_vision/registry.py`):

| Family | Base class | Registry | Backends |
|---|---|---|---|
| Models | `models.base.Model` | `MODELS` | `yolo` (detection), `rfdetr` (detection), `lines` (pitch line points) |
| Trackers | `tracking.base.Tracker` | `TRACKERS` | `bytetrack`, `sam2` |
| Team embedders | `teams.embedders.Embedder` | `EMBEDDERS` | `resnet`, `siglip` |

Adding a backend = subclass + `@REGISTRY.register("name")`; nothing else changes.
Every fixed vocabulary of the package (roles, `sv.Detections.data` keys,
splits, modes, built-in registry names, run file sections, pitch markings, the line
label rule, views and backbones) is a `StrEnum` in
`tv.enums`, taken as a member or its plain string and written as the string
([ADR 0004](adr/0004-fixed-vocabularies-are-str-enums.md)); a built-in
backend needs a member of its name enum, which a test keeps equal to the registry.
User code imports the members from there, as the notebooks, examples and
README do: `from tactifoot_vision.enums import ModelType, Split, TrackerType`.

## Layout

```
src/tactifoot_vision/
  __init__.py         lazy submodules + flat shortcuts (tv.load_dataset, tv.train, tv.Pipeline, ...)
  registry.py         Registry[T]
  enums.py            StrEnum vocabularies (Role, DetectionKey, Split, modes, registry names)
  utils.py            setup_logging, resolve_device, autocast_dtype, require_extra, ensure_dir, cache_dir, next_run_dir
  run_file.py         run files: load (+ overrides, key checks), RunFile.run / build_pipeline / render_video; presets / preset
  run_files/          the shipped presets (default.yaml, rfdetr_sam2.yaml)
  cli.py              `tactifoot` command (init / run / train / evaluate /
                      compare-statsbomb / info)
  data/               annotations.py (Task, Annotations), dataset.py (Sample, Dataset),
                      split_leakage.py (SplitLeakage, source_frame, source_clip),
                      yolo.py, coco.py (format IO), labelled_clip.py (LabelledClip,
                      load_labelled_clip), soccernet.py, synthetic.py
                      (synthetic_pitch_clip, broadcast_homographies), video.py,
                      statsbomb.py, demo.py
                      (download_demo: one SoccerTrack v2 match, laid out for the readers),
                      pitch_lines.py (load_pitch_lines, render_line_targets; the label
                      rule pitch_lines_v2.csv)
  augment/            base.py (Transform, Compose, OneOf), geometric.py, photometric.py,
                      dataset.py (augment_dataset)
  models/             base.py (Model, TrainConfig, TrainResult, MODELS, load_model, train),
                      ultralytics.py (YOLODetector), rfdetr.py (RFDETRDetector),
                      lines.py (PitchLineModel) with _line_net.py (its torch code)
  evaluation/         detection.py, tracking.py, hota.py (TrackEval),
                      homography.py, lines.py (evaluate_lines), statsbomb.py,
                      probability.py (xG metrics, group bootstrap),
                      __init__ (evaluate dispatcher)
  pitch/              pitch.py (SoccerPitch, pitch_markings), markings.py (the 20 markings'
                      geometry), fit.py (the homography fit: LinePoints, FitConfig, solve)
                      with _fit_kernels.py (its arithmetic, compiled by numba),
                      homography.py (HomographyEstimator, HomographyFit), temporal.py (FilterConfig,
                      HomographyFilter: the Kalman filter and its RTS pass),
                      undistortion.py (FisheyeUndistortion), projection.py (project_points)
  tracking/           base.py (Tracker, TRACKERS), bytetrack.py, sam2.py
  teams/              crops.py, embedders.py, classifier.py
  pipeline/           pipeline.py (Pipeline), result.py (FrameResult, PipelineResult),
                      postprocess.py (POSTPROCESSES, reproject, remap_track_ids),
                      ball.py (track_ball), tracks.py (join_tracks), roles.py (assign_roles),
                      homographies.py (smooth_homographies)
  analysis/           direction.py (attack_direction), carriers.py (ball_carriers,
                      possession, passes, pass_counts, carrier_table),
                      velocity.py (velocities), space.py (space_control),
                      shots.py (shot_geometry)
  viz/                annotate.py, radar.py, birds_eye.py, video.py, plots.py,
                      subpixel.py (fixed-point coordinates for cv2 drawing),
                      trail.py (fading trails from history: ball trail, radar tails)
tests/                pytest; model/GPU tests are marked `model` and skipped by default
notebooks/            executed notebooks: overview + one per functional area
  build/              their generator (one module per notebook, build.py entry point)
examples/             one script per functional area
```

## Conventions

* **Images** are `np.ndarray` `uint8` BGR `H×W×3` (OpenCV convention) everywhere;
  `warp_to_pitch` adds an alpha channel (BGRA) for what the frame does not show.
  Convert to RGB only at the matplotlib boundary (`viz.show`).
* **Boxes** are `xyxy` float pixels. **Detections** are `sv.Detections`;
  every producer fills `data["class_name"]` so consumers never rely on class-id maps.
* **Line points** from the `lines` model are `LinePoints` (`marking (N,)`,
  `xy (N,2)` frame pixels, `prob (N,)`); dataset line labels are
  `Annotations.lines` (marking name -> `(P,2)` pixel points).
* **Pitch coordinates** start in a corner, with `x` along the length and `y`
  across. The default pitch is 105×68 m; `SoccerPitch(120, 80)` gives StatsBomb units.
* **Heavy imports** (`torch`, `ultralytics`, `rfdetr`, `transformers`, `umap`,
  `numba`, `matplotlib`) happen inside functions/methods, never at module top level of a
  subpackage `__init__`. Importing `tactifoot_vision.models` must not import
  ultralytics or rfdetr.
* **Logging** goes through `logging.getLogger(__name__)`, never `print`. Users
  opt in with `tv.setup_logging("INFO")`.
* **Errors** are `ValueError` / `FileNotFoundError` / `RuntimeError` with a
  message that says what to change. Don't swallow exceptions or return `None`
  for failures the caller cannot see.
* **Outputs** go to an explicit path argument, and the function returns the path it wrote.
* **Style** is Python ≥ 3.12 (`X | None`, `list[int]`, PEP 695 generics), no
  `from __future__ import annotations`, clean `ruff check` + `ruff format`,
  docstrings on public API, comments only where the *why* is not obvious.
* **Tests** run on synthetic data by default. Anything needing real weights,
  downloads or a GPU gets `@pytest.mark.model`.

## Contracts (read the code, it is the spec)

* `data/annotations.py`: `Task`, `Annotations` (pixel boxes, class ids; `lines`, `weight`, `view` for `Task.LINES`)
* `data/dataset.py`: `Sample`, `Dataset` (splits `train`/`valid`/`test`)
* `data/labelled_clip.py`: `Truth`, `LabelledFrame`, `LabelledClip`, `load_labelled_clip`
* `models/base.py`: `Model`, `TrainConfig`, `TrainResult`, `MODELS`, `load_model`, `train`
* `tracking/base.py`: `Tracker`, `TRACKERS`, `create_tracker`
* `pitch/`: `SoccerPitch` (32 landmark vertices), `pitch_markings`, `MARKINGS`, `LinePoints`, `FitConfig`, `FilterConfig`, `HomographyFilter`, `HomographyEstimator`, `HomographyFit`, `FisheyeUndistortion`,
  `visible_area(homography, frame_size)` (the frame outline on the pitch, `None`
  without a homography or when part of the frame lies beyond the horizon;
  freeze frames and the radar use it)
* `pipeline/result.py`: `FrameResult`, `PipelineResult` (tables, freeze frames, frame windows, save/load)
* `pipeline/postprocess.py`: `POSTPROCESSES`, `AppliedPostProcess`, `reproject`, `remap_track_ids`, `metres_per_unit`
* `pipeline/ball.py`: `track_ball`
* `pipeline/tracks.py`: `join_tracks`
* `pipeline/roles.py`: `assign_roles`
* `analysis/direction.py`: `attack_direction`
* `analysis/carriers.py`: `ball_carriers`, `possession`, `passes`, `pass_counts`, `carrier_table`
* `analysis/velocity.py`: `velocities`
* `analysis/space.py`: `SpaceControl`, `space_control`
* `analysis/shots.py`: `shot_geometry`

## Module specifications

### Data preparation (`tv.data`)

* `load_dataset(path)` / `Dataset.load`: YOLO `data.yaml` or a Roboflow/RF-DETR
  COCO folder, detection only (a pose dataset, `kpt_shape` or COCO keypoints,
  is refused).
* YOLO IO follows Ultralytics path rules (`path:` root, `../` prefixes of
  Roboflow exports, `images/` ↔ `labels/`); detection labels given as polygons
  become their bounding boxes. Writing clips boxes to the image.
* COCO IO writes category ids `0..C-1` in class order with a non-`"none"`
  supercategory (RF-DETR drops `"none"` categories from its class names);
  image and annotation ids start at 1 (pycocotools treats id 0 as "no match").
* Exports link images (`symlink` default, `hardlink`, `copy`) and write labels
  fresh, so subsets, merges and augmented datasets export the same way.
  Images sharing a stem inside a split get a numeric suffix (labels are keyed
  by stem).
* Writers never touch the source: they refuse an output folder that contains
  source images or lies inside a source image folder, and only clear folders
  they created earlier (marked with `.tactifoot-export`). Every argument (the
  link mode, the source images' existence) is checked before anything is deleted.
* The marker records the folders an export manages and every file it writes,
  and a re-export deletes exactly those: the previous export's split folders
  (a split the new export drops disappears with them, so it is not loaded
  back) and files such as `data.yaml` (switching between YOLO and COCO leaves
  no trace of the old format). A recorded folder holding any file the marker
  does not list (augmented images, a user's notes), and a file the new export
  would write that exists without being listed (a user's `data.yaml`, or a
  symlink, at the root of a COCO export), are refused with the file's name
  before anything changes, so re-exporting into the same folder works for
  every link mode and loses nothing else. A marker entry that does not
  resolve inside the export folder (an absolute path, `..`, a symlinked
  folder) is refused, so a corrupt marker deletes nothing.
* `Dataset.from_clips(clips, train, valid, test, seed, task="detect")` builds a
  detection dataset from one or more labelled clips with box truth, or with
  `task="lines"` a pitch-line dataset (`Task.LINES`) from clips with
  calibration truth (synthetic, SoccerNet GSR). The fractions
  count clips and round as in `resplit`, so every frame of a clip lands in
  the clip's split. Each labelled frame is a sample whose image is that
  frame's file of the clip's image sequence, referenced in place; the
  sequence must hold one image per frame, numbered without a gap, its
  lowest-numbered image being frame 0 as `VideoReader` reads it, so a
  missing or extra image cannot move the labels onto other frames. That
  first number must be 0 to 4, the numbers OpenCV looks for; SoccerNet
  folders start at 1 (image `n` is frame `n - 1`). No clip at all is
  refused; a clip without a labelled frame warns and still takes a clip's
  share of its split. For `task="detect"`, a frame without a box is left out,
  boxes are clipped to the image, and classes are `player`, `goalkeeper`,
  `referee`, `ball`. A clip without the task's truth or with another detection
  class, one read from a video file and the same clip given twice (paths
  resolved) are refused. Only `to_yolo` / `to_coco` with `link="copy"` copy
  frames.
  For `task="lines"`, each calibrated frame's visible pitch markings (the 20
  `PitchMarking` segments and arcs) are projected through the inverse of its
  homography (in default 105 × 68 m pitch units), clipped to the visible side
  of the horizon and to the frame, with `weight=1.0` and `view="main"`.
  Uncalibrated frames and frames showing no marking are left out; a clip
  without calibration truth is refused, naming it.
* `Dataset.with_split(split, samples)` returns a copy with one split replaced.
  `merge` needs the same task and classes.
* `VideoReader(path)` (a video file, or an OpenCV image-sequence pattern
  such as `img1/%06d.jpg` whose first image is frame 0; `FileNotFoundError`
  when no file or image matches): `fps`, `width`, `height`, `frame_count`, `duration`,
  `frames(start=0, end=None, stride=1)` → `(index, frame)` pairs, `read(index)`.
  `frames` checks the range when called (`start >= 0`, `end >= start`,
  `stride >= 1`); `read` refuses negative indices.
* `extract_frames(video, out_dir, start=0, end=None, stride=25)` → image paths, named `<video stem>_<index>` (an image sequence: after its folder).
  Frame ranges use `start`, `end` (exclusive, `None` = to the end) and
  `stride` everywhere: `VideoReader.frames`, `extract_frames`, `Pipeline.run`.
* `Dataset.resplit(train, valid, test)` rounds the split boundaries
  cumulatively and gives the remainder to the last non-zero split, so a zero
  fraction stays empty. `subset` takes integer counts (NumPy integers too) or
  fractions in `[0, 1]`.
* `Dataset.resplit(..., group_by=key)` keeps all images with the same key in
  one split; the fractions still count images and hold within the largest group's size
  (with few groups a split can stay empty).
  Two keys are ready made: `source_frame` (a frame and its Roboflow
  `.rf.<hash>` copies) and `source_clip` (the frame's name without its number).
  They read file names, so a clip whose images are named otherwise needs its
  own key function, images numbered anew in every split (`train/images/1.jpg`,
  `valid/images/1.jpg`) look shared, and their `augment_dataset` copies are not
  recognised (resplit before augmenting).
* `Dataset.split_leakage()` → `SplitLeakage`: `frames` and `clips` map each
  split pair to the shared ones, `summary()` counts them with an example.
  Loading a YOLO or COCO dataset, or resplitting any, whose test split shares source frames with
  another split logs a warning, as does a YOLO `data.yaml` that names the same
  images for two splits (the second is skipped).
* The YOLO and COCO readers refuse class ids outside the dataset's classes,
  naming the label or annotation file (and the label line). A YOLO label row
  that is neither a box nor a polygon (an odd number of values) fails with
  its file and line.
* `load_labelled_clip(path)` → `LabelledClip`: a continuous clip with
  per-frame truth, read from a folder whose layout it detects. A `Dataset`
  holds independent images; a labelled clip keeps its frames in order.
  `clip.frames` (also `iter(clip)`) is a tuple with one `LabelledFrame` per
  frame of the clip, unlabelled frames included; `clip.frame(index)` reads
  one. A clip is frozen.
  A `LabelledFrame` is shaped like a `FrameResult`: `index` is the
  `FrameResult.index` of that frame when the pipeline runs on the clip,
  `detections` holds the people and `ball` the ball (`sv.Detections` with
  `xyxy` pixels, the source's `tracker_id` and `data["class_name"]` in the
  package vocabulary: `player`, `goalkeeper`, `referee`, `ball`), and
  `homography` the frame → pitch calibration when known. A source with
  pitch positions puts them in `detections.data["pitch_xy"]` (NaN where
  unknown), in `SoccerPitch` units like `FrameResult`'s, and a source with
  teams puts them in `detections.data["team_id"]` (`NO_TEAM` for people
  without a team), like `FrameResult`'s, and `tv.data.UNKNOWN_TEAM` (-2) for
  people whose team the source does not know; truth `NO_TEAM` never means
  unknown. SoccerNet's team labels `left` and `right` (the team on that
  side of the main camera's picture) are teams 0 and 1. `clip.truth` is the
  set of `Truth` kinds the source provides (`identities`, `boxes`, `ball`,
  `pitch_positions`, `calibration`, `teams`), so a consumer can refuse a clip
  that lacks one. The clip also carries `name`, `fps`, `width`, `height` and
  `video_path`, which the frames are read from in place: readers never copy
  or re-encode a frame. A folder in no known layout, or missing a file of
  its layout, is a `ValueError` naming the path and the expected layout.
  * SoccerNet Tracking (`gt/gt.txt`, `gameinfo.ini`, `seqinfo.ini`): MOT
    boxes with track ids, classes from the `gameinfo.ini` tracklet labels
    (`other` tracklets are left out). MOT frame `n` is `img1/<n:06d>.jpg`,
    frame index `n - 1`; `video_path` is the OpenCV image-sequence pattern
    `img1/%06d.jpg`, which `VideoReader` and `Pipeline.run` read. Teams
    from the tracklet labels (`player team left;7`); a player or
    goalkeeper label without one is `UNKNOWN_TEAM`. Truth: identities,
    boxes, ball, and teams when some label names one.
  * SoccerNet GSR (`Labels-GameState.json`, v1.3): image `<n:06d>.jpg` of
    `info.im_dir` is frame `n - 1`; an image with `is_labeled` false keeps
    an empty, uncalibrated frame. Boxes from `bbox_image`, classes from
    `attributes.role` (`other` left out), teams from `attributes.team` (null
    is `UNKNOWN_TEAM` for players and goalkeepers), jersey numbers in
    `data["jersey"]` (`""` when null), pitch positions from the
    `bbox_pitch` bottom middle. GSR pitch coordinates are centre-origin
    metres, shifted by half the pitch into `SoccerPitch` coordinates. A camera
    annotation becomes the frame's homography: the pinhole part of the
    SoccerNet camera (distortion left out), inverted and shifted likewise.
    Truth: identities, boxes, ball, and pitch positions, teams and
    calibration when some person or frame has them.
* `synthetic_pitch_clip(path, homographies, frame_size=(1280, 720), *,
  pitch=None, fps=25, line_width=0.12, noise=0, occluders=0, seed=0)` → `LabelledClip`:
  renders `pitch_markings(pitch)` on striped grass through one frame → pitch
  homography per frame (repeat one for a static camera, vary it for a pan),
  writes the MPEG-4 video to `path` and returns a clip whose only truth is
  that exact calibration. Beyond the grass margin and the horizon the frame
  is a flat stand colour. `line_width` is in metres; `noise` (Gaussian, grey
  levels) and `occluders` (player-sized boxes per frame) are drawn from
  `seed`, so the same arguments give the same video. Frame sizes must be even.
  A `path` that is an image-sequence pattern (`views/%06d.png`) writes image
  `n` for frame `n` instead of a video and names the clip after the folder,
  so `Dataset.from_clips` can reference its frames; images of the pattern
  numbered beyond the new frames are refused.
* `broadcast_homographies(count, frame_size=(1280, 720), *, seed=0)` → frame →
  pitch homographies of random views of a broadcast camera: 10-35 m behind
  the touchline `y = 68` (bottom of the frame), 15-30 m up, near the halfway
  line, panned and tilted to a point of the pitch, 15-60° horizontal field
  of view, roll within 2°. The frame centre always shows the pitch (the
  renderer's precondition), and so does the middle column a quarter of the
  way down, so far-side views zoom in instead of showing stands. Seeded.
  Rendered with `synthetic_pitch_clip` and turned into a dataset with
  `from_clips(task="lines")`, they give pitch line training data without
  private footage.
* `load_statsbomb(path)` → DataFrame of StatsBomb 360 freeze-frame objects merged with event timing.
* `load_pitch_lines(calibration=None, gamestate=None, *, splits=("train", "valid"), rule="soccernet-v2", interpolated_weight=0.5)`
  → a `Task.LINES` dataset (no objects): each sample's `Annotations.lines`
  maps a `PitchMarking` name to `(P, 2)` pixel points along its visible
  part (goal posts, crossbars and "Line unknown" left out), with `weight`
  and `view`. SoccerNet Camera Calibration (`<split>/<n>.jpg` + `.json`)
  and Game State Reconstruction (`<split>/SNGS-*/Labels-GameState.json`,
  the frames on disk; GSR interpolates its lines between key frames, so the
  others weigh `interpolated_weight`). The rule `soccernet-v2` keeps the
  8,316 Calibration train images of the line network's training set
  (`pitch_lines_v2.csv`: 7,585 main-side, 731 along the pitch, in their
  order); `none` keeps all. `render_line_targets(lines, out_size, stride)`
  draws the training heatmaps. A lines dataset has no YOLO or COCO layout
  and no `augment` transforms (the backend augments itself); `summary()`
  counts the images showing each marking.

### Data augmentation (`tv.augment`)

* `Transform(p=1.0)`: `__call__(image, annotations, rng=None) -> (image, annotations)`;
  applies itself with probability `p`. Subclasses implement `apply`.
* `Compose(transforms)`, `OneOf(transforms)`.
* Geometric (move boxes with the pixels): `HorizontalFlip`, `RandomAffine`
  (rotation, scale, translation; boxes from transformed corners, clipped;
  objects with too little area left are dropped).
* Photometric (pixels only): `ColorJitter`, `GaussianBlur`, `MotionBlur`,
  `GaussianNoise`, `JpegCompression`.
* `augment_dataset(dataset, transform, out_dir, copies=1, splits=("train",), seed=0)`
  → new `Dataset` with originals plus `copies` augmented variants per image
  written to `out_dir`; other splits untouched (never augment validation data).
  `out_dir` must not be a `to_yolo` / `to_coco` export folder, which a later
  export would clear. It never overwrites: earlier augmented datasets and their
  exports still read their images, so an image the call would write must not
  exist yet (checked for every image before the first is written; use a new
  folder per call).

### Training and inference behind one interface (`tv.models`)

* `load_model(name, weights, conf=..., device=..., **options)`; `available_models()`.
* Detectors (`yolo`, `rfdetr`) take `class_conf`, a minimum confidence per
  class name that replaces `conf` for those classes (`{ball: 0.05}` keeps weak
  ball candidates while people keep `conf`). The backend runs once at the
  lowest threshold and each detection is then held to its class's. Values
  outside `[0, 1]` and names the model does not have are a `ValueError`.
* `Model.predict(image)` / `model(image)`; `Model.train(dataset, config=None, **overrides) -> TrainResult`;
  `Model.evaluate(dataset, split="valid")`; `train(name_or_model, dataset, weights=..., **overrides)`.
* `yolo`: Ultralytics; training exports the dataset with `to_yolo`. It takes
  `resize`, how the image becomes the model's input, to match how the
  checkpoint saw its training images: `"letterbox"` (the default,
  Ultralytics' inference letterbox, padded only to a multiple of the stride)
  or `"square"` (padded to a centred grey square, as Ultralytics letterboxes
  training images, and resized to the checkpoint's training size unless
  `imgsz` is given). Outputs are in image pixels either way.
  On CUDA it predicts in fp16 (`fp16=False` keeps float32): about 9
  instead of 14 ms per frame for YOLO11l at 1280 on an RTX 4070 Ti SUPER, with
  mAP and recall within noise on SoccerNet GSR valid. The boxes are decoded in
  float32, because Ultralytics' fp16 decoding moves them in steps of up to
  1.5 px of a 1080p frame. Exported models are not affected.
* `lines` (`PitchLineModel`, ADR 0005): a ResNet encoder and an FPN decoder
  to stride 2 or 4 (`backbone`, `stride`, `width` shape a new network; a
  checkpoint carries its own), 20 heatmaps, one per `PitchMarking`.
  `predict` returns `LinePoints` (marking index, frame pixel, probability):
  on the device, ridge pixels above `conf` (0.2), the best per 3 x 3 cells,
  refined across the ridge. `weights=None` is a new network (ImageNet
  encoder) to train; the package ships no weights. It trains on a
  `Task.LINES` dataset as it is (no export): focal loss on Gaussian line
  heatmaps, AdamW (`lr` 6e-4, option `weight_decay`), cosine schedule after
  500 warm-up steps, mixed precision on CUDA (bf16 from compute
  capability 8, else fp16 with loss scaling; the manifest's session records it), a random zoom, a mirror that renames the
  markings by the sample's `view`, colour jitter and blur. `imgsz` must be
  the network's width; `patience` is refused. One checkpoint per epoch
  (`weights/last.pt`); a run folder that holds one resumes from it
  (`exist_ok=True`), and the option `stop` (a function of the finished
  epoch count) ends a run at a checkpoint with `TrainingStopped`. The
  weights are the last epoch's (`weights/final.pt`); the valid split is
  scored (its loss per epoch) and never picks weights. Before the first
  epoch, `samples.jsonl` lists every sample (split, image, weight, view, a
  hash of its points) and `manifest.json` records the recipe, the data
  (counts, hashes of both splits and of the sample list), the versions and
  the session; after a session it gets the end, the wall time and the
  weights' sha256. A resumed run of another recipe or data, or a checkpoint
  without a manifest, is refused. Loader workers start with `spawn` (a
  forked worker can deadlock in OpenCV once the parent used its threads).
  `TrainResult.metrics` holds `loss` and `valid_loss`.
* `rfdetr`: RF-DETR (`size` option: nano/small/medium/base/large, and
  `large-legacy`, which was `large` before rfdetr 1.4); training exports with
  `to_coco`; class names come from the checkpoint. Checkpoints of rfdetr 1.3
  load and give the same boxes (95% within 0.05 px), now clipped to the image.
  Training keeps rfdetr 1.3's defaults where later releases changed them
  (`grad_accum_steps=4`, the best epoch of the regular and the EMA weights).
  On CUDA it predicts with a compiled copy of the network (`RFDETR.inference`,
  a CUDA graph) in fp16 with float32 boxes: 3.6 instead of 10 ms per frame for
  the base size on an RTX 4070 Ti SUPER, with mAP within noise. Of the boxes
  that both find (IoU over 0.9), 99% move by less than 0.2 px on 1080p frames.
  The first `predict` compiles, about 3 s there and 14 s on a T4, so a clip
  under about 400 frames takes longer than without it (100 frames: 4.1
  instead of 2.2 s); the copy takes about 240 MiB more GPU memory.
  `compile=False` turns it off. Training discards the copy and the next
  `predict` compiles the new weights. The CPU runs the network as it is.
* `Model.train` picks the run folder (`output_dir/name`, then `name2`, ... unless
  `exist_ok=True`) and hands it to the backend, which exports the dataset into it.
  An `exist_ok=True` re-run deletes the previous run's `results.csv` /
  `metrics.csv` first, so history and metrics describe that run only.
* `TrainConfig.progress` (default on) replaces Ultralytics' console log, sized
  for a terminal and unreadable in a notebook cell, with one `tqdm.auto` bar
  over every batch of the run: epoch, training loss, and the validation mAP50
  after each epoch. Its warnings still show. RF-DETR keeps its own log.
* `TrainConfig.backend_options` holds the keyword arguments that are not
  `TrainConfig` fields; they go verbatim to the backend. A `TrainConfig` is
  immutable; `config.model_copy(update={...})` derives another one.
* `TrainResult.metrics` uses the same keys for every detector (`map50_95`, `map50`,
  plus `map75`, `precision`, `recall` when reported; `lines`: `loss`, `valid_loss`);
  `TrainResult.history` is a per-epoch DataFrame (1-based `epoch`, backend
  column names); `TrainResult.load()` rebuilds the model.
* Backend options are checked before the run folder is created
  (`Model._check_options`: Ultralytics' known arguments, RF-DETR's train
  config and device), so a typo costs no run folder. Options that would move
  the run folder (`output_dir`, `project`, `name`, `dataset_dir`, `data`) are
  refused, and so are backend names for `TrainConfig` fields (Ultralytics
  `batch`, `lr0`; RF-DETR `num_workers`, `resolution`,
  `early_stopping_patience`), with the field to use instead.
* `train("rfdetr", ..., device=...)` loads the model on the training device.
  A bare Ultralytics checkpoint name is downloaded only if Ultralytics
  publishes it; any other missing file is "Checkpoint not found".

### Evaluation (`tv.evaluation`)

* `evaluate(model, dataset, split="valid")` dispatches on `model.task`:
  `evaluate_detector` → `DetectionMetrics` (mAP50-95, mAP50, mAP75 and the
  per-class table `per_class`, via `supervision.metrics`). Same numbers for
  every backend, so YOLO and RF-DETR compare fairly (scores on a clip-grouped
  split and their limits: `docs/research/football-yolo-clean-split.md`).
  With supervision 0.34, required since December 2026, the mAP is COCO's.
  Version 0.25 gave the same detections 0.002 to 0.013 mAP50-95 less in our
  measurements, but did not count false positives on images without objects.
  Compare only scores from the same version.
  A `lines` model has no dataset metric (`evaluate` says so): `evaluate_lines(model, clips,
  smooth=True, estimator=None, independent_frames=False)` runs it and a
  `HomographyEstimator` over labelled clips (then `smooth_homographies` when
  `smooth=True` and `independent_frames=False`; with `independent_frames=True`
  the estimator resets before each frame and smoothing is skipped) and returns
  `evaluate_homography` / `evaluate_homography_clips` metrics.
* `compare_with_statsbomb(freeze_frames, statsbomb, period=1)` → merged table
  with the nearest detected player or goalkeeper per StatsBomb object and its
  distance (`euclidean_distance`); the ball, referees, other classes and rows
  without a pitch location never match. The match comes from the processed
  frame closest in time to the event (`detected_frame_id`) when both tables
  carry `timestamp_seconds`; that frame is picked among all its rows, so an
  event whose closest frame holds no candidate stays unmatched. Otherwise the
  match is the minimum over every frame of that second. Build the
  pipeline with `SoccerPitch(120, 80)` so both sides use StatsBomb units. A
  `PipelineResult` is accepted too and goes through `to_freeze_frames(period)`,
  like the exported CSV, so both routes agree.
* `save_statsbomb_comparison(run, statsbomb, out_dir, *, period=1)` → the same
  table for a run folder (or its `freeze_frames.csv`) and a `load_statsbomb`
  path, saved as `statsbomb_comparison.csv` with the distance histogram
  `statsbomb_distances.png`. A period missing from either side, or no second in
  common, is a `ValueError` and nothing is written.
* `evaluate` refuses options its evaluator does not take.
* `evaluate_tracking(result, clip, iou_threshold=0.5, hota=True)` → `TrackingMetrics`:
  HOTA (with DetA and AssA), IDF1, MOTA, ID switches, false positives and false negatives of a
  `PipelineResult` against a `LabelledClip`, per class (`per_class`, the
  clip's class names) and overall (the class counts added up). Only the
  processed frames are scored, so a strided run is not charged for skipped
  frames. Identities are the people's `tracker_id`, after any remap by a
  post-process; an untracked ball is one identity. Definitions follow
  TrackEval: frame-by-frame Hungarian matching on IoU that keeps last frame's
  matches (CLEAR MOT), and a one-to-one pairing of identities over the run
  (IDF1). HOTA is computed by TrackEval itself (`evaluation/hota.py`), from
  TrackEval's reference repository (no PyPI release, so not an extra: the
  install command is `TRACKEVAL_INSTALL` in that module), imported only when
  HOTA is asked for; without it `evaluate_tracking` raises an `ImportError`
  that says how to install it or to pass `hota=False` (HOTA is then NaN).
  The overall HOTA adds up the detections of every class, like TrackEval's
  detection-averaged combination. A test checks the native IDF1 and MOTA
  against TrackEval; it is skipped when TrackEval is not installed.
* `evaluate_tracking_clips(pairs, iou_threshold=0.5, hota=True)` combines
  several `(result, clip)` pairs as TrackEval combines sequences: the counts
  (for HOTA, the detections) of every clip are added up, which gives the
  numbers of one clip holding them all with their identities kept apart.
  Every clip is scored on the classes of all the clips, so predictions of a
  class a clip has no labels of are false positives there.
* `evaluate_homography(result, clip, margin_m=3.0)` → `HomographyMetrics`: the
  pitch position error in metres of a `PipelineResult`'s homographies against the
  clip's calibration or, without one, its pitch positions (`truth` names
  which), on the processed frames that have that truth. With calibration, the
  pitch's landmarks and a fixed 22 x 15 grid over the pitch that the true
  homography shows inside the frame go to their pixels and back to the pitch
  through the run's homography. With pitch positions, each labelled person
  with a known position within `margin_m` (3 m) of the pitch's lines has
  their box foot (bottom centre) put on the pitch through the run's
  homography; the ball is left out, as its box foot is not on the ground in
  the air. A frame's error is the mean distance, with pitch
  units scaled to a 105 x 68 m pitch (`metres_per_unit`) and the truth taken
  in `result.pitch` units; the result's frame size must be the clip's. A
  point put beyond the run's horizon makes its frame an infinite error:
  `beyond_horizon` is the share of such frames, the median and p90 rank them
  last and the mean leaves them out. Median, mean and p90 over the frames
  with a homography, the share of them under 1, 2 and 5 m, and `jitter_m`
  (the mean change of each point's error from one processed frame to the
  next, per processed step; on pitch positions a point is one `tracker_id`,
  unique in its frame: repeated and negative ids are not matched) are
  given on the grid (on pitch positions, the people) and, in `per_points`, on
  every point set. A frame without a homography lowers `availability` and is
  not an error.
* `evaluate_homography_clips(pairs, draws=2000, seed=0, margin_m=3.0)` pools
  the scored frames of several `(result, clip)` pairs, as one clip holding them all
  (jitter is not measured across clips), and adds `intervals`: a 95%
  interval of each top-level number from a bootstrap that resamples whole
  clips, deterministic under `seed`; `None` for a single clip, whose
  resampling has no spread. Every clip must be scored against the same truth.
* `evaluate_teams(result, clip, iou_threshold=0.5)` → `TeamMetrics`: the
  team accuracy of a `PipelineResult`'s `team_id` against a `LabelledClip`'s
  teams, on the processed frames. In each frame the true people are matched
  one to one to the detected ones by Hungarian matching on IoU, whatever
  their classes, and `recall` is the share matched; only matched people are
  scored. The run's team ids are mapped onto the true teams by the
  one-to-one assignment that agrees on the most matched people
  (`team_mapping`), so a swapped labelling scores 1; a run team id left
  unmapped is wrong. `NO_TEAM` is right for someone without a true team (a
  referee) and wrong for a player. A true person of `UNKNOWN_TEAM` is
  matched, so their detection goes to nobody else, but left out of every
  number. `accuracy` is per matched detection,
  `track_accuracy` the per-detection share averaged over the run's tracks
  (`tracker_id`), each counting once. `role_confusion` counts the matched
  people by true and predicted role (`tv.enums.Role`: `player`,
  `goalkeeper`, `referee`, `other`), from `class_name`, so a goalkeeper
  absorbed into a team as a player shows; `as_dict()` leaves it out. The clip must carry boxes and teams, and people without a
  `team_id` or `class_name`, in the result or the clip, or a true `team_id`
  below `UNKNOWN_TEAM` are a `ValueError`.
* `evaluate_teams_clips(pairs, iou_threshold=0.5)` maps each clip's team ids
  on its own, then pools the matched people of several `(result, clip)`
  pairs, as one clip holding them all with its tracks and teams kept apart;
  `team_mapping` is `None` over several clips.
* `evaluate_probabilities(labels, probabilities, groups=None, draws=2000,
  seed=0)` → a table `value, low, high` with one row per metric, for the
  probabilities of a yes/no outcome such as xG against goals; it needs no
  model of ours. The rows: `log_loss` (probabilities clipped to `[1e-6, 1 -
  1e-6]`), `brier`, `brier_skill_score` (against always predicting the mean
  label of the same shots), `ece` (10 equal-width bins), `auc`,
  `calibration_slope` and `calibration_intercept` (the logistic regression of
  the label on the probability's logit, both fitted together, without
  regularisation). A metric is NaN where it is undefined: with one class, all
  but `log_loss`, `brier` and `ece`; the calibration line also when the
  classes' probabilities do not overlap, or too little to fit. `low` and
  `high` are a 95% interval from a bootstrap that resamples whole `groups`
  (matches) over the draws where the metric is defined, deterministic under
  `seed`; without `groups` each shot is its own group, which is too narrow for
  shots of the same matches, and one group has no interval (NaN). About 4 s
  for 3,000 shots.
* `compare_probabilities(labels, first, second, groups=None, draws=2000,
  seed=0)` → the same table for the metrics of `first` minus those of
  `second`, both scored on every draw, so the interval is of the paired
  difference; twice the time.

### Inference (`tv.tracking`, `tv.teams`, `tv.pipeline`)

* `ByteTrackTracker` (ByteTrack as supervision had it until 0.31, run by the
  `trackers` package's `BoTSORTTracker` without camera motion compensation).
  Against supervision's on the same detections of SoccerNet's 49 test clips:
  HOTA 59.4 (58.8), IDF1 66.3 (66.1), ID switches 3438 (3454). With all people
  scored as one class it switches more, 2888 (2720), 3.4 ± 1.4 a clip.
  A longer `lost_track_buffer` gains nothing (45 to 120 on SoccerNet GSR's
  valid clips, 60 on test). A looser `minimum_matching_threshold=0.9` is a
  trade-off, so not the default: on the test clips, detector confidence 0.3
  and all people as one class, HOTA +2.8 [2.2, 3.5] and IDF1 +4.4 [3.3, 5.7]
  with 7.4 fewer switches a clip, but per class 3.6 [0.9, 6.8] more in one of
  the three matches. After `join_tracks` HOTA +1.1 [0.4, 1.8] and IDF1 +1.2
  [0.1, 2.3] are left, no clear change in switches (-0.1 [-2.4, 2.7]), and in
  that match 2.4 [0.8, 4.3] more, per class 4.6 [1.5, 8.3]. Either way it runs
  at about 1,670 frames a second on a desktop CPU.
* `SAM2Tracker` (segment-anything-2-real-time camera predictor with
  detector-driven re-seeding of new objects). Detections overlapping a tracked
  box never become new tracks; a track whose mask is empty on a re-seed frame
  loses its id.
  On CUDA, SAM2 runs under bf16 autocast where the GPU has bf16 natively and under
  fp16 autocast elsewhere (SAM2 itself always stores its mask memory in bf16).
  Set it up with the `sam2` extra, a clone of
  [segment-anything-2-real-time](https://github.com/Gy920/segment-anything-2-real-time)
  and a checkpoint in the clone's `checkpoints/`. Do not build the clone's
  compiled extension (`sam2/_C.so`): running without it is the supported setup,
  and the tracker silences SAM2's warning about it. The extension fills mask
  holes of up to 8 low-resolution pixels. On 30 broadcast frames with 24 objects
  that changed 2 mask pixels, no id and no measurable time. It has to be
  rebuilt for every torch version, by an nvcc of torch's CUDA version and a host
  compiler that nvcc accepts (nvcc 13.2 fails with GCC 16).
* `TeamClassifier(embedder="siglip" | "resnet" | Embedder, n_teams=2, reducer="umap" | None)`:
  `fit(crops)`, `predict(crops)`, `fit_predict(crops)`; `extract_crops(frame, boxes, scale=0.8, center_ratio=0.6)`.
  Fits on at most `max_fit_samples` embeddings (at least `n_teams`, checked
  before the embedder is built) and skips UMAP below 30 crops. Crops are the
  torso and shorts by default (`Pipeline(crop_center_ratio=0.6)`), and
  `siglip` appends 16-bin colour histograms of them (`color_hist_bins=16`):
  SigLIP alone barely tells a referee's or goalkeeper's kit from a team's,
  and histograms of the full box measure the grass. Both are what
  `assign_roles` needs to tell the kits apart.
  From 30 crops on (`MIN_SPARE_SAMPLES`), k-means gets one cluster more than
  teams. A detector that calls staff, referees or goalkeepers players puts a
  third group of clothes among the crops; UMAP lays such groups out as
  separate islands, and two clusters then join any two of them, both teams
  included. Two of the clusters are joined afterwards, so everyone still gets
  a team:
  * two of the large ones, when they are one kit. That happens when few
    players of a team are in view and k-means halves the other team. They
    count as one kit when their crops have, among their 15 nearest
    neighbours, at least 0.15 (`ONE_KIT_LINKS`) of the neighbours in each
    other that random mixing would give;
  * otherwise the smallest and the one nearest it.

  Embeddings of fewer than 16 numbers get no spare cluster: with 2 or 3 numbers
  halves of one kit share as few neighbours as two kits do. The numbers below
  are for SigLIP with histograms; the 48 histogram numbers alone gain on the
  demo's draws (0.67 to 0.86) and lose on one match in similar kits (0.96 to
  0.92). Share of player
  tracks with the right team, at the better of the two numberings of each clip
  and seed: mean over clips (worst clip), 5 seeds, for annotated boxes and for
  a detector with ByteTrack:

  | Clips, boxes | as many clusters as teams | one more | difference, 95% interval |
  |---|---|---|---|
  | SoccerTrack demo clip, detected (players only) | 0.68 and 0.76 on two machines (seeds 0.51 to 0.93) | 0.93 (every seed) | |
  | 6 windows of 3 other SoccerTrack matches, detected | 0.869 (0.649) | 0.933 (0.747) | |
  | 57 SoccerNet-Tracking train, annotated | 0.999 (0.957) | 0.999 (0.957) | 0.000 [0.000, +0.001] |
  | 57 SoccerNet-Tracking train, detected | 0.970 (0.889) | 0.969 (0.889) | 0.000 [-0.001, 0.000] |
  | 49 SoccerNet-Tracking test, annotated | 0.997 (0.950) | 0.996 (0.900) | -0.001 [-0.003, 0.000] |
  | 49 SoccerNet-Tracking test, detected | 0.969 (0.810) | 0.969 (0.810) | 0.000 [0.000, 0.000] |

  The teams of the SoccerTrack clips were labelled by eye. A wrong split on
  the demo is now rare, not impossible: with a random 80% of its tracks and a
  new seed, 0 of 48 draws on one machine and 2 of 24 on another fell below
  0.81, against 16 and 7 with two clusters. In the
  window at 0.747 one white kit splits into the bright near side and the dark
  far side of the pitch.

  With 2, 3 or 5 tracks of one team left and nobody else, 29 SoccerNet train
  clips split as well as with two clusters (0.986, 0.997, 1.000 against 0.986,
  0.997, 0.998). The demo clip and the 6 windows (4 seeds) stay hard either
  way: 0.839, 0.846, 0.899 against 0.807, 0.826, 0.896, with 9, 9 and 6 of 28
  fits below 0.81 against 12, 11 and 7. The halves of a kit that looks
  different in sun and shade can share too few neighbours to be joined, and 3
  of those 84 fits fell from above 0.95 to 0.50, 0.58 and 0.67; 9 rose from
  below 0.81 to above it.

  What the spare cluster costs: on 58 GSR validation clips through the whole
  pipeline the share of people given the right team changes by -0.4 points
  [-2.4, +1.6]. The changes above 2 points are all in one match, where the
  mean of 5 seeds moved by -12 to +10 points per clip; the 49 GSR test clips
  do not change. With `reducer=None` 11 (detected) and 14 (annotated) of the
  49 SoccerNet test clips move by more than 0.03, 10 and 10 of them down, and
  the means by -0.004 [-0.017, +0.014] and +0.008 [-0.018, +0.038].
  UMAP stays the default although it takes most of the team step's time on a
  short clip. Without it (`None`) the SoccerNet rows read 0.997 (0.950),
  0.967 (0.861), 0.962 (0.538) and 0.956 (0.810): test clips lose 0.034
  [0.015, 0.059] with annotated boxes and 0.013 [0.007, 0.020] with detected
  ones. The intervals are a bootstrap over clips; each SoccerNet split has
  only 3 matches. The test clips are not untouched: an earlier rule for
  "one kit", by distance, failed on one test match in similar kits, and the
  rule above was chosen with that match in view.
* `Pipeline(detector, line_model=None, fixed_homography=None, undistortion=None, tracker="bytetrack", team_classifier=None, pitch=SoccerPitch(), ...)`.
  Per frame the `lines` model's points go to `homography.update(points, frame_size)`; `FrameResult` keeps `line_points` and `homography_fit`. A static calibrated camera gives `fixed_homography` (a 3x3 array, a `.npy`, or an `.npz` with `frame_to_pitch`) instead of a line model; a fisheye camera adds `undistortion` (`FisheyeUndistortion` or its `.npz` with `K`, `D`, `Knew`), which moves the anchors into the undistorted image before the projection while the frames stay as recorded.
  `.run(video, start=0, end=None, stride=1) -> PipelineResult`. The range is
  checked before any model runs; an empty range is an error.
  `PipelineResult.export(out_dir, *, period=1, period_start=None, team_names=None,
  carrier_max_distance=None, carrier_hysteresis=None, carrier_max_gap=None)`
  writes the run folder's data files (`result.pkl`, `tracks.csv`,
  `freeze_frames.csv`, `carriers.csv`, `passes.csv`, with headers even for
  an empty result). It is the only writer of the run folder: the analysis
  tables (`carriers.csv`, `passes.csv`) join it through `export`, which
  computes them with `tv.analysis.ball_carriers`. The `carrier_*` options
  are its `max_distance`, `hysteresis` and `max_gap`, passed on only when
  given, so the defaults stay in `tv.analysis` and `tactifoot run` gets
  `--carrier-*` flags. The tables need team ids: without a team classifier
  (`teams: null`) they hold no carrier. `team_names`
  (one per team id from 0, e.g. `["Home", "Away"]`) fill the tables'
  `team_name` column (empty without names or a team): each object's own
  team, unlike the event team's `team_name` of `load_statsbomb`. A name
  missing for a team of the result, an empty or non-text name (quote
  `"1860"` in YAML) or a repeated one is a `ValueError`; `export` checks
  the names, the period and the carrier options once, before anything is
  written.
  `to_dataframe(team_names=None)`, `to_csv(path, team_names=None)`,
  `to_parquet(path, team_names=None)`, `to_mot(path)` (MOT text, as
  MOTChallenge and SoccerNet Tracking read it: 1-based frames, no class
  column, the ball as one track after the people's largest id; TrackEval
  reads it as tracker output) and
  `to_freeze_frames(period, period_start=None, team_names=None)`:
  `period_start=None` is the
  period's kick-off on StatsBomb's clock (0', 45', 90', 105'); `minute` /
  `second` follow that match clock, `timestamp` is that match clock too
  (StatsBomb's event timestamp restarts every period), and `visible_area` is
  StatsBomb's flat `[x1, y1, x2, y2, ...]` polygon of `tv.pitch.visible_area`
  (`None` when part of the frame lies beyond the horizon).
  With `keep_masks=True` the tracker's segmentation masks (SAM2) are kept in
  `FrameResult.masks` as `ObjectMasks`: each mask cropped to the pixels it
  covers, so memory grows with the people's area, not the frame area.
  `Pipeline.run` gives each stage of the pass (detector, line model, tracker,
  homography fit, projection with the team crops) one thread, and the calling
  thread decodes. A stage gets the frames in order, one at a time, while the
  others work on other frames, so the result is the one a serial pass gives.
  At most `FRAMES_IN_FLIGHT` frames are held at once. An error in a stage, or
  Ctrl-C, stops the run once the calls under way return, and no thread is
  left at work. A custom model, tracker or embedder is therefore called from a
  thread of its own, always the same one within a run, and must not write to
  the frame, which other stages read (a custom `VideoReader` yields a new
  array per frame); torch's per-thread modes (`no_grad`, `autocast`) set
  around `run` do not reach it there.
  The first UMAP fit of a process compiles for about 7 s; once a run has
  enough crops for UMAP, `TeamClassifier.warm_up` does that on a thread
  during the pass, which saves about 4 s and changes no team.
  At the end of the pass (ADR 0002) every track gets one team by majority
  vote over its crops (a bounded random sample of `team_samples_per_track`
  crops per track, taken during the pass), so every frame of a track carries
  the same team id. Goalkeepers join the team whose players are nearest on
  the pitch; referees get `NO_TEAM`. Each run fits the team classifier on
  its own player crops, also when an earlier run (another match) fitted it;
  `Pipeline(refit_teams=False)` keeps a classifier that is already fitted.
  With a tracker, `PipelineResult.track_embeddings` keeps the mean of each
  track's sampled embeddings (float16) by the tracker's own id, and
  `track_embedding_samples` their number, so a post-process
  (`assign_roles`) can compare kits without the video. `PipelineResult.load`
  refuses a result saved before results kept them.
  `FrameResult.ball_candidates` keeps the ball detections of the frame
  whose longer side is at most `Pipeline(ball_max_side=45)` pixels at 1080p
  (scaled by the frame height; `None` keeps all; larger "balls" are mostly
  people), best confidence first, with `pitch_xy`; `ball` is the chosen one: the
  best candidate, until `track_ball` chooses another. The tables and
  freeze frames export `ball` only, so they keep one ball row per frame,
  with an `interpolated` flag.
  `PipelineResult.load` refuses a result saved before frames kept their
  ball candidates.
  `PipelineResult.window(video_index, seconds)` returns the results of the
  frames before video frame `video_index` whose `timestamp` is at most
  `seconds` earlier, oldest first: the `history` a drawing takes (ADR 0003).
  A stride changes how many frames it holds, not the time it covers. A
  frame the result does not hold is a `KeyError`, as in `frame()`. Both
  rely on `frames` being in video order, which every post-process keeps,
  and raise a `ValueError` on a result out of that order.
* Post-processes (ADR 0002) are functions `(PipelineResult, **options) -> PipelineResult`
  registered with `@POSTPROCESSES.register("name")`. They return a new
  result and never change their input. Registering keeps the function's
  signature and makes every call, direct or by name, append an
  `AppliedPostProcess(name, options)` (defaults included) to the returned
  result's `postprocesses`; `save`/`load` and `export` keep that record.
  The record holds a deep copy of the options, taken before the call, and
  the history is copied too, so neither the post-process, a caller changing
  an option afterwards, nor editing a later result's records rewrites it.
  Shared helpers keep a changed result consistent:
  `reproject(result, homographies)` replaces the homographies (one per
  frame, `None` for none) and recomputes `pitch_xy` from the boxes (ball
  candidates included) as the pipeline does, without choosing the ball
  again (run `track_ball` after it), and
  `remap_track_ids(result, mapping)` renames tracks, keeping the tracker's id
  in `data["original_tracker_id"]`. `metres_per_unit(pitch)` scales pitch
  units to metres of a 105 x 68 m pitch.
* `track_ball(result, ...)` (`pipeline/ball.py`, registered as
  `track_ball`) chooses one ball per frame among the candidates: it drops
  candidates that are weak, on a painted spot of `result.pitch`, matching a
  person's box (RF-DETR scores every box in every class) or, with a
  `static_window`, static (off by default: it also drops the live ball at
  rest before a set piece; 20 s suits footage with spare balls lying
  around, which may otherwise start the track), follows
  the ball with a constant-velocity gate on the pitch, restarts only on a
  confident candidate after `restart_after`, removes outliers (far from the
  balls on both sides, or weak and alone) and fills gaps of up to `max_gap`,
  flagged `data["interpolated"]` (box on the projected position,
  `confidence` NaN). Every threshold is an option, in metres and seconds:
  pitch units are scaled to a 105 x 68 m pitch, so 120 x 80 works the same.
  Frames with no ball chosen get an empty `ball`. Positions are on the pitch
  plane; an airborne ball's is displaced (no ball height).
  The defaults (`min_confidence` 0.05, `restart_confidence` 0.15, `gate` 3 m
  + 65 m/s, `max_gap` 2 s, no static test) were tuned on games 2 and 3 of
  SoccerNet GSR valid with the keypoint homography of the time
  (`results_reports/ball_detection/04` and `09` on `research/ball-detection`)
  and checked with the line-network homography on all 58 clips of the split:
  YOLO11l at 1280, `ball_max_side` 45, every 5th frame with one labelled ball
  on the pitch, paired 95% intervals over clips. They place the ball within
  5 m in 86.0% of the frames, against 60.4% for the earlier defaults without
  the size limit (+25.6 pp [+20.7, +30.4]) and 65.5% for the most confident
  candidate from 0.15 (+20.5 pp [+14.6, +26.3]). On game 5, outside the
  tuning: 92.5%, 75.7% and 83.8%. The cost is more wrong balls: 7.5% of all
  frames have one more than 5 m off, against 5.0% for the earlier defaults.
  Among the placed balls that is 8.0% against 7.7%, but on game 5 5.2%
  against 1.6% (+3.6 pp [+1.6, +5.5]), so expect less precision on a new
  match. With the size limit too, the earlier defaults are wrong in 1.4% of
  all frames and right in 61.1%. A fifth of the frames get a filled-in ball,
  17% of those more than 5 m off (`interpolated` marks them). The size limit
  helps on games 2 and 3 and changes nothing on game 5. The intervals cover clips of three games
  only. The defaults expect weak ball candidates from the detector
  (`class_conf={"ball": 0.05}`); one that stops at 0.3 gives 81.4%, with 4.0%
  of all frames wrong.
* `smooth_homographies(result, accel_m=None, meas_m=None, gate_chi2=None, reset_after=None, max_gap=None, rate_hz=None)`
  (`pipeline/homographies.py`, registered as `smooth_homographies`; ADR 0005)
  is the temporal filter's whole-video pass. Its settings default to the
  ones the result records (`PipelineResult.temporal_filter`, the
  estimator's, set by `Pipeline.run`; the package's `FilterConfig()` when a
  result records none), and an argument overrides one. A result made
  without a filter keeps its per-frame homographies, with a warning,
  unless settings are given. It runs the constant-velocity
  Kalman filter of `pitch/temporal.py` forward over the frames' fresh fits
  (`FrameResult.homography_fit`, saved by the pass), then the
  Rauch-Tung-Striebel smoother backward, per segment, and re-projects
  `pitch_xy` with `reproject`. A cut (`reset_after` rejected fits in a row)
  or a gap of more than `max_gap` frames without a fit starts a new
  segment, so nothing is smoothed across it. A frame outside every segment
  gets the estimator's matrix before the filter (`homography_fit.matrix`). A result without fits (fixed homography) comes back
  unchanged with a warning. Frames must be in time order; each filter step
  is the time between two frames (index gap at `result.fps`, in steps of
  `1 / rate_hz` s), so a strided run is filtered in physical time. Run it before `track_ball`,
  `join_tracks` and `assign_roles`, which read pitch positions; it logs a
  warning when one of them already ran. `homography_fit` still describes
  the pass's fit, with `predicted` cleared.
* `join_tracks(result, max_gap=3.0, max_speed=9.0, slack=1.5, same_team=True)`
  (`pipeline/tracks.py`, registered as `join_tracks`) joins tracks into
  player tracks: it links each track end to a later track start at most
  `max_gap` s later, within `slack + max_speed * dt` m and, with
  `same_team`, of the same `team_id` (`NO_TEAM` joins only `NO_TEAM` of the
  same `class_name`, so a referee never takes a player's id),
  cheapest first (distance plus 1.25 m per second of gap, one successor and
  one predecessor per track; tracks without a pitch position are not
  linked). A player track takes its earliest track's id through
  `remap_track_ids`, so the tracker's id stays in
  `data["original_tracker_id"]`. No rows are added: tables keep measured
  positions only. Metres and seconds, as in `track_ball`.
  Measured on SoccerNet GSR (`detector_yolo11l.pt` at confidence 0.3 and
  `iou=0.5`, ByteTrack's defaults, SigLIP teams, homographies smoothed first),
  all people as one class, means over the 49 test clips (30 s each, three matches);
  chosen on the valid clips of three other matches:

  | | HOTA | IDF1 | ID switches a clip |
  |---|---|---|---|
  | no join | 59.2 | 66.3 | 58.6 |
  | `max_gap=1.6` (the default until 2026-12) | 62.5 | 72.6 | 46.9 |
  | `max_gap=3.0` | 63.5 | 74.7 | 44.6 |
  | `max_gap=5.0` | 64.1 | 76.3 | 42.6 |

  From 1.6 to 3 s: HOTA +1.0 [0.7, 1.4], IDF1 +2.1 [1.5, 2.7], switches
  -2.3 [-2.8, -1.8] (95%, paired by clip, clips drawn within each match),
  better in each match; at confidence 0.25 +1.0 [0.6, 1.4], +2.0 [1.4, 2.6]
  and -2.2 [-2.7, -1.7]. 5 s scores higher, but is not the default: on the
  valid clips only 48% of its links over 3 to 5 s join two tracks of the same
  player. With 3 s, 82% do up to 1.6 s and 60% from 1.6 to 3 s; the latter is
  48% to 78% by match, so on some footage half of those links merge two
  players. About a fifth of the links is left out of these shares, as one of
  their tracks has no labelled player who matches at least half of its boxes.
* `assign_roles(result, n_kits=6, outlier_spread=3.0, min_box_share=0.5, off_pitch_margin=1.5)`
  (`pipeline/roles.py`, registered as `assign_roles`) finds the goalkeepers
  and referees the detector called players, track by track (player tracks
  after `join_tracks`). A track whose median pitch position is more than
  `off_pitch_margin` m outside the pitch is dropped, rows and masks. The
  `player` and detector `goalkeeper` tracks are grouped into `n_kits` kits
  by k-means on their mean embeddings (`track_embeddings` of the tracks they
  join, weighted by their samples), each track weighted by its rows: five
  kits on a pitch (two teams, two goalkeepers, the officials) and a spare,
  but two fewer than tracks (at least two). Each team's kit holds most rows
  of its voted player tracks; a team grows from it by the kit nearest it,
  while within `outlier_spread` of its spread (mean distance to its
  centre, at least the teams' mean spread by rows and the mean spread of
  the kits of two or more tracks, as a part k-means split off measures
  less, one track nothing), so a team k-means split is put back together. The
  kits left are of neither team, with no colour threshold: the team vote
  puts every official into a team, so a voted team's centre and spread
  would count them in. The rule compares the embedder's raw embeddings,
  not the team classifier's UMAP space; with fewer than three tracks a
  team it warns that kits may be missed. For each
  goal, the kit with most rows in its penalty area that has a player track
  mostly there (among the kits of the detector goalkeepers there with an
  embedding, when any) is its goalkeeper's: its player
  tracks in the area for at least `min_box_share` (above 0) of their
  positioned rows, often one keeper in pieces, become the `goalkeeper` of
  the team defending that goal (`attack_direction`, so one period per
  result); one track keeps one goal at most. When the sides cannot be told,
  a warning is logged and the candidates stay players of their voted team.
  The other tracks of those kits become `referee` with `NO_TEAM`. Detector
  `goalkeeper` and `referee` tracks keep their class and team; a role class
  missing from `class_names` keeps the player's `class_id` (logged).
  It is for detectors that miss these roles. With `detector_yolo11l.pt`, which
  names 97 to 98% of the matched people rightly, it does not help on SoccerNet
  GSR: people with the right role and team (F1 in %, against leaving it out)
  -0.9 [-1.7, -0.3] on valid, where it calls players referees, and +0.1
  [-0.2, 0.4] on test; the best of 300 settings gained about 0.01 on valid.
  That is after a join over up to 5 s; after 1.6 s or no join test shows no
  clear change either.
* `HomographyEstimator(pitch, *, min_prob=0.3, per_class=24, max_age_s=2.0, backoff_max_s=1.28, fit=None, temporal_filter=FilterConfig(), guard_rejected_fits=False)`, `reset(frame_rate=None)`
  (ADR 0005) is causal: `update(points, frame_size)` fits one frame on its
  `LinePoints` and the estimator's state. The points of at least `min_prob`,
  at most `per_class` per marking spread along it, weigh their probability
  in one robust fit (`pitch/fit.py`, `solve`): every point should lie on its
  marking's image line (`H^T L`) or circle (Sampson distance to `H^T C H`),
  in pixels of the frame scaled to 960 wide; Hartley-normalised,
  `H = H0 (I + D)`, Levenberg-Marquardt on a soft-L1 loss (2 px) with the
  Jacobian in closed form. numba compiles this arithmetic
  (`pitch/_fit_kernels.py`) at the first fit, 4 to 10 s once per installation
  (ADR 0005), and it runs without the GIL, so other threads work meanwhile. Starts: a linear solve with every point on its
  line, and its mirror images when it comes out mirrored; the previous
  matrix; and, only without one, the 3 best distinct cameras of a bank of
  1,440 main-camera views. Points the fit leaves over 8 px off are dropped
  and the fit redone. The fit is refused when it is singular, mirrored, puts
  over 5 % of the points beyond its horizon, or is undetermined (position
  uncertainty over the lower frame above 2 m at 1.5 px noise). `fit`
  (`FitConfig` or its fields) holds these tunables. When the fit started
  with the previous matrix is refused (the first frame after a cut), the
  frame is solved again on its own, templates included, and that fit is
  taken at an uncertainty of at most half the rejection limit
  (`restart_uncertainty_m`, `fit.max_uncertainty_m / 2` = 1 m). A frame without a fit
  keeps the last matrix for up to `max_age_s` seconds (the next fit's start);
  after a template search found nothing it is skipped for 1, 2, 4, ... frames, up
  to `backoff_max_s` seconds; both are counted in processed frames at the rate `reset` takes. `fit` (the attribute, a `HomographyFit`) says
  whether the frame's matrix is fresh or held, its age, uncertainty, inlier
  share, start or why it failed, and keeps the matrix before the filter
  (`fit.matrix`: the fresh fit, or the held one). `temporal_filter` (`FilterConfig` or its fields, `None`
  off; on by default) runs the fresh fits through the constant-velocity
  Kalman filter of `pitch/temporal.py` (`HomographyFilter`). Its state is
  the pitch position of four fixed image points and their rates, with
  acceleration noise 0.15 m per step², measurement noise 0.3 m and steps of
  1/25 s. A fit beyond the gate (χ² 60) is rejected; 3 rejects in a row or
  a gap of 12 steps reset the filter (every frame since the run of rejects
  began goes to the new segment). A frame without a fit gets the
  prediction for up to 12 steps and never beyond `max_age_s`. A rejected
  fit is returned as it is until a reset confirms another view; with
  `guard_rejected_fits=True` (needs the filter) the prediction is returned
  instead (`fit.predicted`, labelled by the annotator) when it puts strictly
  more of the frame's line points within `inlier_px` of their markings than
  the fit does. The option changes the causal track only, not
  `smooth_homographies`; ADR 0005 says why it is off. `reset(frame_rate)` (the
  pipeline passes `fps / stride`) sets the step, so strided or 50 fps runs
  are filtered in physical time; 25 fps without stride is one step per
  frame. The causal filter keeps no history (`keep_history=False`), so the
  estimator's memory does not grow with the video. The returned matrix is
  the filtered one; the whole-video pass is `smooth_homographies`. Matrices map frame pixels to `pitch`
  units. Pitch
  vertices 10/11/18/19 sit where the penalty arc meets the box line. Circles and arcs use
  `SoccerPitch.circle_radii` (9.15 m scaled along each axis), the same
  ellipse the radar draws, so on any `length × width` those vertices lie
  exactly on the drawn arcs. `pitch_markings(pitch)` gives the painted lines,
  circle, arcs and spots in pitch units; `viz` draws them, and `pitch` does
  not import `viz`.

### Match analysis (`tv.analysis`)

Pure functions over a `PipelineResult` (`shot_geometry`: over pitch
positions); they change nothing and write nothing (`PipelineResult.export`
writes their tables).

* `attack_direction(result, min_separation=1.0)` → `{team_id: 1 | -1}`: `1` attacks the goal at
  `x = pitch.length`, `-1` the goal at `x = 0`. A run is one period, so call
  it on each period's result. The team whose players and goalkeeper stand
  nearer `x = 0` on average (every frame, pitch positions only) attacks
  towards `x = length`. The two teams are compared with each other, not with
  the halfway line, so a camera that stays in one half still gives opposite
  directions. Anything but two teams with pitch positions, or two means
  less than `min_separation` (1 m by default, along a 105 m length) apart,
  is a `ValueError`.
* `ball_carriers(result, max_distance=0.7, hysteresis=0.12, max_gap=1.0)` → one `tracker_id`
  or `None` per frame (the shape `render_video`'s `ball_carriers` takes). In a frame with
  a ball (filled in by `track_ball` too), the candidate is the person with a
  team and a tracker id (players and goalkeepers; referees and staff have
  `NO_TEAM` after `assign_roles`) whose box foot is nearest the ball's
  centre in image pixels over their box height, under `max_distance`; else
  the ball is loose. The image is used because the ball's height is
  unknown. The carrier changes, to another person or to nobody, once a
  candidate other than the carrier has been seen for `hysteresis` seconds
  in frames with a ball in a row (0.12 s: three frames at 25 fps; each frame
  counts one median time step, so any stride waits the same time and a
  coarse one at least one frame; another candidate in between starts the
  count again). The spec's "3-frame hysteresis" is this, in seconds like
  every other duration option. A frame without a ball neither confirms nor
  breaks it, so the carrier is held while the ball is unseen, for up to
  `max_gap` s (1.0) after the ball was last seen; then nobody carries it.
  A person without a finite box is never the carrier; carriers that are
  nobody of the result with a team and a tracker id are a `ValueError` in
  the functions below.
* `possession(result, carriers, frames=None)` → `{team_id: share}`: each
  team's share of the frames with a carrier (every team of the result; they
  add up to 1), over every frame, a position or a slice of `result.frames`
  (carriers come from the whole result, so the hysteresis holds at the
  range's edges); a range without a carrier is a `ValueError`.
* `passes(result, carriers)` → a table `team_id, from_track_id,
  to_track_id, from_frame, to_frame` (video indices: the passer's last frame
  as carrier, the receiver's first), one row per change of carrier between
  two players of the same team, skipping frames without a carrier in
  between: a teammate taking a loose ball counts, a long pass whose receiver
  never becomes the carrier is missed, and a carrier of the other team in
  between breaks it. `pass_counts(result, carriers)` → `{team_id: count}`.
* `carrier_table(result, carriers)` → `frame, time, track_id, team_id`, one
  row per frame (empty without a carrier); a carrier's team is their
  track's most frequent one.
* `velocities(result, window=0.5, max_speed=12.0)` → one `(N, 2)` array per
  frame, row for row with its `detections`: each person's pitch velocity in
  m/s (pitch units scaled to 105 x 68 m), NaN without one. It is the slope
  of the least-squares line through the pitch positions of the person's
  `tracker_id` (a player track after `join_tracks`) within `window` s
  centred on the frame, from the frames' timestamps, so any stride gives the
  same velocities; a window shorter than two median time steps is widened
  to them. A velocity needs three positions in its window (so the ends of a
  track at a coarse stride have none) and is dropped above `max_speed`
  (`np.inf` keeps all): a bad homography's jump, not a run. 12 m/s is a
  sprint's top speed, not measured on this package's data. No tracker id or
  no pitch position means no velocity; a tracker id twice in one frame is a
  `ValueError`.
* `space_control(result, frames=None, cell_size=1.0, *, model="nearest_player",
  **options)` → `SpaceControl(control, pitch)`: team 0's control against
  team 1 per cell, in `[0, 1]` (`0.5`: shared). Everyone with a team and a
  pitch position counts. Rows run along `y` and columns along `x`
  (`SpaceControl.y`, `.x`: cell centres in pitch units), so the array reads
  like the radar; cells are about `cell_size` metres and tile the pitch
  exactly, the same grid for every model. `frames` is a position in
  `result.frames` (as `result[i]`, not the video frame index), a slice or
  `None` (every frame); over several frames the control is the mean,
  leaving out frames without a positioned player in each team. No such
  frame is a `ValueError`. `SpaceControl` refuses a control that is not a
  non-empty 2-D array of values in `[0, 1]`. `options` are the model's own
  (another model's option, or an unknown model, is a `ValueError`):
  * `"nearest_player"`, a smoothed Voronoi partition: the sigmoid of how much
    nearer team 0's nearest player is than team 1's, over `smoothing`
    (1.2) m; `0` gives the hard partition.
  * `"pitch_control"`, Spearman's (2017) model without the ball: a player
    keeps their `velocities(result, velocity_window)` velocity (0.5 s, read
    from the frames near the selected ones only; none counts as standing)
    for `reaction_time` (0.7 s), then runs straight at `max_speed` (5 m/s);
    they arrive by time `T` with a logistic probability of spread
    `intercept_sigma` (0.45 s) around that time to intercept, and take a
    free cell at `control_rate` (4.3 per s). The control is team 0's share
    of the taken cell. The share still free has a closed form, so each team's
    share is one Gauss-Legendre sum over time, from shortly before the cell's
    first arrival until the cell is taken (at most 20 s, with one warning a
    call if over 1 % is still free, for a very low `control_rate`). The nodes
    follow from `intercept_sigma` and `control_rate`; the grid is worked in
    blocks of cells that leave out the players too far away to matter.
    Options are finite. Everyone shares the parameters (goalkeepers too); a
    cell is contested as if the ball were already there. The defaults are
    Spearman's, not tuned here. About 12 ms a frame on 1 m
    cells with 22 players on an i5-4590T.
* `shot_geometry(shooter, direction, *, opponents, teammates,
  goalkeeper=None, pitch=None, radius=3.0)` → a dict of one shot's features
  from pitch positions in `pitch` units, `direction` as `attack_direction`
  gives it: `distance` to the goal's centre and `goal_angle` between the
  posts (radians); `opponents_in_triangle` and `teammates_in_triangle` (the
  shooter and the two posts, edges included, outfield players only);
  `nearest_opponent` (outfield) and `opponents_within_radius` (goalkeeper
  included); `goalkeeper_distance` to the shooter, `goalkeeper_goal_distance`
  and `goalkeeper_offset`, signed, from the line between the shooter and the
  goal's centre. Lengths and `radius` are metres on a 105 x 68 m pitch
  whatever the units, and the goal is 7.32 m wide there, so its posts on
  `SoccerPitch(120, 80)` are at `y` = 35.7 and 44.3, not StatsBomb's nominal
  36 and 44. People without a position are left out; without a goalkeeper
  their features are NaN. The caller picks the frame: the contact or
  earlier, or the positions leak what followed. Who the shooter is and which
  frame is the contact are not decided here (`tv.xg`, not built yet).

### Results visualisation (`tv.viz`)

* `FrameAnnotator(style="standard" | "video_game", ...)`: `annotate(frame, frame_result, history=None,
  ball_carrier=None)`.
  `draw_line_points` draws `FrameResult.line_points` of probability at
  least `line_point_threshold` (0.3), orange when the homography puts them
  within 1 m of their marking, red otherwise.
  `draw_masks=True` draws `FrameResult.masks` and warns once when a result has none.
  `trail_seconds` (off by default) draws the ball trail from `history`, the
  results before the frame, oldest first (ADR 0003): each earlier ball
  `pitch_xy` within `trail_seconds` projected through the current frame's
  homography (none without one; no pixel fallback), broken at frames without
  a ball position (filled-in `interpolated` ones draw like any other), in
  `ball_color` with opacity falling linearly to zero at `trail_seconds`.
  `ball_carrier` (a `tracker_id`) rings that person at their feet in
  `ball_color`, over any mask and under the boxes; `None` or an id nobody in the frame has
  draws nothing. No label and no panel.
  `draw_line_points` draws `FrameResult.line_points` (the line method's) of
  probability at least `line_point_threshold` (0.3), orange when the
  homography puts them within 1 m of their marking, red otherwise;
  `draw_annotations` draws a lines sample's labels as polylines.
* `PitchRadar(pitch, ...)`: `draw(frame_result, space_control=None, frame=None, history=None,
  frame_size=None, velocities=None)`
  → top-down pitch image; a `SpaceControl` on the radar's pitch tints the
  pitch under the lines and players with `draw_space_control`, at `space_control_alpha` (0.5)
  opacity; a `frame` (the video frame of `frame_result`) is the background,
  warped through `frame_result.homography` straight into the radar's canvas
  (the bird's-eye view at the radar's scale, no resampled `warp_to_pitch`
  image), the pitch colour where the frame shows nothing or there is no
  homography. `trail_seconds` (off by default) draws motion tails from
  `history`, as the ball trail does: each person's tail joins the earlier
  `pitch_xy` of the same `tracker_id` within `trail_seconds`, in the dot's
  colour (`default_color` without a team), broken at frames where the track
  is missing or has no pitch position, fading linearly to zero at
  `trail_seconds`, under the dots. `draw_visible_area` (off by default)
  outlines `tv.pitch.visible_area` in `visible_area_color` (gold, apart from
  the white markings) under the tails and dots,
  cut to the image, and needs `frame_size` (default the size of `frame`);
  nothing without a homography or when part of the frame lies beyond the horizon.
  `velocity_seconds` (off by default) draws each person's velocity from
  `velocities`, the frame's `(N, 2)` m/s array of `tv.analysis.velocities`
  (row for row with `detections`; with arrows on, another shape is a
  `ValueError`), as an
  arrow in the dot's colour from the dot to where the velocity takes them in
  `velocity_seconds`, converted to the radar's pitch units, under the dots;
  none for a NaN row or without `velocities`. Drawing stays stateless: the
  radar takes the velocities, it does not fit them from `history`, which
  holds only earlier frames while `velocities` fits a window centred on the
  frame;
  `draw_points(xy, colors=None, radius=None, image=None)` draws arbitrary pitch
  points (e.g. StatsBomb positions). Radii and line thickness are at least
  1 pixel (`None`: scaled with `width_px`), checked by the constructor and,
  for a `radius` override, by `draw_points`;
  `tv.viz.overlay(frame, image, position=..., width_fraction=..., alpha=...)` pastes it onto a frame;
  `tv.viz.check_overlay(...)` checks those settings without a frame.
* `draw_space_control(image, space_control, pitch_to_image, team_colors=TEAM_COLORS,
  alpha=0.5)` → a copy of a top-down image (radar or bird's-eye view) with
  the pitch tinted from team 1's colour (control `0`) to team 0's (`1`).
  `pitch_to_image` is the 3x3 pitch → pixel homography (pixel centres at
  integers); off the pitch the image is unchanged. A BGRA image keeps its
  alpha and is tinted only where it is not transparent.
* `warp_to_pitch(frame, homography, pitch=None, px_per_m=10.0)` → the bird's-eye
  view: the frame warped onto the whole pitch as BGRA, `105 * px_per_m` by
  `68 * px_per_m` pixels (other pitch units scaled, as on the radar), pixels
  tiling the pitch. Pitch outside the visible area, or behind the camera
  (beyond the horizon), is transparent and black; the frame centre must lie
  on the pitch side of the horizon, as in `FrameAnnotator`. Two
  `cv2.warpPerspective` calls (frame and frame-sized mask) and the horizon's
  half-plane. `pitch_to_birds_eye(pitch=None, px_per_m=10.0)` is its pitch →
  pixel homography, e.g. for `draw_space_control`.
* Colours (`ColorLike`) are hex strings, `sv.Color`s or BGR tuples or lists
  (what YAML gives).
* `draw_annotations(image, annotations, class_names=None)` draws dataset ground truth.
* `render_video(result, source, output, annotator=None, radar=None,
  overlay_position="bottom-center", overlay_width_fraction=0.25,
  overlay_alpha=0.8, overlay_padding=10, fps=None, progress=True,
  birds_eye=False, ball_carriers=None, workers=None)` → output path; `source=None` uses `result.video_path`.
  The calling thread decodes, `workers` threads draw (default half the CPUs,
  at most 4) and one thread encodes in frame order, with at most
  `2 * workers + 2` frames in flight, so memory does not grow with the video.
  The video does not depend on `workers`. The threads share the annotator and
  the radar and call them in no fixed order, which ADR 0003 allows; a subclass
  that keeps state needs `workers=1`.
  The annotator and the radar get `history=result.window(index, seconds)` for
  the longest `trail_seconds` among them, `None` without a trail; the overlay
  radar gets `frame_size=result.frame_size`. A radar with `velocity_seconds`
  gets each frame's `velocities` from `tv.analysis.velocities(result)` (its
  defaults), computed once before `output` is opened, so
  `render.radar.velocity_seconds` in a run file draws the arrows.
  `ball_carriers`, one `tracker_id` or `None` per frame of `result.frames` as
  `tv.analysis.ball_carriers` returns them (another length is a
  `ValueError`, with `birds_eye` too), gives the annotator each frame's
  `ball_carrier`. Run files cannot set it: a run computes no carriers.
  `birds_eye=True` writes the bird's-eye video: each frame is
  `radar.draw(frame_result, frame=frame, history=history, velocities=...)`,
  padded to even pixel sizes for the encoder; the annotator and overlay
  settings are not used, and `radar=False` is an error. Checks its settings and
  refuses an `output` that is the source file (same path, symlink or hard
  link) before opening anything, checks that the source video (header and
  decoded frame size) and the drawing pitch match the result, raises
  `RuntimeError` when the source lacks a result frame, and deletes the
  partial output when rendering fails. `viz.video.check_render_options(**options)`
  takes any `render_video` keyword arguments and checks the overlay settings,
  `fps`, `workers` and `birds_eye` without a radar among them, so a new `render_video`
  parameter reaches run files without edits.
* `show(images, titles=None, cols=...)`, `show_samples(dataset, split, n)`,
  `show_augmentations(dataset, transform, n)`, `plot_training(train_result)`,
  `plot_heatmap(result, team=None, smoothing=1.5)` (0: no blur), `plot_tracks(result)`, `plot_metrics(metrics)`,
  `plot_distance_histogram(distances)`.

### Run files and the CLI (`tv.run_file`, `tactifoot`)

A **run file** is YAML that says how to process video; it holds no run inputs
(video, output folder, frame range, period, team names), so one file serves
many matches.
Each section maps onto exactly one package call:

| Section | Call | Notes |
|---|---|---|
| `detector` (required) | `tv.models.load_model(type, weights, **rest)` | keys checked against `MODELS[type]` |
| `lines` | same as `detector` | absent or `null`: no line model, no homography |
| `tracker` | `tv.tracking.create_tracker(type, **rest)` | absent: `Pipeline`'s default; `null`: no tracking |
| `teams` | `TeamClassifier(**section)` | absent or `null`: no teams; `{}`: defaults; keys checked against `TeamClassifier` plus the chosen embedder's constructor |
| `pitch` | `SoccerPitch(**section)` | |
| `homography` | `HomographyEstimator(pitch, **section)` | gets the pitch built from `pitch`; keys checked against `HomographyEstimator` |
| `pipeline` | `Pipeline(**section)` | the scalar arguments (`include_classes`, `keep_masks`, ...) |
| `render.annotator` | `FrameAnnotator(pitch=result.pitch, **section)` | |
| `render.radar` | `PitchRadar(pitch=result.pitch, **section)` | `null`: no radar |
| other `render` keys | `tv.viz.render_video(...)` keyword arguments | `overlay_position`, `fps`, ... |
| `postprocess` | `POSTPROCESSES.get(type)(result, **rest)` per entry | a list, applied in order; absent, `null` or `[]`: none; keys checked against the registered function |

Backend options sit flat next to `type`:

```yaml
detector: {type: rfdetr, weights: ../models/rfdetr_football.pth, conf: 0.5, class_conf: {ball: 0.05}, size: base}
tracker: {type: bytetrack, lost_track_buffer: 30}
render: {annotator: {style: video_game}, radar: null}
postprocess: [{type: join_tracks, max_gap: 2.0}, {type: track_ball}]
```

* `tv.run_file.presets()` names the run files shipped with the package
  (`default`, `rfdetr_sam2`) and `tv.run_file.preset(name)` is one's text,
  comments included; `tactifoot init [PATH] [--preset NAME]` writes it out
  (stdout without `PATH`; an existing file is never overwritten). No weights
  ship with the package, so a preset names its checkpoints as bare file names
  (or paths) relative to the working directory.
* `tv.run_file.load(path, overrides=())` checks every key against the target's
  signature and fails with the section, the bad key and the valid keys (an
  unknown section, `type` or embedder fails too; malformed YAML is a one-line
  `ValueError`). Loading imports no torch, ultralytics, rfdetr, transformers
  or sam2.
* `RunFile.run(video, output_dir, *, render=True, **run_inputs)` is one run:
  it builds the pipeline and the render objects (constructors and
  `render_video` settings check every value before the first frame), runs
  the pipeline and exports the data files. With a `postprocess` list it then
  applies the entries in order and exports again, so the run folder holds
  the post-processed result and its record. Post-process option values are
  checked by the functions, after the pipeline: when one fails, the run
  folder keeps the pipeline's result to post-process again. Last, it renders
  `annotated.mp4` unless `render=False`. `run_inputs` are the `Pipeline.run`
  and `PipelineResult.export` arguments; it returns the `PipelineResult`.
  `RunFile.render_video(result, source, output, **options)` re-renders a
  saved result; `options` (`fps=30`, `progress=False`, `radar=False`, ...)
  take precedence over the `render` section for that call.
* A key left out is not passed, so the package default applies.
* Paths: string values starting with `./` or `../` (at any depth, lists
  included) are relative to the run file. Absolute paths and bare names such
  as `yolo11n.pt` pass through.
* **Overrides** `dotted.key=value` replace one value for one run. The value is
  YAML (`null`, `true`, `0.4`, `[player, goalkeeper]`), missing mappings are
  created (a `null` section counts as empty, so `tracker.type=sam2` works on
  `tracker: null`), and `./` / `../` paths in the value are relative to the current
  directory. Overrides are applied before the key check.
* **List overrides**: a number in the key indexes a list, and the index one
  past the end appends. With `postprocess: [{type: join_tracks}]`,
  `postprocess.0.max_gap=1.2` edits the entry,
  `postprocess.1.type=track_ball` (or `postprocess.1={type: track_ball}`)
  appends one, `postprocess.0={type: ...}` replaces it, and `postprocess=[]`
  (or `null`) drops them all for this run. A missing or `null` list is created
  by `postprocess.0...`. Any other index is an error, and dropping one entry
  means replacing the whole list (`postprocess=[{type: join_tracks}]`).

```
tactifoot [--log-level LEVEL] run RUN_FILE --video V --output-dir D
          [--start N] [--end N] [--stride N] [--period N] [--period-start S]
          [--team-names "[HOME, AWAY]"] [--carrier-max-distance R]
          [--carrier-hysteresis S] [--carrier-max-gap S] [--no-video] [--set KEY=VALUE ...]
tactifoot train MODEL --data D [--weights W] [--epochs N --batch-size N ... (one flag per TrainConfig field)]
          [--set KEY=VALUE ...]
tactifoot evaluate MODEL --weights W --data D [--split S] [--set KEY=VALUE ...]
tactifoot compare-statsbomb RUN --statsbomb S --output-dir D [--period N]
tactifoot info
```

* `run`: `run_file.load(run_file, overrides).run(video, output_dir,
  render=not --no-video, **run inputs)`. User errors (bad values, malformed
  YAML, a missing optional dependency) are reported in one line;
  `--log-level DEBUG` keeps the traceback.
* `train`: `--set` keys are `TrainConfig` fields or backend options
  (`mosaic=0.0`, `grad_accum_steps=4`); setting a key by flag and `--set` is an error.
* `evaluate`: `--set model.KEY=VALUE` goes to `load_model` (`model.device=cuda:1`,
  `model.imgsz=1280`, RF-DETR `model.resolution=...`), `--split` and the other
  `--set` keys to `model.evaluate`; setting `split` by flag and `--set` is an error.
* `compare-statsbomb`: `tv.evaluation.save_statsbomb_comparison(run, statsbomb,
  output_dir, **options)`, then one line with the matched objects and the median
  distance.
