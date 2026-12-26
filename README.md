# TactiFoot Vision

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jkeichner/TactiFootVision/blob/v0.4.0/notebooks/00_overview.ipynb)
[![PyPI](https://img.shields.io/pypi/v/tactifoot-vision)](https://pypi.org/project/tactifoot-vision/)
[![Python](https://img.shields.io/pypi/pyversions/tactifoot-vision)](https://pypi.org/project/tactifoot-vision/)
[![License](https://img.shields.io/pypi/l/tactifoot-vision)](https://github.com/jkeichner/TactiFootVision/blob/master/LICENSE)
[![CI](https://github.com/jkeichner/TactiFootVision/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/jkeichner/TactiFootVision/actions/workflows/ci.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

![TactiFoot Vision on one attacking move](https://raw.githubusercontent.com/jkeichner/TactiFootVision/master/docs/media/tactifoot_promo.avif)

TactiFoot Vision turns football match video into tactical data. It finds and follows every player and the ball, works out who plays for which team, and maps the action onto the pitch in metres.

- **Data:** load, convert, split and augment annotated football datasets.
- **Models:** train and evaluate YOLO and RF-DETR detectors and the pitch line model through one interface.
- **Pipeline:** detection, tracking, team classification, and a homography fitted to the painted pitch markings.
- **Output:** tracks, StatsBomb-style freeze frames, annotated video and a tactical radar.

## Quick start

To see the whole workflow without installing anything, open the overview
notebook in Google Colab (the badge above). It downloads an open demo match,
trains a player detector for a few minutes, tracks the players and draws the
tactical map.

To use the package on your own footage, install it from PyPI (Python 3.13):

```bash
pip install tactifoot-vision
```

```python
import tactifoot_vision as tv
from tactifoot_vision.enums import EmbedderType, ModelType

pipeline = tv.Pipeline(
    detector=tv.load_model(ModelType.YOLO, "models/detector_yolo11l.pt"),
    line_model=tv.load_model(ModelType.LINES, "models/pitch_lines.pt"),
    team_classifier=tv.teams.TeamClassifier(EmbedderType.SIGLIP),
)
result = pipeline.run("match.mp4")
result = tv.pipeline.smooth_homographies(result)  # steadier pitch positions
tv.viz.render_video(result, "match.mp4", "annotated.mp4")
```

The package ships without weights. The [training notebook](https://github.com/jkeichner/TactiFootVision/blob/master/notebooks/03_training_and_evaluation.ipynb)
shows how to train the detector and the pitch line model.

The same pipeline runs from the command line:

```bash
tactifoot init pipeline.yaml   # a commented run file to edit
tactifoot run pipeline.yaml --video match.mp4 --output-dir outputs/match
```

## Contributing

```bash
git clone https://github.com/jkeichner/TactiFootVision.git && cd TactiFootVision
uv sync                 # the package, its dev tools and the notebook kernel
uv run pytest -q        # the fast suite
```

The notebooks are generated from `notebooks/build/`; the examples expect local
data and weights. See the [notebooks README](https://github.com/jkeichner/TactiFootVision/blob/master/notebooks/README.md).

## Learn more

- **[Notebooks](https://github.com/jkeichner/TactiFootVision/blob/master/notebooks/README.md):** executed walkthroughs of every module, from data to visualisation. Each opens in Colab; start with `00_overview`.
- **[Architecture](https://github.com/jkeichner/TactiFootVision/blob/master/docs/ARCHITECTURE.md):** modules, interfaces, run files and the CLI.
- **[Pitch homography](https://github.com/jkeichner/TactiFootVision/blob/master/docs/adr/0005-the-homography-is-one-joint-fit-to-a-line-network.md):** how frames are mapped onto the pitch, with accuracy figures and known limits.
- **[Examples](https://github.com/jkeichner/TactiFootVision/tree/master/examples):** runnable scripts for each area and the CLI.
