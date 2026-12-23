"""Model backends: registry, class-name mapping, output conversion and (with -m model) real weights."""

import copy
import inspect
import logging
import os
import subprocess
import sys
import typing
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import supervision as sv

import tactifoot_vision as tv
from tactifoot_vision.enums import ModelType
from tactifoot_vision.models import (
    MODELS,
    RFDETRDetector,
    TrainResult,
    YOLODetector,
    available_models,
)
from tactifoot_vision.models import ultralytics as ultralytics_backend
from tactifoot_vision.models.rfdetr import (
    _check_architecture,
    _check_train_options,
    _final_metrics,
    _infer_size,
    _label_names,
    _read_log,
    _rfdetr_device,
)
from tactifoot_vision.models.ultralytics import _read_results_csv, _standard_metrics
from tactifoot_vision.utils import next_run_dir

ROOT = Path(__file__).resolve().parents[1]
FOOTBALL = ROOT / "data" / "datasets" / "football_yolo"
FOOTBALL_CLASSES = ["ball", "goalkeeper", "player", "referee"]


# ------------------------------------------------------------------ registry
def test_backends_are_registered():
    assert {"yolo", "rfdetr", "lines"} <= set(available_models())
    assert "yolo_pose" not in available_models()
    assert MODELS.get("yolo") is YOLODetector
    assert MODELS.get("rfdetr") is RFDETRDetector
    assert YOLODetector.task is tv.data.Task.DETECT
    assert RFDETRDetector.task is tv.data.Task.DETECT


def test_importing_models_skips_heavy_libraries():
    code = (
        "import sys, tactifoot_vision.models, tactifoot_vision.evaluation; "
        "print([m for m in ('torch', 'ultralytics', 'rfdetr') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_rfdetr_rejects_unknown_size_before_loading():
    with pytest.raises(ValueError, match="Unknown RF-DETR size 'huge'"):
        RFDETRDetector(size="huge", device="cpu")


# --------------------------------------------------------- RF-DETR class ids
COCO = {1: "person", 2: "bicycle", 3: "car"}


def test_rfdetr_labels_of_coco_weights_are_coco_ids():
    assert _label_names({"num_classes": 2}, COCO) == COCO


def test_rfdetr_labels_of_zero_based_export():
    # Our to_coco export (and the legacy football checkpoint): ids 0..C-1.
    args = {"num_classes": 4, "class_names": FOOTBALL_CLASSES}
    assert _label_names(args, COCO) == dict(enumerate(FOOTBALL_CLASSES))


def test_rfdetr_labels_of_roboflow_export_skip_the_none_category():
    # Roboflow: category 0 is the "none" parent, classes follow with ids 1..C.
    args = {"num_classes": 5, "class_names": FOOTBALL_CLASSES}
    assert _label_names(args, COCO) == {
        i + 1: n for i, n in enumerate(FOOTBALL_CLASSES)
    }


def test_rfdetr_labels_given_as_mapping():
    assert _label_names({"class_names": {"3": "ball"}}, COCO) == {3: "ball"}


NANO = {
    "encoder": "dinov2_windowed_small",
    "hidden_dim": 256,
    "dec_layers": 2,
    "patch_size": 16,
    "out_feature_indexes": [3, 6, 9, 12],
    "projector_scale": ["P4"],
    "resolution": 384,
}
MEDIUM = NANO | {"dec_layers": 4, "resolution": 576}
LARGE_LEGACY = NANO | {
    "encoder": "dinov2_windowed_base",
    "hidden_dim": 384,
    "dec_layers": 3,
    "patch_size": 14,
    "out_feature_indexes": [2, 5, 8, 11],
    "projector_scale": ["P3", "P5"],
    "resolution": 560,
}


@pytest.mark.parametrize(
    ("args", "size"),
    [
        (NANO, "nano"),
        (MEDIUM, "medium"),
        # Large is medium at a higher resolution; new checkpoints name their class.
        (MEDIUM | {"resolution": 704}, "large"),
        (MEDIUM | {"resolution": 640, "model_name": "RFDETRLarge"}, "large"),
        (MEDIUM | {"resolution": 704, "model_name": "RFDETRMedium"}, "medium"),
        (LARGE_LEGACY, "large-legacy"),
    ],
)
def test_rfdetr_size_is_read_from_the_checkpoint(args, size):
    pytest.importorskip("rfdetr")
    assert _infer_size(args, "mine.pth") == size


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("rf-detr-nano.pth", "nano"),
        ("rf-detr-large.pth", "large-legacy"),
        ("rf-detr-large-2026.pth", "large"),
        ("my-large-legacy.pth", "large-legacy"),
        ("mine.pth", "base"),
    ],
)
def test_rfdetr_size_without_a_recorded_architecture_is_in_the_name(name, size):
    pytest.importorskip("rfdetr")
    assert _infer_size({}, name) == size


def test_rfdetr_old_large_checkpoint_as_large_names_the_right_size():
    pytest.importorskip("rfdetr")
    with pytest.raises(ValueError, match="pass size='large-legacy'"):
        _check_architecture(LARGE_LEGACY, "large", Path("mine.pth"))


@pytest.mark.parametrize("layout", ["rfdetr 1.3", "rfdetr 1.13"])
def test_rfdetr_loads_a_checkpoint_named_without_a_folder(
    layout, tmp_path, monkeypatch
):
    """rfdetr would look for a bare name in its own cache. Its checkpoints held
    everything in ``args`` once; now the architecture is in ``model_config``."""
    rfdetr = pytest.importorskip("rfdetr")
    import torch

    built = {}
    monkeypatch.setattr(rfdetr, "RFDETRNano", lambda **options: built.update(options))
    trained = {"class_names": ["ball", "player"]}
    model = NANO | {"num_classes": 2, "resolution": 448}
    torch.save(
        {"args": SimpleNamespace(**trained, **model)}
        if layout == "rfdetr 1.3"
        else {"args": trained, "model_config": model, "model_name": "RFDETRNano"},
        tmp_path / "mine.pth",
    )
    monkeypatch.chdir(tmp_path)
    detector = RFDETRDetector("mine.pth", device="cpu")
    assert built["pretrain_weights"] == str(tmp_path / "mine.pth")
    assert built["resolution"] == 448
    assert (detector.size, detector.class_names) == ("nano", ["ball", "player"])


def test_rfdetr_device_names():
    assert _rfdetr_device("cuda:0") == "cuda"
    assert _rfdetr_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        _rfdetr_device("cuda:1")


def test_next_run_dir_never_reuses_a_run_unless_asked(tmp_path):
    first = next_run_dir(tmp_path / "run")
    second = next_run_dir(tmp_path / "run")
    assert (first.name, second.name) == ("run", "run2")
    assert second.is_dir()
    assert next_run_dir(tmp_path / "run", exist_ok=True) == first


def test_rfdetr_rejects_unknown_training_options():
    pytest.importorskip("rfdetr")
    _check_train_options({"grad_accum_steps": 4, "warmup_epochs": 1})
    with pytest.raises(ValueError, match="epoch"):
        _check_train_options({"epoch": 5})


def test_ultralytics_metrics_use_the_shared_keys():
    raw = {
        "metrics/precision(B)": 0.5,
        "metrics/mAP50-95(B)": 0.25,
        "metrics/mAP50(M)": 0.75,
        "val/box_loss": 1.0,
        "fitness": 0.3,
    }
    assert _standard_metrics(raw) == {
        "precision": 0.5,
        "map50_95": 0.25,
        "mask_map50": 0.75,
    }


# ------------------------------------------------------------ RF-DETR history
def _write_log(path: Path, *epochs: tuple[float, float]) -> None:
    """RF-DETR's ``metrics.csv``: validation and training of an epoch on separate
    lines, and one more for the test after the last epoch."""
    names = ["mAP_50_95", "mAP_50", "mAP_75"]
    scores = [f"val/{n}" for n in names] + [f"val/ema_{n}" for n in names]
    rows = [",".join(["epoch", "step", "train/loss", *scores, "test/mAP_50_95"])]
    for epoch, (regular, ema) in enumerate(epochs):
        values = [round(m + d, 3) for m in (regular, ema) for d in (0, 0.2, 0.1)]
        rows.append(",".join(map(str, [epoch, 4, "", *values, ""])))
        rows.append(f"{epoch},4,{1 / (epoch + 1)}" + "," * 7)
    rows.append(f"{len(epochs)},4" + "," * 8 + "0.9")
    path.write_text("\n".join(rows) + "\n")


def _write_best(path: Path, epoch: int, source: str) -> Path:
    """What RF-DETR's ``checkpoint_best_total.pth`` says about where it is from."""
    import torch

    progress = {"epoch_progress": {"current": {"completed": epoch}}}
    torch.save({"loops": {"fit_loop": progress}, "best_total_source": source}, path)
    return path


def test_rfdetr_log_becomes_history_and_best_metrics(tmp_path):
    log = tmp_path / "metrics.csv"
    _write_log(log, (0.3, 0.2), (0.4, 0.5))
    history = _read_log(log)
    assert list(history["epoch"]) == [1, 2]  # 1-based like Ultralytics
    assert list(history["train/loss"]) == [1.0, 0.5]
    assert list(history["val/mAP_50_95"]) == [0.3, 0.4]
    assert "test/mAP_50_95" not in history

    best = tmp_path / "checkpoint_best_total.pth"
    metrics = _final_metrics(history, _write_best(best, 2, "ema"))
    assert metrics == pytest.approx({"map50_95": 0.5, "map50": 0.7, "map75": 0.6})
    # Options such as best_model_metric="mar" may keep an epoch with a lower mAP.
    metrics = _final_metrics(history, _write_best(best, 1, "regular"))
    assert metrics == pytest.approx({"map50_95": 0.3, "map50": 0.5, "map75": 0.4})


def test_rfdetr_best_epoch_before_a_resume_has_no_metrics(tmp_path):
    log = tmp_path / "metrics.csv"
    _write_log(log, (0.3, 0.2))
    history = _read_log(log).assign(epoch=[5])
    best = _write_best(tmp_path / "checkpoint_best_total.pth", 3, "regular")
    assert _final_metrics(history, best) == {}


def test_rfdetr_checkpoint_of_an_unknown_epoch_only_costs_the_metrics(tmp_path, caplog):
    import torch

    log = tmp_path / "metrics.csv"
    _write_log(log, (0.3, 0.2))
    best = _write_best(tmp_path / "checkpoint_best_total.pth", 1, "regular")
    torch.save({"loops": {}}, best)  # as if a later rfdetr kept the epoch elsewhere
    assert _final_metrics(_read_log(log), best) == {}
    assert "no 'fit_loop' in it" in caplog.text


def test_rfdetr_log_without_the_map_only_costs_the_metrics(tmp_path, caplog):
    log = tmp_path / "metrics.csv"
    _write_log(log, (0.3, 0.2))
    history = _read_log(log).drop(columns="val/ema_mAP_50_95")
    best = _write_best(tmp_path / "checkpoint_best_total.pth", 1, "ema")
    assert _final_metrics(history, best) == {}
    assert "val/ema_mAP_50_95" in caplog.text


def test_rfdetr_metrics_skip_an_epoch_without_validation(tmp_path):
    log = tmp_path / "metrics.csv"
    _write_log(log, (0.3, 0.2), (0.4, 0.5))
    history = _read_log(log)
    history.loc[1, "val/ema_mAP_50_95"] = np.nan
    best = _write_best(tmp_path / "checkpoint_best_total.pth", 3, "ema")
    assert _final_metrics(history, best)["map50_95"] == pytest.approx(0.2)


# ------------------------------------------------------- Ultralytics helpers
def test_ultralytics_results_csv_columns_are_stripped(tmp_path):
    csv = tmp_path / "results.csv"
    csv.write_text("   epoch,  metrics/mAP50(B)\n1,0.5\n")
    history = _read_results_csv(csv)
    assert list(history.columns) == ["epoch", "metrics/mAP50(B)"]
    with pytest.raises(RuntimeError, match="without writing"):
        _read_results_csv(tmp_path / "missing.csv")


# ---------------------------------------------- training with fake backends
def _tiny_dataset(tmp_path: Path) -> tv.Dataset:
    samples = []
    for i in range(3):
        path = tmp_path / "src" / f"img{i}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.full((48, 64, 3), 100, np.uint8))
        annotations = tv.data.Annotations(boxes=[[1, 2, 30, 40]], class_ids=[0])
        samples.append(tv.data.Sample(path, 64, 48, annotations))
    return tv.Dataset(
        tv.data.Task.DETECT, ["player"], {"train": samples[:2], "valid": samples[2:]}
    )


class _FakeYOLO:
    """Trains like Ultralytics 8.4: runs the trainer callbacks of two-batch
    epochs, appending one row per epoch to ``results.csv`` before
    "on_fit_epoch_end", then validates best.pt past the last epoch.

    ``epochs`` are planned and ``epochs_run`` run (fewer: an early stop);
    ``start_epoch`` resumes; ``later_batches`` changes the loader after the
    first epoch (Ultralytics' out-of-memory retry); ``fail`` raises after the
    first batch; ``write_csv=False`` leaves no history.
    """

    start_epoch, epochs, epochs_run, later_batches = 0, 1, 1, 2
    fail, write_csv = False, True

    def __init__(self):
        self.callbacks = {}

    def add_callback(self, event, callback):
        self.callbacks.setdefault(event, []).append(callback)

    def _run(self, event, trainer):
        for callback in self.callbacks.get(event, []):
            callback(trainer)

    def train(self, **args):
        import logging

        import torch

        save_dir = Path(args["project"]) / args["name"]
        csv = save_dir / "results.csv"
        csv.unlink(missing_ok=True)
        trainer = SimpleNamespace(
            epochs=self.start_epoch + self.epochs,
            start_epoch=self.start_epoch,
            train_loader=[0, 1],
            tloss=None,
            metrics={},
            csv=csv,
        )
        self._run("on_train_start", trainer)  # before the trainer has an epoch
        for epoch in range(self.start_epoch, self.start_epoch + self.epochs_run):
            trainer.epoch = epoch
            if epoch > self.start_epoch:
                trainer.train_loader = list(range(self.later_batches))
            self._run("on_train_epoch_start", trainer)
            for batch in range(len(trainer.train_loader)):
                # A running mean per loss, tensors as values.
                loss = 3.0 - batch
                trainer.tloss = {"box": torch.tensor(loss), "cls": torch.tensor(0.5)}
                self._run("on_train_batch_end", trainer)
                if self.fail:
                    raise RuntimeError("CUDA out of memory")
            # What Ultralytics' own log (and its bars) would print at.
            self.log_level = logging.getLogger("ultralytics").getEffectiveLevel()
            if self.write_csv:
                if not csv.is_file():
                    csv.write_text("epoch,train/box_loss,metrics/mAP50(B)\n")
                with csv.open("a") as fh:
                    fh.write(f"{epoch + 1},2.0,0.7\n")
            trainer.metrics = {
                "metrics/mAP50(B)": 0.7,
                "metrics/mAP50(M)": 0.4,
            }  # a mask metric after it is not shown
            self._run("on_fit_epoch_end", trainer)
        trainer.epoch += 1  # the final validation of best.pt, past the last epoch
        self._run("on_fit_epoch_end", trainer)
        trainer.epoch -= 1
        self._run("on_train_end", trainer)
        if not csv.is_file():  # TrainResult needs a history
            csv.write_text("epoch,metrics/mAP50-95(B)\n1,0.5\n")
        (save_dir / "weights").mkdir(exist_ok=True)
        (save_dir / "weights" / "best.pt").write_bytes(b"")
        self.trainer = SimpleNamespace(
            save_dir=save_dir, metrics={"metrics/mAP50-95(B)": 0.5}
        )


class _FakeRFDETR:
    """Trains like RF-DETR: leaves ``metrics.csv`` and the best checkpoint."""

    model_config = SimpleNamespace(patch_size=16, num_windows=2)
    keeps_a_best_epoch = True
    runs = 0

    def train(self, **kwargs):
        run_dir = Path(kwargs["output_dir"])
        assert not (run_dir / "metrics.csv").exists()
        _write_log(run_dir / "metrics.csv", (0.3, 0.2))
        if self.keeps_a_best_epoch:
            best = _write_best(run_dir / "checkpoint_best_total.pth", 1, "regular")
            self.runs += 1
            os.utime(best, (self.runs, self.runs))  # runs here can share a clock tick


@pytest.fixture
def fake_yolo(monkeypatch) -> YOLODetector:
    monkeypatch.setattr(YOLODetector, "_load", lambda self, weights: None)
    model = YOLODetector(device="cpu")
    model._yolo = _FakeYOLO()
    return model


@pytest.fixture
def fake_rfdetr(monkeypatch) -> RFDETRDetector:
    pytest.importorskip("rfdetr")
    monkeypatch.setattr(RFDETRDetector, "_load", lambda self, weights: None)
    model = RFDETRDetector(size="base", device="cpu")
    model._rf = _FakeRFDETR()
    return model


@pytest.mark.parametrize("backend", ["fake_yolo", "fake_rfdetr"])
def test_rerunning_into_the_same_run_folder_starts_a_fresh_history(
    backend, tmp_path, request
):
    model = request.getfixturevalue(backend)
    dataset = _tiny_dataset(tmp_path)
    options = {"output_dir": tmp_path / "runs", "exist_ok": True, "amp": False}
    if backend == "fake_rfdetr":
        options.pop("amp")
    first = model.train(dataset, **options)
    second = model.train(dataset, **options)
    assert first.run_dir == second.run_dir
    assert len(first.history) == len(second.history) == 1


def test_rfdetr_never_returns_the_checkpoint_of_an_earlier_run(fake_rfdetr, tmp_path):
    dataset = _tiny_dataset(tmp_path)
    options = {"output_dir": tmp_path / "runs", "exist_ok": True}
    fake_rfdetr.train(dataset, **options)
    fake_rfdetr._rf.keeps_a_best_epoch = False  # as with skip_best_epochs >= epochs
    with pytest.raises(RuntimeError, match="without writing .*checkpoint_best_total"):
        fake_rfdetr.train(dataset, **options)


@pytest.mark.filterwarnings("ignore:.*CUDA is not available:UserWarning")
def test_rfdetr_predicts_with_a_compiled_copy_on_cuda_until_it_trains(
    fake_rfdetr, tmp_path
):
    image = np.zeros((48, 64, 3), np.uint8)
    network, eager, copies = fake_rfdetr._rf, _ThresholdingRFDETR(), []
    network.predict = eager.predict

    def inference():
        copies.append(_ThresholdingRFDETR())
        return copies[-1]

    def calls():
        return [len(eager.thresholds), *(len(copy.thresholds) for copy in copies)]

    network.inference = inference
    fake_rfdetr._class_names = list(FOOTBALL_CLASSES)
    fake_rfdetr._label_to_index = np.arange(len(FOOTBALL_CLASSES))
    fake_rfdetr(image)
    assert calls() == [1]  # on the CPU the network itself predicts
    for device in ("cuda", "cuda:0", "0"):
        fake_rfdetr.device = device
        fake_rfdetr(image)
    assert calls() == [1, 3]  # one copy, made by the first call
    fake_rfdetr.compile = False
    fake_rfdetr(image)
    assert calls() == [2, 3]
    fake_rfdetr.compile = True
    fake_rfdetr.device = "cpu"  # where the fake trains
    fake_rfdetr.train(_tiny_dataset(tmp_path), output_dir=tmp_path / "runs")
    fake_rfdetr.device = "cuda"
    fake_rfdetr(image)
    assert calls() == [2, 3, 1]  # the first copy had the weights from before


class _RecordingBar:
    """Stands in for tqdm: what the training bar was told."""

    def __init__(self, total, **kwargs):
        self.total, self.n, self.postfix, self.closed = total, 0, "", False

    def update(self, n):
        self.n += n

    def refresh(self):
        pass

    def set_postfix_str(self, text, refresh=True):
        self.postfix = text

    def close(self):
        self.closed = True


@pytest.fixture
def bars(monkeypatch):
    made = []

    def bar(total, **kwargs):
        made.append(_RecordingBar(total, **kwargs))
        return made[-1]

    monkeypatch.setattr(ultralytics_backend, "tqdm", bar)
    return made


def test_ultralytics_training_shows_one_bar_in_place_of_its_log(
    fake_yolo, tmp_path, bars
):
    import ultralytics  # noqa: F401  (its import sets its logger's level)

    level = logging.getLogger("ultralytics").level
    dataset = _tiny_dataset(tmp_path)
    fake_yolo.train(dataset, output_dir=tmp_path / "runs", exist_ok=True)
    [bar] = bars
    assert (bar.total, bar.n, bar.closed) == (2, 2, True)
    assert bar.postfix == "epoch 1/1, loss 2.500, val mAP50 0.700"  # the box metric
    assert fake_yolo._yolo.log_level == logging.WARNING  # Ultralytics' log is quiet
    assert logging.getLogger("ultralytics").level == level  # restored
    assert all(not callbacks for callbacks in fake_yolo._yolo.callbacks.values())

    fake_yolo.train(
        dataset, output_dir=tmp_path / "runs", exist_ok=True, progress=False
    )
    assert len(bars) == 1 and fake_yolo._yolo.log_level == logging.INFO


def test_the_training_bar_never_makes_ultralytics_louder(fake_yolo, tmp_path, bars):
    log = logging.getLogger("ultralytics")
    level = log.level
    log.setLevel(logging.ERROR)  # what YOLO_VERBOSE=False sets
    try:
        fake_yolo.train(_tiny_dataset(tmp_path), output_dir=tmp_path / "runs")
        assert fake_yolo._yolo.log_level == logging.ERROR
        assert log.level == logging.ERROR
    finally:
        log.setLevel(level)


@pytest.mark.parametrize(
    ("run", "total", "postfix"),
    [
        ({"start_epoch": 4}, 2, "epoch 5/5"),  # resumed: one epoch left
        ({"epochs": 3, "epochs_run": 1}, 2, "epoch 1/3"),  # stopped early: full
        ({"epochs": 2, "epochs_run": 2, "later_batches": 4}, 6, "epoch 2/2"),
    ],
)
def test_the_training_bar_counts_the_batches_the_run_has(
    fake_yolo, tmp_path, bars, run, total, postfix
):
    for name, value in run.items():
        setattr(fake_yolo._yolo, name, value)
    fake_yolo.train(_tiny_dataset(tmp_path), output_dir=tmp_path / "runs")
    [bar] = bars
    assert (bar.total, bar.n, bar.closed) == (total, total, True)
    assert bar.postfix.startswith(postfix)


def test_a_failed_training_restores_the_log_and_leaves_no_callbacks(
    fake_yolo, tmp_path, bars
):
    import ultralytics  # noqa: F401  (its import sets its logger's level)

    level = logging.getLogger("ultralytics").level
    fake_yolo._yolo.fail = True
    with pytest.raises(RuntimeError, match="out of memory"):
        fake_yolo.train(_tiny_dataset(tmp_path), output_dir=tmp_path / "runs")
    [bar] = bars
    assert bar.closed and bar.n < bar.total  # tqdm shows an unfinished bar
    assert logging.getLogger("ultralytics").level == level
    assert all(not callbacks for callbacks in fake_yolo._yolo.callbacks.values())


def test_in_a_notebook_the_training_curves_are_redrawn_each_epoch(
    fake_yolo, tmp_path, monkeypatch
):
    shown = []

    class Handle:
        def update(self, image):
            shown.append(("update", image))

    def display(image, display_id):
        shown.append(("display", image))
        return Handle()

    monkeypatch.setattr("IPython.display.display", display)
    monkeypatch.setattr(ultralytics_backend, "_in_notebook", lambda: True)
    fake_yolo.train(_tiny_dataset(tmp_path), output_dir=tmp_path / "runs")
    # After the epoch, then again after the final validation of best.pt.
    assert [kind for kind, _ in shown] == ["display", "update"]
    # A transparent PNG (a notebook's figure format may be JPEG), shown as an
    # <img> whose inline style beats Colab's white background in dark mode.
    for _, image in shown:
        assert image._repr_png_().startswith(b"\x89PNG")
        html = image._repr_html_()
        assert html.startswith('<img src="data:image/png;base64,')
        assert "background: transparent" in html and "max-width: 100%" in html
        assert repr(image) == "Training curves"  # no memory address in the notebook


def test_without_a_history_no_curves_are_drawn(fake_yolo, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "IPython.display.display", lambda *a, **k: pytest.fail("displayed")
    )
    monkeypatch.setattr(ultralytics_backend, "_in_notebook", lambda: True)
    fake_yolo._yolo.write_csv = False
    fake_yolo.train(_tiny_dataset(tmp_path), output_dir=tmp_path / "runs")


def test_outside_a_notebook_no_curves_are_drawn(fake_yolo, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "IPython.display.display", lambda *a, **k: pytest.fail("displayed")
    )
    assert not ultralytics_backend._in_notebook()  # pytest has no kernel
    fake_yolo.train(_tiny_dataset(tmp_path), output_dir=tmp_path / "runs")


def test_ultralytics_replaces_a_dangling_amp_probe_link(
    fake_yolo, tmp_path, monkeypatch
):
    cached = tmp_path / "cache" / "yolo11n.pt"
    cached.parent.mkdir()
    cached.write_bytes(b"")
    monkeypatch.setattr(ultralytics_backend, "_cached_asset", lambda name: cached)
    run_dir = tmp_path / "runs" / "yolo"
    run_dir.mkdir(parents=True)
    (run_dir / "yolo11n.pt").symlink_to(tmp_path / "gone.pt")  # an interrupted run
    fake_yolo.train(
        _tiny_dataset(tmp_path), output_dir=tmp_path / "runs", exist_ok=True
    )
    assert not (run_dir / "yolo11n.pt").is_symlink()


@pytest.mark.parametrize(
    ("backend", "options", "match"),
    [
        ("fake_yolo", {"mosiac": 0.0}, "mosiac"),
        ("fake_yolo", {"project": "elsewhere"}, "project"),
        ("fake_yolo", {"data": "other.yaml"}, "data"),
        ("fake_rfdetr", {"epoch": 5}, "epoch"),
        ("fake_rfdetr", {"dataset_dir": "elsewhere"}, "dataset_dir"),
        ("fake_yolo", {"batch": 32}, "batch.*batch_size"),
        ("fake_yolo", {"lr0": 0.01}, "lr0.*lr"),
        ("fake_rfdetr", {"num_workers": 2}, "num_workers.*workers"),
        ("fake_rfdetr", {"resolution": 448}, "resolution.*imgsz"),
        (
            "fake_rfdetr",
            {"early_stopping_patience": 3},
            "early_stopping_patience.*patience",
        ),
        ("fake_rfdetr", {"device": "cuda:1"}, "CUDA_VISIBLE_DEVICES"),
    ],
)
def test_bad_backend_options_fail_before_the_run_folder_exists(
    backend, options, match, tmp_path, request
):
    model = request.getfixturevalue(backend)
    with pytest.raises(ValueError, match=match):
        model.train(_tiny_dataset(tmp_path), output_dir=tmp_path / "runs", **options)
    assert not (tmp_path / "runs").exists()


def test_train_and_load_model_take_a_model_type_member(tmp_path, monkeypatch):
    # Typed with the enum, so an editor offers the backends (backlog 08).
    for function, parameter in ((tv.load_model, "name"), (tv.train, "model")):
        annotation = inspect.signature(function).parameters[parameter].annotation
        assert ModelType in typing.get_args(annotation), function.__name__

    def train(self, dataset, config, run_dir):
        return TrainResult(self.name, "best.pt", run_dir, pd.DataFrame(), {})

    monkeypatch.setattr(YOLODetector, "_load", lambda self, weights: None)
    monkeypatch.setattr(YOLODetector, "_train", train)
    assert isinstance(tv.load_model(ModelType.YOLO, device="cpu"), YOLODetector)
    run = tv.train(
        ModelType.YOLO,
        _tiny_dataset(tmp_path),
        output_dir=tmp_path / "runs",
        device="cpu",
    )
    assert run.model_type == "yolo" and run.run_dir.parent == tmp_path / "runs"


# ---------------------------------------------------- per-class confidence
# (class, confidence) of what a detector finds in the image, best first
FOUND = [("player", 0.6), ("player", 0.1), ("ball", 0.1), ("ball", 0.03)]


class _ThresholdingYOLO:
    """Predicts ``FOUND`` like Ultralytics, keeping what reaches ``conf``."""

    names = dict(enumerate(FOOTBALL_CLASSES))

    def __init__(self):
        self.thresholds: list[float] = []

    def predict(self, image, conf, **options):
        import torch
        from ultralytics.engine.results import Results

        self.thresholds.append(conf)
        rows = [
            [10 * i, 0, 10 * i + 5, 5, score, FOOTBALL_CLASSES.index(name)]
            for i, (name, score) in enumerate(FOUND)
            if score >= conf
        ]
        boxes = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
        return [Results(image, path="", names=self.names, boxes=boxes)]


class _ThresholdingRFDETR:
    """Predicts ``FOUND`` like RF-DETR, keeping what reaches ``threshold``."""

    def __init__(self):
        self.thresholds: list[float] = []

    def predict(self, image, threshold, *, include_source_image, antialias):
        assert antialias  # as in training
        self.thresholds.append(threshold)
        kept = [(i, n, c) for i, (n, c) in enumerate(FOUND) if c >= threshold]
        return sv.Detections(
            xyxy=np.array(
                [[10 * i, 0, 10 * i + 5, 5] for i, _, _ in kept], np.float32
            ).reshape(-1, 4),
            confidence=np.array([c for _, _, c in kept], np.float32),
            class_id=np.array([FOOTBALL_CLASSES.index(n) for _, n, _ in kept], int),
        )


def _load_thresholding_yolo(self, weights):
    self._yolo = _ThresholdingYOLO()


def _load_thresholding_rfdetr(self, weights):
    self._rf = _ThresholdingRFDETR()
    self._class_names = list(FOOTBALL_CLASSES)
    self._label_to_index = np.arange(len(FOOTBALL_CLASSES))


@pytest.fixture(params=["yolo", "rfdetr"])
def thresholding_detector(request, monkeypatch):
    """A registered detector class whose backend predicts ``FOUND``."""
    model = MODELS.get(request.param)
    load = {"yolo": _load_thresholding_yolo, "rfdetr": _load_thresholding_rfdetr}
    monkeypatch.setattr(model, "_load", load[request.param])
    return model


def _backend_thresholds(model) -> list[float]:
    return (model._yolo if isinstance(model, YOLODetector) else model._rf).thresholds


def test_class_conf_keeps_weak_balls_and_drops_weak_players(thresholding_detector):
    model = thresholding_detector(device="cpu", conf=0.25, class_conf={"ball": 0.05})
    detections = model.predict(np.zeros((48, 64, 3), np.uint8))
    names = detections.data["class_name"].tolist()
    assert list(zip(names, detections.confidence.tolist(), strict=True)) == [
        ("player", pytest.approx(0.6)),
        ("ball", pytest.approx(0.1)),
    ]
    # the backend is asked once, at the lowest threshold
    assert _backend_thresholds(model) == [0.05]


def test_without_class_conf_one_threshold_applies(thresholding_detector):
    model = thresholding_detector(device="cpu", conf=0.25)
    detections = model.predict(np.zeros((48, 64, 3), np.uint8))
    assert detections.data["class_name"].tolist() == ["player"]
    assert _backend_thresholds(model) == [0.25]


@pytest.mark.parametrize(
    ("class_conf", "match"),
    [
        ({"ball": 1.5}, r"class_conf\['ball'\] must be in \[0, 1\], got 1.5"),
        ({"bal": 0.05}, "Unknown class 'bal' in class_conf.*ball, goalkeeper"),
    ],
)
def test_class_conf_is_checked(thresholding_detector, class_conf, match):
    with pytest.raises(ValueError, match=match):
        thresholding_detector(device="cpu", class_conf=class_conf)


def test_class_conf_is_checked_again_after_training(tmp_path, monkeypatch):
    def load(self, weights):
        self._yolo = _ThresholdingYOLO()
        if weights == "retrained.pt":  # trained without a ball class
            self._yolo.names = {0: "player"}

    def train(self, dataset, config, run_dir):
        return TrainResult(self.name, "retrained.pt", run_dir, pd.DataFrame(), {})

    monkeypatch.setattr(YOLODetector, "_load", load)
    monkeypatch.setattr(YOLODetector, "_train", train)
    model = YOLODetector(device="cpu", class_conf={"ball": 0.05})
    with pytest.raises(ValueError, match="Unknown class 'ball' in class_conf"):
        model.train(_tiny_dataset(tmp_path), output_dir=tmp_path / "runs", amp=False)


def test_repr_shows_class_conf_only_when_set(thresholding_detector):
    assert "class_conf" not in repr(thresholding_detector(device="cpu"))
    model = thresholding_detector(device="cpu", class_conf={"ball": 0.05})
    assert "class_conf={'ball': 0.05}" in repr(model)


# ------------------------------------------------- resized input
class _FakeResizePredictor:
    """Ultralytics-like: records the image it gets and answers in that image's pixels."""

    names = {0: "player"}
    overrides = {"imgsz": 32}  # the size the checkpoint was trained at

    def __init__(self):
        import torch

        self.model = torch.nn.Module()
        self.images, self.calls = [], []

    def predict(self, image, **options):
        import torch
        from ultralytics.engine.results import Results

        self.images.append(image)
        self.calls.append(options)
        boxes = torch.tensor([[4.0, 8.0, 12.0, 16.0, 0.9, 0.0]])
        return [Results(image, path="frame", names=self.names, boxes=boxes)]


def _ultralytics_with(monkeypatch, cls, predictor, **options):
    monkeypatch.setattr(
        cls, "_load", lambda self, weights: setattr(self, "_yolo", predictor)
    )
    return cls(device="cpu", **options)


def _detector_with(monkeypatch, predictor, **options):
    predictor.names = dict(enumerate(FOOTBALL_CLASSES))
    return _ultralytics_with(monkeypatch, YOLODetector, predictor, **options)


def test_the_letterbox_gives_ultralytics_the_frame_unchanged(monkeypatch):
    predictor = _FakeResizePredictor()
    model = _detector_with(monkeypatch, predictor)
    frame = np.zeros((48, 64, 3), np.uint8)
    detections = model(frame)
    assert predictor.images[-1] is frame and "imgsz" not in predictor.calls[-1]
    np.testing.assert_allclose(detections.xyxy, [[4, 8, 12, 16]])


@pytest.mark.parametrize(
    ("device", "options", "exported", "quantize"),
    [
        ("cuda", {}, False, 16),
        ("cuda:1", {}, False, 16),
        ("cuda", {"fp16": False}, False, None),
        ("cpu", {}, False, None),
        ("cuda", {}, True, None),
    ],
)
def test_yolo_predicts_in_fp16_on_cuda_only(
    monkeypatch, device, options, exported, quantize
):
    predictor = _FakeResizePredictor()
    if (
        exported
    ):  # Ultralytics then holds the path, and its boxes have no float32 decode
        predictor.model = "detector.torchscript"
    model = _detector_with(monkeypatch, predictor, **options)
    model.device = device
    model(np.zeros((48, 64, 3), np.uint8))
    assert predictor.calls[-1].get("quantize") == quantize


def test_boxes_of_an_fp16_network_keep_fractions_of_a_pixel(tmp_path):
    """Decoded in fp16, a coordinate past 1024 is a whole number of pixels."""
    import torch
    from ultralytics import YOLO

    torch.manual_seed(0)
    # The smallest YOLO: one convolution to a grid of 8 px cells, and the head.
    (tmp_path / "tiny.yaml").write_text(
        "nc: 2\nbackbone: [[-1, 1, Conv, [8, 3, 8]]]\nhead: [[[0], 1, Detect, [nc]]]\n"
    )
    YOLO(tmp_path / "tiny.yaml").save(tmp_path / "detector.pt")

    def centres(network, dtype):
        network = copy.deepcopy(network).eval().to(dtype)
        with torch.inference_mode():
            image = 50 * torch.randn(1, 3, 32, 1280, generator=torch.manual_seed(0))
            return network(image.to(dtype))[0][0, 0].float().numpy()

    plain = YOLO(tmp_path / "detector.pt").model
    ours = YOLODetector(tmp_path / "detector.pt", device="cpu")._yolo.model
    exact = centres(plain, torch.float32)
    right = exact > 1030
    assert np.abs(exact[right] - exact[right].round()).max() > 0.3
    assert (centres(plain, torch.float16)[right] % 1 == 0).all()
    np.testing.assert_allclose(centres(ours, torch.float16), exact, atol=0.1)
    np.testing.assert_array_equal(centres(ours, torch.float32), exact)


@pytest.mark.parametrize("recorded", [None, [640, 384]])
def test_square_needs_a_square_training_size(monkeypatch, recorded):
    predictor = _FakeResizePredictor()
    model = _detector_with(monkeypatch, predictor, resize="square")
    predictor.overrides = {} if recorded is None else {"imgsz": recorded}
    with pytest.raises(
        ValueError, match="resize='square' needs a square training size"
    ):
        model(np.zeros((48, 64, 3), np.uint8))
    predictor.overrides = {"imgsz": [32, 32]}
    assert len(model(np.zeros((48, 64, 3), np.uint8))) == 1


def test_square_pads_to_a_centred_grey_square(monkeypatch):
    # Ultralytics trains on images letterboxed onto a square canvas; a 64 x 48
    # frame becomes a 64 x 64 canvas with 8 grey rows above and below it.
    predictor = _FakeResizePredictor()
    model = _detector_with(monkeypatch, predictor, resize="square")
    frame = np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8)
    model(frame)
    canvas = predictor.images[-1]
    assert canvas.shape == (64, 64, 3) and canvas.dtype == np.uint8
    np.testing.assert_array_equal(canvas[8:56], frame)
    assert (canvas[:8] == 114).all() and (canvas[56:] == 114).all()
    assert predictor.calls[-1]["imgsz"] == 32  # the training size


def test_square_pads_a_portrait_frame_left_and_right(monkeypatch):
    predictor = _FakeResizePredictor()
    model = _detector_with(monkeypatch, predictor, resize="square", imgsz=16)
    frame = np.full((65, 50, 3), 7, np.uint8)  # odd padding: 7 columns left, 8 right
    detections = model(frame)
    canvas = predictor.images[-1]
    assert canvas.shape == (65, 65, 3) and predictor.calls[-1]["imgsz"] == 16
    assert (canvas[:, :7] == 114).all() and (canvas[:, 57:] == 114).all()
    assert (canvas[:, 7:57] == 7).all()
    np.testing.assert_allclose(detections.xyxy, [[-3, 8, 5, 16]])


def test_square_moves_detection_boxes_back(monkeypatch):
    predictor = _FakeResizePredictor()
    predictor.names = dict(enumerate(FOOTBALL_CLASSES))
    model = _ultralytics_with(monkeypatch, YOLODetector, predictor, resize="square")
    detections = model(np.zeros((48, 64, 3), np.uint8))
    np.testing.assert_allclose(detections.xyxy, [[4, 0, 12, 8]])


def test_resize_is_checked(monkeypatch):
    with pytest.raises(
        ValueError, match="Unknown resize 'stretch'. Available: letterbox, square"
    ):
        _ultralytics_with(
            monkeypatch, YOLODetector, _FakeResizePredictor(), resize="stretch"
        )


# ======================================================= real weights / GPU
@pytest.fixture(scope="module")
def football() -> tv.Dataset:
    """A fixed sample of the football dataset: 100 training, 20 validation images."""
    return tv.load_dataset(FOOTBALL).subset({"train": 100, "valid": 20})


def _check_detections(detections: sv.Detections, class_names: list[str]) -> None:
    assert isinstance(detections, sv.Detections) and len(detections) > 0
    names = detections.data["class_name"]
    assert set(names) <= set(class_names)
    assert [class_names[i] for i in detections.class_id] == list(names)


@pytest.mark.model
def test_yolo_predicts_named_detections(football, detector_weights):
    model = tv.load_model("yolo", detector_weights)
    assert model.class_names == FOOTBALL_CLASSES
    image, _ = football.read("valid", 0)
    _check_detections(model(image), FOOTBALL_CLASSES)


@pytest.mark.model
def test_rfdetr_finetuned_checkpoint_names_its_classes(
    football, rfdetr_football_weights
):
    model = tv.load_model("rfdetr", rfdetr_football_weights)
    assert model.class_names == FOOTBALL_CLASSES
    image, annotations = football.read("valid", 0)
    detections = model(image)
    _check_detections(detections, FOOTBALL_CLASSES)
    # The first validation image is mostly players; an off-by-one class map
    # would call them goalkeepers.
    predicted = pd.Series(detections.data["class_name"]).value_counts().idxmax()
    truth = pd.Series(annotations.class_ids).map(dict(enumerate(FOOTBALL_CLASSES)))
    assert predicted == truth.value_counts().idxmax() == "player"


def _check_same_boxes(found: sv.Detections, expected: sv.Detections, pixels: float):
    """The confident boxes of one are boxes of the other, corners within ``pixels``."""
    for some, others in ((found, expected), (expected, found)):
        some = some[some.confidence > 0.55]  # `others` go down to 0.5
        assert len(some) > 5
        gaps = np.abs(some.xyxy[:, None] - others.xyxy[None]).max(axis=2)
        nearest = gaps.argmin(axis=1)
        assert gaps.min(axis=1).max() < pixels
        assert (some.class_id == others.class_id[nearest]).all()


@pytest.mark.model
def test_rfdetr_boxes_do_not_depend_on_compiling_or_device(
    football, rfdetr_football_weights
):
    if not tv.utils.resolve_device().startswith("cuda"):
        pytest.skip("compiles only on CUDA")
    image = football.read("valid", 0)[0]
    image = cv2.resize(image, (1920, 1080))
    compiled, eager, cpu = (
        tv.load_model("rfdetr", rfdetr_football_weights, **options)(image)
        for options in ({}, {"compile": False}, {"device": "cpu"})
    )
    assert not np.array_equal(compiled.confidence, eager.confidence)  # two networks
    _check_same_boxes(eager, cpu, pixels=0.5)
    _check_same_boxes(compiled, cpu, pixels=0.5)
    # Computed in fp16, coordinates past half the frame are multiples of 1 / 2048.
    steps = (
        compiled.xyxy[compiled.xyxy[:, 0] > 1000][:, [0, 2]].mean(axis=1) / 1920 * 2048
    )
    assert np.abs(steps - steps.round()).max() > 0.1


@pytest.mark.model
def test_rfdetr_predicts_trains_and_predicts_on_one_object(
    football, rfdetr_football_weights, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    image = football.read("valid", 0)[0]
    model = tv.load_model("rfdetr", rfdetr_football_weights)
    before = model(image)
    result = model.train(
        football.subset({"train": 8, "valid": 4}),
        epochs=1,
        batch_size=2,
        imgsz=448,  # not the size of the checkpoint
        workers=2,
        output_dir=tmp_path / "runs",
        grad_accum_steps=1,
        tensorboard=False,
    )
    after = model(image)
    assert not np.array_equal(before.confidence, after.confidence)
    _check_same_boxes(after, result.load(conf=0.5)(image), pixels=0.1)
    model.train(  # and once more, after predicting with the trained weights
        football.subset({"train": 4, "valid": 2}),
        epochs=1,
        batch_size=2,
        imgsz=448,
        workers=2,
        output_dir=tmp_path / "runs",
        grad_accum_steps=1,
        tensorboard=False,
    )
    assert len(model(image)) > 5


@pytest.mark.model
def test_rfdetr_coco_weights_use_coco_names(football, rfdetr_coco_weights):
    model = tv.load_model("rfdetr", rfdetr_coco_weights)
    assert len(model.class_names) == 80 and model.class_names[0] == "person"
    detections = model(football.read("valid", 0)[0])
    _check_detections(detections, model.class_names)
    assert "person" in set(detections.data["class_name"])


@pytest.mark.model
def test_checkpoints_of_the_wrong_kind_are_rejected(
    detector_weights, pose_checkpoint, rfdetr_sample_weights
):
    with pytest.raises(ValueError, match="'pose' checkpoint"):
        tv.load_model("yolo", pose_checkpoint)
    with pytest.raises(ValueError, match="pass size='base'"):
        tv.load_model("rfdetr", rfdetr_sample_weights, size="nano")
    with pytest.raises(FileNotFoundError):
        tv.load_model("yolo", detector_weights.with_name("missing.pt"))


def _check_train_result(
    result: TrainResult, model_type: str, tmp_path: Path, weights_name: str
) -> None:
    assert result.model_type == model_type
    assert result.weights.name == weights_name and result.weights.is_file()
    assert result.run_dir.is_relative_to(tmp_path)
    assert len(result.history) == 1
    assert result.metrics and all(isinstance(v, float) for v in result.metrics.values())


@pytest.mark.model
def test_train_yolo_for_one_epoch(football, detector_weights, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # anything Ultralytics drops lands here
    tiny = football.subset({"train": 16, "valid": 8})
    result = tv.train(
        "yolo",
        tiny,
        weights=detector_weights,
        epochs=1,
        batch_size=4,
        imgsz=320,
        workers=2,
        output_dir=tmp_path / "runs",
        amp=False,  # the AMP check would download yolo11n.pt
        plots=False,
    )
    _check_train_result(result, "yolo", tmp_path, "best.pt")
    assert {"map50_95", "map50", "precision", "recall"} <= set(result.metrics)
    assert (result.run_dir / "dataset" / "data.yaml").is_file()
    model = result.load(conf=0.05)
    assert model.class_names == FOOTBALL_CLASSES
    assert isinstance(model(football.read("valid", 0)[0]), sv.Detections)


@pytest.mark.model
def test_lines_model_learns_pitch_lines_from_synthetic_broadcast_views(
    tmp_path, monkeypatch
):
    # Open data only: the notebooks train their pitch line model this way.
    # About a minute on a GPU, starting from an ImageNet-pretrained ResNet-18.
    monkeypatch.chdir(tmp_path)
    size = (640, 360)
    clips = [
        tv.data.synthetic_pitch_clip(
            tmp_path / "clips" / f"views-{seed}" / "%06d.jpg",
            tv.data.broadcast_homographies(40, size, seed=seed),
            size,
            line_width=0.25,
            noise=4,
            occluders=3,
            seed=seed,
        )
        for seed in range(15)
    ]
    dataset = tv.Dataset.from_clips(
        clips, train=0.66, valid=0.17, test=0.17, task=tv.enums.Task.LINES
    )
    assert {s: len(dataset[s]) for s in dataset.split_names} == {
        "train": 400,
        "valid": 80,
        "test": 120,
    }
    test_dirs = {s.image_path.parent.resolve() for s in dataset["test"]}
    test_clips = [c for c in clips if c.video_path.parent.resolve() in test_dirs]

    result = tv.train(
        tv.enums.ModelType.LINES,
        dataset,
        epochs=20,
        batch_size=16,
        imgsz=640,
        workers=2,
        output_dir=tmp_path / "runs",
    )
    # Held-out clips of independent views: reset the estimator before every frame.
    metrics = tv.evaluation.evaluate_lines(
        result.load(), test_clips, independent_frames=True
    )

    assert metrics.num_frames == 120
    assert metrics.availability > 0.7
    assert metrics.median_error_m < 2.0


@pytest.mark.model
def test_train_rfdetr_for_one_epoch(
    football, rfdetr_coco_weights, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    tiny = football.subset({"train": 8, "valid": 4})
    result = tv.train(
        "rfdetr",
        tiny,
        weights=rfdetr_coco_weights,
        epochs=1,
        batch_size=2,
        imgsz=336,
        workers=2,
        output_dir=tmp_path / "runs",
        grad_accum_steps=1,
        tensorboard=False,
    )
    _check_train_result(result, "rfdetr", tmp_path, "checkpoint_best_total.pth")
    assert {"map50_95", "map50", "map75"} <= set(result.metrics)
    assert "val/mAP_50_95" in result.history
    model = result.load(conf=0.01)
    assert model.class_names == FOOTBALL_CLASSES
    detections = model(football.read("valid", 0)[0])
    assert set(detections.data["class_name"]) <= set(FOOTBALL_CLASSES)


@pytest.mark.model
def test_yolo_and_rfdetr_score_on_the_same_scale(
    football, yolo_football_weights, rfdetr_football_weights
):
    # Both were trained on this dataset. mAP50 on the fixture's 20 validation
    # images: YOLO11m (sha256 7183d342...) 0.84 with supervision 0.25's metric
    # and 0.85 with 0.34's, RF-DETR base (2ea64dec...) 0.88 and 0.89.
    models = [
        tv.load_model("yolo", yolo_football_weights),
        tv.load_model("rfdetr", rfdetr_football_weights),
    ]
    for model in models:
        metrics = tv.evaluate(model, football)
        assert metrics.num_images == len(football["valid"])
        assert 0.7 < metrics.map50 <= 1.0
        assert list(metrics.per_class.index) == FOOTBALL_CLASSES
        assert model.conf != 0.01  # evaluation threshold was restored


# ------------------------------------------------------- review round 2
def test_train_by_name_loads_the_model_on_the_training_device(monkeypatch):
    from tactifoot_vision.models import base

    loads = []

    class Loaded:
        def train(self, dataset, config=None, **overrides):
            return config, overrides

    def fake_load(name, weights=None, **options):
        loads.append(options)
        return Loaded()

    monkeypatch.setattr(base, "load_model", fake_load)
    assert base.train("rfdetr", "dataset", device="cpu") == (None, {"device": "cpu"})
    config = tv.TrainConfig(device="cuda:0")
    base.train("rfdetr", "dataset", config)
    base.train("rfdetr", "dataset")
    assert loads == [{"device": "cpu"}, {"device": "cuda:0"}, {}]


def test_ultralytics_downloads_only_names_it_knows(monkeypatch, tmp_path):
    from tactifoot_vision.models.ultralytics import _checkpoint_path

    monkeypatch.setattr(
        ultralytics_backend, "_cached_asset", lambda name: tmp_path / name
    )
    assert _checkpoint_path("yolo11n.pt") == tmp_path / "yolo11n.pt"
    with pytest.raises(FileNotFoundError, match="Checkpoint not found: footbal.pt"):
        _checkpoint_path("footbal.pt")
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        _checkpoint_path(tmp_path / "missing.pt")
    local = tmp_path / "mine.pt"
    local.write_bytes(b"")
    assert _checkpoint_path(local) == local


# ------------------------------------------------------- review round 3 (Fable)
def test_train_config_is_immutable_and_training_names_the_run_by_copy(
    fake_yolo, tmp_path
):
    from pydantic import ValidationError

    config = tv.TrainConfig(output_dir=tmp_path / "runs", amp=False)
    with pytest.raises(ValidationError, match="frozen"):
        config.epochs = 3
    result = fake_yolo.train(_tiny_dataset(tmp_path), config)
    assert result.run_dir == tmp_path / "runs" / "yolo"
    assert config.name is None


def test_rfdetr_without_the_extra_says_which_extra_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "rfdetr", None)
    with pytest.raises(ImportError, match=r"tactifoot-vision\[rfdetr\]"):
        RFDETRDetector(size="base", device="cpu")
