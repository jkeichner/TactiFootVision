"""The benchmark's cost run (``homography_bench/cost.py``) with approach C's stages timed too.

``cost_joint.py --method NAME --device gpu|cpu [--images N]`` runs ``cost.py`` unchanged
(same frames, runs, warm-up, output file) and adds two stages to its
breakdown: ``line_net`` (the line network and its decoding, frame upload
and resize included) and ``solver`` (the joint fit). The keypoint network stays ``network``. With ``--images N`` it
times single images instead (``single_images``: N SN-Calib valid images, each
a clip of one frame, so the template search runs as on a still image), same protocol, timers and record fields, written to
``cost_<device>_images.json``.

Threads: ``cost.py``'s protocol (``cpu-v2`` / ``gpu-v2``, ``hbench.threads``):
``threads.prepare_env`` before numpy, cv2 and torch are imported, then
``cost.main`` applies, checks and records the caps. The single-image mode
calls ``threads.apply`` before the warm-up and each run, and
``threads.check`` after each run, as ``cost.main`` does.

Start-up: ``cost.py`` times the loading of its ``Networks`` (the keypoint
model). Here ``Networks`` loads what the method uses: the line network, and
the keypoint model only when the configuration reads keypoints, so
``startup_s``, VRAM and ``weights_mb`` are the method's own. For
``P-lines`` (``hbench.methods.package``) the stages are the package's:
``line_net`` is ``PitchLineModel.predict``, ``solver`` the package fit.

"""

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "homography_bench"


def main() -> None:
    device = (
        sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "gpu"
    )
    sys.path[:0] = [str(HERE), str(BENCH)]
    from hbench import (
        threads,
    )  # imports nothing heavy: the environment is set before numpy, cv2, torch

    threads.prepare_env(device)
    images = 0
    if (
        "--images" in sys.argv
    ):  # this wrapper's own option: take it out before cost.py's parser
        i = sys.argv.index("--images")
        images = int(sys.argv[i + 1])
        del sys.argv[i : i + 2]
    spec = importlib.util.spec_from_file_location("cost", BENCH / "cost.py")
    cost = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cost)
    cost._args = cost.ARGS.parse_args()
    cost.STAGES = (*cost.STAGES[:-1], "line_net", "solver", "other")
    import hjoint.infer
    import hjoint.solver
    import tactifoot_vision.pitch.homography as package_homography
    from hbench.method import METHODS
    from hbench.methods import joint, package
    from tactifoot_vision.models.lines import PitchLineModel

    config = METHODS[cost._args.method].config
    _load_what_the_method_uses(cost, joint, package, config)

    original = cost.Timers.wrap

    def wrap_more(self, owner, attr, stage, minus=None):
        original(self, owner, attr, stage, minus)
        if attr == "keypoints":  # the first wrap cost.py makes: add ours beside it
            original(self, hjoint.infer.LineModel, "points", "line_net")
            original(self, joint, "solve", "solver")
            # P-lines: the package's line model and fit
            original(self, PitchLineModel, "predict", "line_net")
            original(self, package_homography, "solve", "solver")

    cost.Timers.wrap = wrap_more
    if images:
        single_images(cost, joint, images)
        return
    cost.main()  # sets and records the protocol's threads itself
    _annotate(cost._args.method, cost._args.device, cost._args.out)


def single_images(cost, joint, count: int) -> None:
    """The cost of single images: ``--images N`` SN-Calib valid images, each a clip of one frame (no previous matrix).

    Same protocol, timers, warm-up rule and record as ``cost.py`` (threads
    set by ``hbench.threads``, CUDA synchronised on ``gpu``, the load
    average and the run's own CPU recorded): the images are a seeded sample
    (``default_rng(2)``) of SN-Calib valid, decoded before timing; the first
    ``--warmup`` of a separate seeded sample warm up. Writes
    ``results/<method>/cost_<device>_images.json``.
    """
    import json
    import time

    import cv2
    import numpy as np
    import torch

    from hbench import cache, data, paths
    from hbench.method import ClipInfo, Inputs, get

    args = cost._args
    gpu = args.device == "gpu"
    load_before = os.getloadavg()[0]
    threads = cost.threads
    threads.apply(args.device)  # inter-op 1 before any inter-op work
    sync = torch.cuda.synchronize if gpu else (lambda: None)
    names = data.calib_names("calib-valid")
    order = np.random.default_rng(2).permutation(len(names))
    picked, warm = order[:count], order[count : count + max(args.warmup, 1)]
    root = paths.calib_root("calib-valid")
    load = {
        i: cv2.imread(str(root / f"{names[i]}.jpg"))
        for i in np.concatenate([picked, warm])
    }
    boxes = cache.load("calib-valid", "images")
    started = time.perf_counter()
    nets = cost.networks.Networks("cuda" if gpu else "cpu", detector=False)
    startup_s = time.perf_counter() - started
    timers = cost.Timers(sync)
    timers.wrap(cost.networks.Networks, "keypoints", "network")
    method = get(args.method)

    def one(i: int) -> tuple[float, dict]:
        method.start(
            ClipInfo("calib-valid", names[i], 1, 960, 540, data.FPS, Inputs(nets=nets))
        )
        timers.reset()
        sync()
        t0 = time.perf_counter()
        method.step(load[i], boxes.people(i), 0)
        sync()
        return time.perf_counter() - t0, dict(timers.current)

    for i in warm:
        one(i)
    threads.apply(args.device)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    runs = []
    for _ in range(args.runs):
        threads.apply(args.device)
        load_start = os.getloadavg()[0]
        cpu_start, wall_start = threads.cpu_seconds(), time.perf_counter()
        times, stages = zip(*(one(i) for i in picked), strict=True)
        ms = np.array(times) * 1000
        stage_mean = {
            k: float(np.mean([st[k] for st in stages]) * 1000) for k in cost.STAGES
        }
        stage_mean["other"] = float(
            ms.mean() - sum(v for k, v in stage_mean.items() if k != "other")
        )
        runs.append({"p50": float(np.median(ms)), "p95": float(np.percentile(ms, 95)),
                     "p99": float(np.percentile(ms, 99)), "mean": float(ms.mean()), "stage_mean_ms": stage_mean,
                     "load_1min": [load_start, os.getloadavg()[0]],
                     "own_cpu_threads": (threads.cpu_seconds() - cpu_start) / (time.perf_counter() - wall_start),
                     "threads": threads.check(args.device)})  # fmt: skip
    p50s = [r["p50"] for r in runs]
    median = runs[int(np.argsort(p50s)[len(p50s) // 2])]
    summary = {
        "p50": median["p50"], "p95": median["p95"], "p99": median["p99"], "mean": median["mean"],
        "lowest_p50": min(p50s), "highest_p50": max(p50s), "stage_mean_ms": median["stage_mean_ms"],
        "vram_gb": torch.cuda.max_memory_reserved() / 1e9 if gpu else 0.0, "startup_s": startup_s,
        "load_before_1min": load_before, "own_threads": max(r["own_cpu_threads"] for r in runs),
        "own_threads_source": "process CPU time over wall time, per run",
    }  # fmt: skip
    summary["max_background_load_1min"] = max(
        load_before, *(max(r["load_1min"]) - r["own_cpu_threads"] for r in runs)
    )
    record = {"method": args.method, "device": args.device, "mode": "single images (SN-Calib valid, one frame each)",
              "images": [names[i] for i in picked], "warmup": len(warm), "commit": paths.git_commit(),
              "gpu_name": torch.cuda.get_device_name(0) if gpu else None, "summary": summary,
              "threads": {"protocol": threads.PROTOCOL[args.device], **threads.state()}, "runs": runs}  # fmt: skip
    out = paths.TABLES / args.method
    out.mkdir(parents=True, exist_ok=True)
    (out / f"cost_{args.device}_images.json").write_text(
        json.dumps(record, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))
    if summary["max_background_load_1min"] > 3:
        print("background load above 3: not acceptable as a measurement")


def _load_what_the_method_uses(cost, joint, package, config) -> None:
    """Make ``cost.py``'s ``Networks(...)`` (its timed start-up) load the line network, and the keypoint model only if used.

    P-lines loads the package's ``lines`` model (``tv.load_model``), on the
    GPU when one is visible.
    """
    networks = cost.networks
    original_init = networks.Networks.__init__

    def init(self, device=None, *, detector=True):
        if getattr(config, "keypoints", False):
            original_init(self, device, detector=detector)
        else:
            self.keypoint_model, self.detector = None, None
        if getattr(config, "lines", "") == "net":
            joint._line_model(config.net_tag)
        if isinstance(config, package.PackageLinesConfig):
            package._model(config.weights, config.device)

    networks.Networks.__init__ = init


def _annotate(method: str, device: str, out=None) -> None:
    """Add the line network's facts to the cost record (``cost.py`` reports the keypoint model's)."""
    import json

    from hbench import paths
    from hbench.method import METHODS
    from hjoint.paths import WEIGHTS

    config = METHODS[method].config
    path = (out or paths.TABLES / method) / f"cost_{device}.json"
    record = json.loads(path.read_text())
    tag = getattr(config, "net_tag", "")
    if hasattr(config, "weights"):  # P-lines: the package's checkpoint
        line_mb = Path(config.weights).stat().st_size / 1e6
        record["summary"]["line_weights_mb"] = record["summary"]["weights_mb"] = line_mb
    if tag:
        manifest = WEIGHTS / f"{tag}.json"
        line_mb = (WEIGHTS / f"{tag}.pt").stat().st_size / 1e6
        record["summary"]["line_weights_mb"] = line_mb
        if not getattr(config, "keypoints", False):
            record["summary"]["weights_mb"] = (
                line_mb  # the keypoint model is not loaded
            )
        if manifest.exists():
            record["summary"]["training_gpu_hours"] = (
                json.loads(manifest.read_text()).get("training_gpu_seconds", 0) / 3600
            )
    record["note_joint"] = (
        "Networks() in this run loads what the method uses (the line network; the keypoint model only when the "
        "configuration reads keypoints): startup_s, VRAM and weights_mb are the method's own."
    )
    path.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
