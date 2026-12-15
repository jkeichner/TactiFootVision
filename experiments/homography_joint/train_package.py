"""Retrain r18s2w640 through the package: ``train_package.py [--name lines-r18s2w640] [--seed 0]`` (under ``gpu_job.py``).

The declared recipe, through ``tv.train`` and nothing else: ``lines`` model
(ResNet-18, stride 2, 640 wide, ImageNet encoder), 20 epochs, batch 12,
lr 6e-4, seed 0, 4 loader workers, on ``tv.load_pitch_lines`` of SoccerNet
Calibration and GSR ``train`` with the shipped rule (the v2 index's 16,866
images, in its order). The valid split is SN-Calib valid: its loss is
logged per epoch, it picks nothing. Writes ``<joint>/package_runs/NAME``
(``weights/final.pt``, ``manifest.json``, ``log.jsonl``). Each epoch end
asks ``hjoint.gpu.must_yield`` (``GPU_YIELD`` or the owner's reservation):
then the package stops at that checkpoint (``TrainingStopped``) and this
script exits 3, so ``gpu_job.py`` frees the lock, waits and runs it again,
which resumes.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

YIELD_EXIT = 3
REPO = HERE.parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="lines-r18s2w640")
    p.add_argument(
        "--seed", type=int, default=0, help="the training seed (0 = the frozen weights)"
    )
    args = p.parse_args()
    import tactifoot_vision as tv

    from hjoint import gpu
    from hjoint.paths import JOINT

    tv.setup_logging("INFO")
    calibration, gamestate = (
        REPO / "data" / "SoccerNetCalibration",
        REPO / "data" / "SoccerNetGS",
    )
    train = tv.load_pitch_lines(calibration, gamestate, splits=("train",))
    valid = tv.load_pitch_lines(calibration, splits=("valid",))
    dataset = train.with_split("valid", valid["valid"])
    print(dataset, flush=True)
    try:
        result = tv.train(
            "lines", dataset, epochs=20, batch_size=12, lr=6e-4, imgsz=640, workers=4, seed=args.seed,
            device="cuda", output_dir=JOINT / "package_runs", name=args.name, exist_ok=True,
            stop=lambda epoch: gpu.must_yield(),
        )  # fmt: skip
    except tv.models.TrainingStopped as stopped:
        print(stopped, flush=True)
        sys.exit(YIELD_EXIT)
    print(result.weights, result.metrics, flush=True)


if __name__ == "__main__":
    main()
