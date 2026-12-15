"""Held-out images against the line network's training images: ``leakage_heldout.py`` (GPU, under ``gpu_job.py``).

Implements ``LEAKAGE_RULE.md``. It compares GSR test (5 seeded frames per clip)
against SN-Calib train, and SN-Calib test against the GSR train frames on
disk, with GSR valid against SN-Calib train as the reference. It uses two
features, ImageNet ResNet-18 cosine and the correlation of 32 x 18
grayscale thumbnails, and flags a held-out image when its best match reaches
cosine 0.97 or correlation 0.95. A GSR test clip with a flagged frame is
excluded whole; a flagged SN-Calib test image alone. It reads the images
only; nothing is scored. Writes ``results/leakage_heldout.{json,jpg}``.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from hbench import data, paths  # noqa: E402
from near_duplicates import embed  # noqa: E402

COSINE, CORRELATION = 0.97, 0.95  # LEAKAGE_RULE.md
PER_CLIP = 5


def thumbnails(images: list[Path]) -> np.ndarray:
    from concurrent.futures import ThreadPoolExecutor

    def one(p):
        g = cv2.resize(
            cv2.imread(str(p), cv2.IMREAD_GRAYSCALE),
            (32, 18),
            interpolation=cv2.INTER_AREA,
        )
        v = g.astype(np.float32).ravel()
        v -= v.mean()
        return v / max(np.linalg.norm(v), 1e-6)

    with ThreadPoolExecutor(4) as pool:
        return np.stack(list(pool.map(one, images)))


def _gsr_sample(split: str) -> list[Path]:
    rng = np.random.default_rng(0)
    out = []
    for clip in data.gsr_clips(split):
        frames = [p for p in data.gsr_frame_paths(split, clip) if p.exists()]
        out += [
            frames[i] for i in sorted(rng.choice(len(frames), PER_CLIP, replace=False))
        ]
    return out


def _gsr_train() -> list[Path]:
    return sorted(paths.gsr_root("train").glob("SNGS-*/img1/*.jpg"))


def _best(query_e, query_t, ref_e, ref_t, chunk=2048):
    """Per query: the best cosine and the best correlation over the reference, with their indices."""
    cos_best, cos_arg, cor_best, cor_arg = [], [], [], []
    for i in range(0, len(query_e), chunk):
        c = query_e[i : i + chunk] @ ref_e.T
        r = query_t[i : i + chunk] @ ref_t.T
        (
            cos_best.append(c.max(1)),
            cos_arg.append(c.argmax(1)),
            cor_best.append(r.max(1)),
            cor_arg.append(r.argmax(1)),
        )
    return [np.concatenate(x) for x in (cos_best, cos_arg, cor_best, cor_arg)]


def main() -> None:
    import torchvision

    r = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    )
    r.fc = torch.nn.Identity()
    model = r.eval().cuda()
    sets = {
        "gsr_valid": _gsr_sample("valid"),
        "gsr_test": _gsr_sample("test"),
        "calib_test": sorted(paths.calib_root("calib-test").glob("*.jpg")),
        "calib_train": sorted(paths.calib_root("calib-train").glob("*.jpg")),
        "gsr_train": _gsr_train(),
    }
    feats = {k: (embed(model, v), thumbnails(v)) for k, v in sets.items()}
    record = {"rule": "LEAKAGE_RULE.md", "thresholds": {"cosine": COSINE, "correlation": CORRELATION},
              "sizes": {k: len(v) for k, v in sets.items()}, "comparisons": {}}  # fmt: skip
    tiles = []
    for query, ref in (
        ("gsr_valid", "calib_train"),
        ("gsr_test", "calib_train"),
        ("calib_test", "gsr_train"),
    ):
        cos, cos_j, cor, cor_j = _best(*feats[query], *feats[ref])
        flagged = np.flatnonzero((cos >= COSINE) | (cor >= CORRELATION))
        order = np.argsort(-cos)[:24]
        entry = {
            "query": query, "reference": ref,
            "best_cosine_quantiles": {q: float(np.quantile(cos, q)) for q in (0.5, 0.9, 0.99, 1.0)},
            "best_correlation_quantiles": {q: float(np.quantile(cor, q)) for q in (0.5, 0.9, 0.99, 1.0)},
            "flagged": [{"image": str(sets[query][i]), "cosine": round(float(cos[i]), 4),
                         "cosine_match": str(sets[ref][cos_j[i]]), "correlation": round(float(cor[i]), 4),
                         "correlation_match": str(sets[ref][cor_j[i]])} for i in flagged],
            "top_cosine": [{"image": str(sets[query][i]), "match": str(sets[ref][cos_j[i]]),
                            "cosine": round(float(cos[i]), 4)} for i in order[:10]],
        }  # fmt: skip
        record["comparisons"][f"{query}_vs_{ref}"] = entry
        for i in order[:8]:
            left = cv2.resize(cv2.imread(str(sets[query][i])), (320, 180))
            right = cv2.resize(cv2.imread(str(sets[ref][cos_j[i]])), (320, 180))
            row = np.hstack([left, right])
            cv2.putText(
                row,
                f"{query} {cos[i]:.3f}",
                (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
            )
            tiles.append(row)
    excluded_clips = sorted({Path(f["image"]).parent.parent.name
                             for f in record["comparisons"]["gsr_test_vs_calib_train"]["flagged"]})  # fmt: skip
    excluded_images = sorted(
        {
            Path(f["image"]).stem
            for f in record["comparisons"]["calib_test_vs_gsr_train"]["flagged"]
        }
    )
    record["exclusions"] = {
        "gsr_test_clips": excluded_clips,
        "calib_test_images": excluded_images,
    }
    out = HERE / "results"
    (out / "leakage_heldout.json").write_text(json.dumps(record, indent=1) + "\n")
    sheet = np.vstack(
        [np.hstack(tiles[k : k + 2]) for k in range(0, len(tiles) - 1, 2)]
    )
    cv2.imwrite(str(out / "leakage_heldout.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(json.dumps({k: v for k, v in record.items() if k != "comparisons"}, indent=1))
    for k, v in record["comparisons"].items():
        print(
            k,
            v["best_cosine_quantiles"],
            v["best_correlation_quantiles"],
            "flagged",
            len(v["flagged"]),
        )


if __name__ == "__main__":
    main()
