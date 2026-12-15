"""Do GSR valid frames share footage with SN-Calib train? ``near_duplicates.py [--per-clip 5]`` (GPU, under ``gpu_job.py``).

GSR's game ids are anonymous, so the games cannot be matched by name. This
embeds a seeded sample of GSR valid frames (``--per-clip`` per clip) and
every SN-Calib train image with an ImageNet ResNet-18 (global average pool
of the last stage, 384 x 216 input, L2-normalised), and writes the 50 most
similar pairs (cosine) with a contact sheet to look at:
``results/near_duplicates.{json,jpg}``.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from hbench import data, paths  # noqa: E402

SIZE = (384, 216)


@torch.no_grad()
def embed(model, images: list[Path], batch: int = 64) -> np.ndarray:
    from concurrent.futures import ThreadPoolExecutor

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def load(p):
        return cv2.resize(cv2.imread(str(p)), SIZE, interpolation=cv2.INTER_AREA)[
            ..., ::-1
        ]

    out = []
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(images), batch):
            x = np.stack(list(pool.map(load, images[i : i + batch])))
            t = torch.from_numpy(x.copy()).cuda().permute(0, 3, 1, 2).float() / 255
            f = model((t - mean) / std)
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-clip", type=int, default=5)
    args = p.parse_args()
    import torchvision

    r = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    )
    r.fc = torch.nn.Identity()
    model = r.eval().cuda()
    rng = np.random.default_rng(0)
    gsr = []
    for clip in data.gsr_clips("valid"):
        frames = data.gsr_frame_paths("valid", clip)
        gsr += [
            frames[i]
            for i in sorted(rng.choice(len(frames), args.per_clip, replace=False))
        ]
    root = paths.calib_root("calib-train")
    calib = sorted(root.glob("*.jpg"))
    a, b = embed(model, gsr), embed(model, calib)
    sim = a @ b.T
    flat = np.argsort(-sim, axis=None)[:50]
    pairs = [
        (int(i), int(j), float(sim[i, j]))
        for i, j in zip(*np.unravel_index(flat, sim.shape), strict=True)
    ]
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    record = {
        "gsr_valid_frames": len(gsr),
        "calib_train_images": len(calib),
        "similarity_quantiles_best_match": {
            q: float(np.quantile(sim.max(1), q)) for q in (0.5, 0.9, 0.99, 1.0)
        },
        "top50": [
            {"gsr": str(gsr[i]), "calib": str(calib[j]), "cosine": round(s, 4)}
            for i, j, s in pairs
        ],
    }
    (out / "near_duplicates.json").write_text(json.dumps(record, indent=1) + "\n")
    tiles = []
    for i, j, s in pairs[:24]:
        left = cv2.resize(cv2.imread(str(gsr[i])), (320, 180))
        right = cv2.resize(cv2.imread(str(calib[j])), (320, 180))
        row = np.hstack([left, right])
        cv2.putText(row, f"{s:.3f} {gsr[i].parent.parent.name} / {calib[j].stem}", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)  # fmt: skip
        tiles.append(row)
    sheet = np.vstack([np.hstack(tiles[k : k + 2]) for k in range(0, len(tiles), 2)])
    cv2.imwrite(str(out / "near_duplicates.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(json.dumps({k: v for k, v in record.items() if k != "top50"}, indent=1))
    print(json.dumps(record["top50"][:10], indent=1))


if __name__ == "__main__":
    main()
