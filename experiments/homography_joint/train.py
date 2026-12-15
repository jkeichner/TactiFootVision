"""Train the line network: ``train.py --name NAME [--epochs N] [--batch B] [--lr LR] [--workers 6]``.

Checkpoints every epoch to ``<joint>/runs/NAME/last.pt`` and resumes from it.
At the end of each epoch it stops (exit code 3, checkpoint saved) when
``GPU_YIELD`` exists or the GPU is reserved by someone else; ``gpu_job.py``
then frees the lock, waits and restarts it. Logs one JSON line per epoch
(loss, wall seconds) to ``log.jsonl``.
"""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from hjoint import gpu  # noqa: E402
from hjoint.linedata import LineDataset, load_index  # noqa: E402
from hjoint.net import LineNet, NetSpec, focal_loss  # noqa: E402
from hjoint.paths import DATA, RUNS  # noqa: E402

YIELD_EXIT = 3


def _single_thread(_worker: int) -> None:
    """Data-loader workers stay single-threaded (the machine is shared)."""
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="images per epoch (smoke test)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backbone", default="resnet34", choices=("resnet34", "resnet18"))
    p.add_argument("--stride", type=int, default=2, choices=(2, 4))
    p.add_argument(
        "--width", type=int, default=960, help="input width (the frame keeps 16:9)"
    )
    p.add_argument(
        "--index",
        default="",
        help="index folder under <joint>/data ('' = r34a's index)",
    )
    args = p.parse_args()
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rows = load_index(DATA / args.index / "index.jsonl")
    spec = NetSpec(args.backbone, args.stride, args.width)
    if args.limit:
        rows = [
            rows[i]
            for i in np.random.default_rng(0).permutation(len(rows))[: args.limit]
        ]
    dataset = LineDataset(rows, spec, augment=True, seed=args.seed)
    device = "cuda"
    model = LineNet(spec).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    steps_per_epoch = len(dataset) // args.batch
    total = steps_per_epoch * args.epochs
    warmup = min(500, total // 10)

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    start_epoch = 0
    ckpt = out / "last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_epoch = state["epoch"] + 1
        print(f"resumed after epoch {state['epoch']}", flush=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1) + "\n")
    for epoch in range(start_epoch, args.epochs):
        dataset.epoch = epoch
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch, shuffle=True, num_workers=args.workers,
            drop_last=True, pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed * 1000 + epoch),
            worker_init_fn=_single_thread,
        )  # fmt: skip
        model.train()
        started = time.time()
        losses = []
        for i, (x, target, weight) in enumerate(loader):
            x = (
                x.to(device, non_blocking=True)
                .float()
                .contiguous(memory_format=torch.channels_last)
            )
            target = target.to(device, non_blocking=True)
            weight = weight.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = focal_loss(logits, target, weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append(float(loss))
            if i % 200 == 0:
                print(
                    f"epoch {epoch} step {i}/{steps_per_epoch} loss {np.mean(losses[-200:]):.4f}",
                    flush=True,
                )
        wall = time.time() - started
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "epoch": epoch, "args": vars(args), "spec": asdict(spec)}  # fmt: skip
        torch.save(state, out / "last.tmp")
        (out / "last.tmp").rename(ckpt)
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "wall_s": round(wall, 1),
                  "at": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if epoch + 1 < args.epochs and gpu.must_yield():
            print("yielding the GPU", flush=True)
            sys.exit(YIELD_EXIT)
    torch.save(
        {"model": model.state_dict(), "args": vars(args), "spec": asdict(spec)},
        out / "final.pt",
    )


if __name__ == "__main__":
    main()
