"""The line network at inference: a frame in, line and circle points per class out.

The frame is resized on the GPU to the network's image size (area; 960 x
540 for r34a), padded at the bottom to its input size, and the 20 heatmaps are decoded on the GPU: a pixel is a line point of its
class when its probability is above ``threshold`` and it is a ridge (not
below both neighbours across the line, horizontally or vertically); of the
ridge pixels, the most probable one per ``bin`` x ``bin`` block of output
cells is kept, refined to sub-cell precision by a parabola across the
ridge. Points come back in frame pixels with their probability.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hjoint.net import LineNet, NetSpec
from hjoint.points import LinePoints

# Bumped whenever ``decode`` changes what it returns for the same logits; the
# cache's manifest records it and the scoring runs refuse a cache of another.
DECODER_VERSION = 1
THRESHOLD = 0.2


def default_bin(stride: int) -> int:
    """One point per bin x bin output cells: 6 input pixels at stride 2, 8 at stride 4."""
    return 3 if stride == 2 else 2


def load(weights: Path, device: str = "cuda") -> LineNet:
    """The network of a checkpoint; its ``NetSpec`` is saved with it (r34a's predates that: the default)."""
    state = torch.load(weights, map_location="cpu", weights_only=False)
    model = LineNet(NetSpec(**state.get("spec", {})), pretrained=False)
    model.load_state_dict(state["model"])
    model.eval().to(device)
    if device != "cpu":
        model = model.to(memory_format=torch.channels_last)
    return model


def to_input(frames: list[np.ndarray], spec: NetSpec, device: str) -> torch.Tensor:
    """BGR uint8 frames of any size -> (B, 3, H, W) RGB float at ``spec.input_size`` on ``device``."""
    w, h = spec.input_size
    iw, ih = spec.image_size
    out = torch.full((len(frames), 3, h, w), 114.0, device=device)
    for i, frame in enumerate(frames):
        t = torch.from_numpy(np.ascontiguousarray(frame)).to(device, non_blocking=True)
        t = t.permute(2, 0, 1).flip(0).float()[None]
        if t.shape[-1] != iw or t.shape[-2] != ih:
            t = F.interpolate(t, size=(ih, iw), mode="area")
        out[i, :, :ih, :iw] = t[0]
    return out


@torch.no_grad()
def decode(
    logits: torch.Tensor,
    frame_sizes: list[tuple[int, int]],
    spec: NetSpec,
    threshold: float = 0.2,
    bin: int = 3,
) -> list[LinePoints]:
    """Ridge points of each class map (see the module), in each frame's pixels."""
    p = torch.sigmoid(logits.float())
    rows = -(-spec.image_size[1] // spec.stride)
    p = p[..., :rows, :]
    pad = F.pad(p, (1, 1, 1, 1))
    left, right = pad[..., 1:-1, :-2], pad[..., 1:-1, 2:]
    up, down = pad[..., :-2, 1:-1], pad[..., 2:, 1:-1]
    ridge_h = (p >= left) & (p >= right)
    ridge_v = (p >= up) & (p >= down)
    cand = (p > threshold) & (ridge_h | ridge_v)
    score = torch.where(cand, p, torch.zeros_like(p))
    b, c, hh, ww = score.shape
    pooled, idx = F.max_pool2d(
        score, bin, stride=bin, return_indices=True, ceil_mode=True
    )
    keep = pooled > threshold
    out = []
    for i in range(b):
        k_cls, k_y, k_x = torch.nonzero(keep[i], as_tuple=True)
        flat = idx[i][k_cls, k_y, k_x]
        y, x = flat // ww, flat % ww
        val = p[i, k_cls, y, x]
        # sub-cell refinement across the ridge: the sharper of the two directions
        lx, rx = left[i, k_cls, y, x], right[i, k_cls, y, x]
        uy, dy = up[i, k_cls, y, x], down[i, k_cls, y, x]
        sx, sy = lx - 2 * val + rx, uy - 2 * val + dy
        offx = torch.where(
            sx < -1e-6, 0.5 * (lx - rx) / sx.clamp(max=-1e-6), torch.zeros_like(sx)
        )
        offy = torch.where(
            sy < -1e-6, 0.5 * (uy - dy) / sy.clamp(max=-1e-6), torch.zeros_like(sy)
        )
        use_y = sy < sx
        fx = x.float() + torch.where(
            use_y, torch.zeros_like(offx), offx.clamp(-0.5, 0.5)
        )
        fy = y.float() + torch.where(
            use_y, offy.clamp(-0.5, 0.5), torch.zeros_like(offy)
        )
        # output cell centre i -> input pixel s (i + 0.5) of the resized image -> frame pixels
        fw, fh = frame_sizes[i]
        iw, ih = spec.image_size
        u = (fx + 0.5) * spec.stride * fw / iw
        v = (fy + 0.5) * spec.stride * fh / ih
        out.append(
            LinePoints(
                k_cls.cpu().numpy().astype(np.int64),
                torch.stack([u, v], 1).cpu().numpy().astype(np.float32),
                val.cpu().numpy().astype(np.float32),
            )
        )
    return out


class LineModel:
    """The trained network and its decoding, for frames one at a time (the cost run) or in batches (the cache)."""

    def __init__(
        self,
        weights: Path,
        device: str = "cuda",
        threshold: float = THRESHOLD,
        bin: int | None = None,
    ) -> None:
        self.device = device
        self.model = load(weights, device)
        self.spec = self.model.spec
        self.threshold = threshold
        self.bin = bin or default_bin(self.spec.stride)

    @property
    def settings(self) -> dict:
        """What decides the points besides the weights (recorded in a cache's manifest)."""
        return {
            "threshold": self.threshold,
            "bin": self.bin,
            "decoder_version": DECODER_VERSION,
        }

    @torch.no_grad()
    def points(self, frames: list[np.ndarray]) -> list[LinePoints]:
        x = to_input(frames, self.spec, self.device)
        if self.device != "cpu":
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = self.model(x)
        else:
            logits = self.model(x)
        sizes = [(f.shape[1], f.shape[0]) for f in frames]
        return decode(logits, sizes, self.spec, self.threshold, self.bin)
