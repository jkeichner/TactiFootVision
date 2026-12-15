"""The line network: per-class heatmaps of the 20 pitch markings.

A ResNet encoder (ImageNet weights) and an FPN decoder to stride 4, or on
to stride 2 with the stem's features (``NetSpec``). r34a, the first
network: ResNet-34, stride 2, input 960 x 540 padded to 960 x 544, output
20 logit maps at 480 x 272, one per SoccerNet marking class
(``hjoint.classes``). A pixel's value says how close it is to the painted
line of that class.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from hjoint import classes as C

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class NetSpec:
    """A line network's shape: encoder, output stride (2 or 4) and input width.

    The frame is resized to ``width`` x ``width * 9 / 16`` (``image_size``)
    and padded at the bottom to a multiple of 16 rows (``input_size``).
    """

    backbone: str = "resnet34"
    stride: int = 2
    width: int = 960

    @property
    def image_size(self) -> tuple[int, int]:
        return self.width, round(self.width * 9 / 16)

    @property
    def input_size(self) -> tuple[int, int]:
        w, h = self.image_size
        return w, -(-h // 16) * 16

    @property
    def out_size(self) -> tuple[int, int]:
        w, h = self.input_size
        return w // self.stride, h // self.stride


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class LineNet(nn.Module):
    def __init__(
        self, spec: NetSpec | None = None, pretrained: bool = True, width: int = 128
    ) -> None:
        super().__init__()
        import torchvision

        spec = spec or NetSpec()
        self.spec = spec
        if spec.backbone == "resnet34":
            weights = (
                torchvision.models.ResNet34_Weights.IMAGENET1K_V1
                if pretrained
                else None
            )
            r = torchvision.models.resnet34(weights=weights)
        elif spec.backbone == "resnet18":
            weights = (
                torchvision.models.ResNet18_Weights.IMAGENET1K_V1
                if pretrained
                else None
            )
            r = torchvision.models.resnet18(weights=weights)
        else:
            raise ValueError(f"unknown backbone {spec.backbone}")
        if spec.stride not in (2, 4):
            raise ValueError(f"stride must be 2 or 4, got {spec.stride}")
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # stride 2, 64
        self.pool = r.maxpool
        self.layers = nn.ModuleList(
            [r.layer1, r.layer2, r.layer3, r.layer4]
        )  # 4, 8, 16, 32
        chans = (64, 128, 256, 512)
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chans])
        self.smooth = nn.ModuleList([_block(width, width) for _ in chans])
        self.up2 = _block(width + 64, 64) if spec.stride == 2 else None
        self.head = nn.Sequential(
            _block(64 if spec.stride == 2 else width, 64),
            nn.Conv2d(64, C.NUM_CLASSES, 1),
        )
        nn.init.constant_(self.head[-1].bias, -4.0)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, 3, H, W) RGB 0-255 float at ``spec.input_size``; returns (B, 20, H / stride, W / stride) logits."""
        x = (x - self.mean) / self.std
        s2 = self.stem(x)
        feats = []
        y = self.pool(s2)
        for layer in self.layers:
            y = layer(y)
            feats.append(y)
        top = self.smooth[3](self.lateral[3](feats[3]))
        for i in (2, 1, 0):
            lat = self.lateral[i](feats[i])
            top = F.interpolate(
                top, size=lat.shape[-2:], mode="bilinear", align_corners=False
            )
            top = self.smooth[i](lat + top)
        if self.up2 is not None:
            top = F.interpolate(
                top, size=s2.shape[-2:], mode="bilinear", align_corners=False
            )
            top = self.up2(torch.cat([top, s2], 1))
        return self.head(top)


def focal_loss(
    logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """CenterNet's penalty-reduced focal loss on soft line heatmaps, per image weighted, normalised by the line pixels."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.ge(0.99).float()
    neg = 1 - pos
    pos_loss = -torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = -torch.log(1 - p) * p**2 * (1 - target) ** 4 * neg
    per_image = (pos_loss + neg_loss).flatten(1).sum(1)
    n_pos = pos.flatten(1).sum(1).clamp(min=1.0)
    return (per_image / n_pos * weight).sum() / weight.sum().clamp(min=1e-6)
