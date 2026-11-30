"""Frozen ResNet34 backbones, the fusion variants used in the ablation, and the heads.

Variants (all share the same token streams, depth and heads, so only fusion differs):
  rgb         RGB tokens only
  motion      motion-map tokens only
  concat      two separate streams, outputs concatenated + linear layer (late fusion)
  joint       unimodal layers, then full self-attention over [RGB ; motion] tokens
  bottleneck  unimodal layers, then MBT fusion: each modality attends over its own
              tokens + B shared bottleneck tokens; the bottleneck tokens are averaged
              across modalities after every fusion layer (Nagrani et al., 2021).
"""
import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34

try:  # torchvision >= 0.13
    from torchvision.models import ResNet34_Weights
except ImportError:  # older torchvision: fall back to the legacy `pretrained=` flag
    ResNet34_Weights = None
from torchvision.ops import generalized_box_iou_loss

VARIANTS = ("rgb", "motion", "concat", "joint", "bottleneck")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------- backbone
class FrozenResNet34(nn.Module):
    """ResNet34 up to layer4 (stride 32). Output: (B, (S/32)^2, 512) tokens."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        if ResNet34_Weights is not None:
            net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        else:
            net = resnet34(pretrained=pretrained)
        self.trunk = nn.Sequential(*list(net.children())[:-2])
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):  # BatchNorm stays frozen
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        return self.trunk(x).flatten(2).transpose(1, 2)


def preprocess(images, size: int, gain: float = 1.0, noise: float = 0.0, rng=None):
    """List of HxWx3 uint8 RGB arrays -> normalised (B, 3, size, size) float tensor.

    gain:  multiplies pixel values (used to stretch faint motion maps).
    noise: std of additive Gaussian noise on the 0-255 scale, applied to exactly
           what the backbone sees (after resize and gain). Used by the noise ablation.
           A (lo, hi) pair draws a separate std per image, log-uniform in [lo, hi]
           (used to build the noise-augmentation training cache).
    """
    batch = []
    for im in images:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        if gain != 1.0:
            im = np.clip(im * gain, 0, 255)
        sigma = noise
        if isinstance(noise, (tuple, list)):
            rng = rng if rng is not None else np.random.default_rng()
            sigma = float(np.exp(rng.uniform(np.log(noise[0]), np.log(noise[1]))))
        if sigma > 0:
            rng = rng if rng is not None else np.random.default_rng()
            im = np.clip(im + rng.normal(0.0, sigma, im.shape), 0, 255).astype(np.float32)
        batch.append((im / 255.0 - IMAGENET_MEAN) / IMAGENET_STD)
    return torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous()


# --------------------------------------------------------------------------- fusion model
def _layer(dim, heads, dropout):
    return nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, activation="gelu",
                                      batch_first=True, norm_first=True)


class Stream(nn.Module):
    """Projects backbone tokens, adds a CLS token and learned position embeddings."""

    def __init__(self, n_tokens, in_dim, dim):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        x = self.proj(x.float())
        return torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.pos


class FusionDetector(nn.Module):
    def __init__(self, variant="bottleneck", n_tokens=144, num_labels=4, in_dim=512,
                 dim=512, heads=8, layers=4, n_bottleneck=4, fusion_start=2, dropout=0.1):
        super().__init__()
        assert variant in VARIANTS, variant
        assert 0 <= fusion_start < layers
        self.config = dict(variant=variant, n_tokens=n_tokens, num_labels=num_labels,
                           in_dim=in_dim, dim=dim, heads=heads, layers=layers,
                           n_bottleneck=n_bottleneck, fusion_start=fusion_start,
                           dropout=dropout)
        self.variant, self.layers, self.fusion_start = variant, layers, fusion_start
        self.grid = int(round(math.sqrt(n_tokens)))
        assert self.grid ** 2 == n_tokens, "expects a square token grid"
        self.use_rgb = variant != "motion"
        self.use_mot = variant != "rgb"
        # Set False only in tests: gives each modality a private copy of the bottleneck,
        # which should cut every cross-modal path inside the encoder.
        self.share_bottleneck = True

        n_modal = fusion_start if variant == "joint" else layers
        if self.use_rgb:
            self.rgb_in = Stream(n_tokens, in_dim, dim)
            self.rgb_layers = nn.ModuleList(_layer(dim, heads, dropout) for _ in range(n_modal))
            self.rgb_norm = nn.LayerNorm(dim)
        if self.use_mot:
            self.mot_in = Stream(n_tokens, in_dim, dim)
            self.mot_layers = nn.ModuleList(_layer(dim, heads, dropout) for _ in range(n_modal))
            self.mot_norm = nn.LayerNorm(dim)
        if variant == "joint":
            self.joint_layers = nn.ModuleList(
                _layer(dim, heads, dropout) for _ in range(layers - fusion_start))
        if variant == "bottleneck":
            self.bottleneck = nn.Parameter(torch.zeros(1, n_bottleneck, dim))
            nn.init.trunc_normal_(self.bottleneck, std=0.02)
        if variant == "concat":
            self.late = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.LayerNorm(dim))

        self.cls_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_labels))
        self.obj_head = nn.Linear(dim, 1)
        self.box_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 4))

    # -- encoder ------------------------------------------------------------------
    def encode(self, rgb=None, mot=None):
        """Returns final (zr, zm) token sequences, CLS first. Missing modality -> None."""
        zr = self.rgb_in(rgb) if self.use_rgb else None
        zm = self.mot_in(mot) if self.use_mot else None
        v = self.variant

        if v in ("rgb", "motion", "concat"):
            for i in range(self.layers):
                zr = self.rgb_layers[i](zr) if zr is not None else None
                zm = self.mot_layers[i](zm) if zm is not None else None

        elif v == "joint":
            for i in range(self.fusion_start):
                zr, zm = self.rgb_layers[i](zr), self.mot_layers[i](zm)
            n = zr.shape[1]
            z = torch.cat([zr, zm], 1)
            for layer in self.joint_layers:
                z = layer(z)
            zr, zm = z[:, :n], z[:, n:]

        else:  # bottleneck
            for i in range(self.fusion_start):
                zr, zm = self.rgb_layers[i](zr), self.mot_layers[i](zm)
            n = zr.shape[1]
            b_r = b_m = self.bottleneck.expand(zr.shape[0], -1, -1)
            for i in range(self.fusion_start, self.layers):
                out_r = self.rgb_layers[i](torch.cat([zr, b_r], 1))
                out_m = self.mot_layers[i](torch.cat([zm, b_m], 1))
                zr, new_r = out_r[:, :n], out_r[:, n:]
                zm, new_m = out_m[:, :n], out_m[:, n:]
                if self.share_bottleneck:
                    b_r = b_m = 0.5 * (new_r + new_m)
                else:
                    b_r, b_m = new_r, new_m

        zr = self.rgb_norm(zr) if zr is not None else None
        zm = self.mot_norm(zm) if zm is not None else None
        return zr, zm

    # -- heads ----------------------------------------------------------------------
    def decode_boxes(self, raw):
        """raw (B, N, 4) per-cell offsets -> (B, N, 4) xyxy in [0, 1]."""
        G = self.grid
        idx = torch.arange(G * G, device=raw.device)
        cx = (idx % G + torch.sigmoid(raw[..., 0])) / G
        cy = (idx // G + torch.sigmoid(raw[..., 1])) / G
        w = torch.exp(raw[..., 2].clamp(-6, 4)) / G
        h = torch.exp(raw[..., 3].clamp(-6, 4)) / G
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0, 1)

    def forward(self, rgb=None, mot=None):
        zr, zm = self.encode(rgb, mot)
        if self.variant == "rgb":
            cls, sp = zr[:, 0], zr[:, 1:]
        elif self.variant == "motion":
            cls, sp = zm[:, 0], zm[:, 1:]
        elif self.variant == "concat":
            cls = self.late(torch.cat([zr[:, 0], zm[:, 0]], -1))
            sp = self.late(torch.cat([zr[:, 1:], zm[:, 1:]], -1))
        else:  # joint / bottleneck: average the two streams at the output, as in MBT
            cls, sp = 0.5 * (zr[:, 0] + zm[:, 0]), 0.5 * (zr[:, 1:] + zm[:, 1:])

        obj = self.obj_head(sp).squeeze(-1)                  # (B, N) which cell has the object
        boxes_all = self.decode_boxes(self.box_head(sp))     # (B, N, 4)
        best = obj.argmax(1)
        box = boxes_all[torch.arange(len(best), device=best.device), best]
        return {"logits": self.cls_head(cls), "obj": obj, "boxes_all": boxes_all, "box": box}


def detection_loss(out, labels, boxes, grid, w_cls=1.0, w_obj=1.0, w_l1=5.0, w_giou=2.0):
    """labels (B,) with 0 = none; boxes (B, 4) xyxy in [0, 1] (ignored where label 0)."""
    l_cls = F.cross_entropy(out["logits"], labels)
    pos = labels > 0
    zero = out["logits"].sum() * 0
    if not pos.any():
        return l_cls, {"cls": l_cls.item(), "obj": 0.0, "l1": 0.0, "giou": 0.0}
    b = boxes[pos]
    cx = ((b[:, 0] + b[:, 2]) / 2 * grid).long().clamp(0, grid - 1)
    cy = ((b[:, 1] + b[:, 3]) / 2 * grid).long().clamp(0, grid - 1)
    cell = cy * grid + cx
    l_obj = F.cross_entropy(out["obj"][pos], cell)
    pred = out["boxes_all"][pos][torch.arange(len(cell), device=cell.device), cell]
    l_l1 = F.l1_loss(pred, b)
    l_giou = generalized_box_iou_loss(pred, b, reduction="mean") + zero
    total = w_cls * l_cls + w_obj * l_obj + w_l1 * l_l1 + w_giou * l_giou
    return total, {"cls": l_cls.item(), "obj": l_obj.item(), "l1": l_l1.item(),
                   "giou": l_giou.item()}


def attention_pairs(variant, n_tokens, n_bottleneck=4):
    """Query-key pairs per fusion layer (CLS included). Shows why the bottleneck is cheaper."""
    n = n_tokens + 1
    if variant == "joint":
        return (2 * n) ** 2
    if variant == "bottleneck":
        return 2 * (n + n_bottleneck) ** 2
    return 2 * n ** 2 if variant == "concat" else n ** 2


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model, extra):
    torch.save({"state_dict": model.state_dict(), "config": model.config, **extra}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = FusionDetector(**ck["config"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck