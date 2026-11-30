"""Fusion block checks. Run with:  python -m pytest -q tests

1. Shapes for every variant.
2. The bottleneck tokens are the ONLY cross-modal path inside the MBT encoder:
   motion input must influence the RGB stream with the shared bottleneck, and must
   have exactly zero influence once each modality gets a private bottleneck copy.
3. Before the first fusion layer the streams are independent.
4. Overfit one batch: the full model + loss can drive one batch to near-perfect fit.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbt_drone.models import FusionDetector, VARIANTS, detection_loss, FrozenResNet34  # noqa: E402

SMALL = dict(n_tokens=16, num_labels=4, in_dim=32, dim=32, heads=4, layers=3,
             n_bottleneck=4, fusion_start=1, dropout=0.0)


def inputs(b=2, requires_grad=False):
    torch.manual_seed(0)
    r = torch.randn(b, 16, 32, requires_grad=requires_grad)
    m = torch.randn(b, 16, 32, requires_grad=requires_grad)
    return r, m


@pytest.mark.parametrize("variant", VARIANTS)
def test_shapes(variant):
    model = FusionDetector(variant, **SMALL).eval()
    r, m = inputs(3)
    out = model(r, m)
    assert out["logits"].shape == (3, 4)
    assert out["obj"].shape == (3, 16)
    assert out["boxes_all"].shape == (3, 16, 4)
    assert out["box"].shape == (3, 4)
    b = out["boxes_all"]
    assert (b >= 0).all() and (b <= 1).all()
    assert (b[..., 2] >= b[..., 0]).all() and (b[..., 3] >= b[..., 1]).all()


def test_backbone_tokens():
    bb = FrozenResNet34(pretrained=False)
    t = bb(torch.randn(1, 3, 384, 384))
    assert t.shape == (1, 144, 512)
    assert not any(p.requires_grad for p in bb.parameters())


def _motion_grad_on_rgb_stream(model):
    r, m = inputs(requires_grad=True)
    zr, _ = model.encode(r, m)
    # random projection: a plain sum after LayerNorm is constant and has no gradient
    w = torch.randn(zr.shape, generator=torch.Generator().manual_seed(1))
    (zr * w).sum().backward()
    return 0.0 if m.grad is None else m.grad.abs().max().item()


def test_bottleneck_is_only_cross_modal_path():
    model = FusionDetector("bottleneck", **SMALL).eval()
    assert _motion_grad_on_rgb_stream(model) > 1e-6, "fusion should let motion reach RGB"
    model.share_bottleneck = False
    assert _motion_grad_on_rgb_stream(model) == 0.0, "a cross-modal path bypasses the bottleneck"


def test_no_cross_modal_path_in_concat_encoder():
    model = FusionDetector("concat", **SMALL).eval()
    assert _motion_grad_on_rgb_stream(model) == 0.0


def test_streams_independent_before_fusion():
    cfg = dict(SMALL, layers=3, fusion_start=2)
    model = FusionDetector("bottleneck", **cfg).eval()
    r, m = inputs(requires_grad=True)
    zr = model.rgb_in(r)
    zm = model.mot_in(m)
    for i in range(model.fusion_start):
        zr, zm = model.rgb_layers[i](zr), model.mot_layers[i](zm)
    w = torch.randn(zr.shape, generator=torch.Generator().manual_seed(1))
    (zr * w).sum().backward()
    assert m.grad is None or m.grad.abs().max().item() == 0.0


@pytest.mark.parametrize("variant", ["bottleneck", "rgb"])
def test_overfit_one_batch(variant):
    torch.manual_seed(0)
    model = FusionDetector(variant, **SMALL)
    r, m = torch.randn(8, 16, 32), torch.randn(8, 16, 32)
    labels = torch.tensor([1, 1, 2, 3, 0, 1, 2, 0])
    boxes = torch.tensor([[0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.6, 0.7], [0.3, 0.6, 0.4, 0.7],
                          [0.7, 0.1, 0.9, 0.3], [0, 0, 0, 0], [0.2, 0.7, 0.25, 0.75],
                          [0.6, 0.6, 0.8, 0.9], [0, 0, 0, 0]])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = None
    for _ in range(600):
        loss, _ = detection_loss(model(r, m), labels, boxes, model.grid)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        out = model(r, m)
    assert loss.item() < 0.1 * first
    assert (out["logits"].argmax(1) == labels).all()
    from torchvision.ops import box_iou
    pos = labels > 0
    iou = box_iou(out["box"][pos], boxes[pos]).diagonal()
    assert iou.mean() > 0.8 and iou.min() > 0.5, iou
