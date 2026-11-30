"""Train one experimental condition on the packed (memory-mapped) cache; pick the best
epoch on val; score on test and save the test predictions for paired comparisons.

Batches are read from disk on demand (see packed.py), so RAM use does not grow with
the dataset. Run `python pack_cache.py --cache <cache>` once before training.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .common import get_device, set_seed, label_names
from .conditions import CONDITIONS, arch_for, run_name, file_stem, streams_needed
from .metrics import evaluate
from .models import FusionDetector, detection_loss, count_trainable, save_checkpoint
from .packed import SPLITS, PackedSplit


def load_meta(cache_dir):
    return json.loads((Path(cache_dir) / "meta.json").read_text())


def load_splits(cache_dir, conditions):
    """Open train/val/test of the packed cache with only the streams the conditions use."""
    streams = streams_needed(conditions)
    return {s: PackedSplit(cache_dir, s, streams) for s in SPLITS}


def batch_inputs(split, condition, idx, device):
    a, b = CONDITIONS[condition]
    r = split.tokens(a, idx).to(device) if a else None
    m = split.tokens(b, idx).to(device) if b else None
    return r, m


def drop_modalities(r, m, p, gen):
    """Modality dropout: per sample, blank the RGB tokens with probability p and the motion
    tokens with probability p, never both (so 1 - 2p of samples keep both streams).
    Blanked = all-zero backbone tokens, which the model learns to read as "stream missing".
    Returns new tensors; the inputs are not modified."""
    if p <= 0 or r is None or m is None:
        return r, m
    u = torch.rand(r.shape[0], generator=gen)
    drop_r = (u < p).to(r.device)[:, None, None]
    drop_m = ((u >= p) & (u < 2 * p)).to(m.device)[:, None, None]
    return r.masked_fill(drop_r, 0), m.masked_fill(drop_m, 0)


def noise_augment(r, idx, split, p, gen):
    """RGB noise augmentation: per sample, with probability p, replace the clean RGB tokens
    with the same frame's tokens from noisy pixels (split stream "rgb_noisy", built by
    cache_noisy_rgb.py). idx: the sorted numpy indices of the batch. Returns a new tensor."""
    if p <= 0 or r is None:
        return r
    sel = (torch.rand(len(idx), generator=gen) < p).numpy()
    if not sel.any():
        return r
    r = r.clone()
    r[torch.from_numpy(sel).to(r.device)] = split.tokens("rgb_noisy", idx[sel]).to(r.device, r.dtype)
    return r


def open_noisy_rgb(split, cache_dir):
    """Attach packed/train_rgb_noisy.npy to the train split, after checking it was built
    for this exact split (same videos, same frame count)."""
    if "rgb_noisy" in split.store:
        return
    pack = Path(cache_dir) / "packed"
    info_f = pack / f"{split.split}_rgb_noisy.json"
    if not info_f.exists():
        raise SystemExit(f"No noisy-RGB cache for '{split.split}'. Run first:\n"
                         f"    python cache_noisy_rgb.py --cache {cache_dir} --annotations <labels>")
    info = json.loads(info_f.read_text())
    if info["videos"] != split.videos or info["n_frames"] != len(split):
        raise SystemExit(f"{info_f} was built for a different split; re-run cache_noisy_rgb.py")
    split.store["rgb_noisy"] = np.load(pack / f"{split.split}_rgb_noisy.npy", mmap_mode="r")
    split.noisy_info = info


def autocast(device, amp):
    """bf16 mixed precision on the GPU. ROCm has no fused attention kernel for the
    RX 7700S, and in fp32 a training step is ~4x slower. bf16 needs no loss scaling."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda")


@torch.no_grad()
def predict_split(model, split, condition, device, batch=256, amp=True):
    """Run the model over a whole split in order. Returns numpy score/cls/box."""
    model.eval()
    scores, classes, boxes = [], [], []
    for i in range(0, len(split), batch):
        r, m = batch_inputs(split, condition, slice(i, i + batch), device)
        with autocast(device, amp):
            out = model(r, m)
        p = out["logits"].float().softmax(-1)
        scores.append((1 - p[:, 0]).cpu())
        classes.append((p[:, 1:].argmax(-1) + 1).cpu())
        boxes.append(out["box"].float().cpu())
    return {"score": torch.cat(scores).numpy(), "cls": torch.cat(classes).numpy(),
            "box": torch.cat(boxes).numpy()}


def train_condition(condition, cache_dir, out_dir, fusion="bottleneck", seed=0, epochs=20,
                    batch=64, lr=3e-4, weight_decay=0.05, layers=4, fusion_start=2,
                    n_bottleneck=4, dim=512, heads=8, device="auto", data=None, verbose=True,
                    amp=True, mdrop=0.0, naug=0.0):
    """Returns the test-metrics dict (with checkpoint and prediction paths).
    `data` lets a caller reuse opened splits across runs. mdrop > 0 trains with modality
    dropout (see drop_modalities); naug > 0 trains with RGB noise augmentation (see
    noise_augment). Validation and test always see both streams, clean."""
    assert condition in CONDITIONS, condition
    assert 0 <= mdrop <= 0.5, "mdrop is per modality; at most 0.5"
    assert 0 <= naug <= 1, naug
    assert naug == 0 or CONDITIONS[condition][0] == "rgb", "noise augmentation needs an RGB stream A"
    set_seed(seed)
    device = get_device(device)
    meta = load_meta(cache_dir)
    data = data or load_splits(cache_dir, [condition])
    tr, va, te = data["train"], data["val"], data["test"]
    arch, name = arch_for(condition, fusion), run_name(condition, fusion, mdrop, naug)
    if naug > 0:
        open_noisy_rgb(tr, cache_dir)
    num_labels = len(label_names(meta["classes"]))

    model = FusionDetector(arch, n_tokens=tr.n_tokens, num_labels=num_labels, in_dim=tr.in_dim,
                           dim=dim, heads=heads, layers=layers, n_bottleneck=n_bottleneck,
                           fusion_start=fusion_start).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(tr)
    total = epochs * math.ceil(n / batch)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{file_stem(name)}_seed{seed}"
    ckpt = out_dir / f"{stem}.pt"
    extra = {"classes": meta["classes"], "img_size": meta["img_size"],
             "motion_gain": meta["motion_gain"], "seed": seed, "condition": condition,
             "fusion": fusion, "amp": amp, "pretrained": meta.get("pretrained", True), "mdrop": mdrop,
             "naug": naug, "naug_sigma": [tr.noisy_info["sigma_min"], tr.noisy_info["sigma_max"]] if naug else None}
    labels = torch.from_numpy(tr.y["label"]).long()
    boxes = torch.from_numpy(tr.y["box"]).float()
    best, history = -1.0, []
    g = torch.Generator().manual_seed(seed)
    g_drop = torch.Generator().manual_seed(10_000 + seed)
    g_naug = torch.Generator().manual_seed(20_000 + seed)
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g).numpy()
        run = 0.0
        for i in range(0, n, batch):
            idx = np.sort(perm[i:i + batch])          # sorted = sequential-ish disk reads
            r, m = batch_inputs(tr, condition, idx, device)
            r = noise_augment(r, idx, tr, naug, g_naug)
            if naug > 0 and CONDITIONS[condition][1] == "rgb":
                m = r.clone()   # rgb+rgb: both copies are the same frame, so both get the same noise
            r, m = drop_modalities(r, m, mdrop, g_drop)
            ti = torch.from_numpy(idx)
            with autocast(device, amp):
                out = model(r, m)
                loss, _ = detection_loss(out, labels[ti].to(device), boxes[ti].to(device), model.grid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item() * len(idx)
        val = evaluate(predict_split(model, va, condition, device, amp=amp), va.y)
        score = val["AP50"] if not math.isnan(val["AP50"]) else val["frame_acc"]
        history.append({"epoch": ep + 1, "train_loss": run / n, "val_AP50": val["AP50"],
                        "val_mean_iou": val["mean_iou"]})
        if score > best:
            best = score
            save_checkpoint(ckpt, model, {**extra, "epoch": ep + 1})
        if verbose:
            print(f"  [{name} s{seed}] ep {ep + 1:02d}/{epochs} loss {run / n:.3f} "
                  f"val AP50 {val['AP50']:.3f} IoU {val['mean_iou']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    pred = predict_split(model, te, condition, device, amp=amp)
    pred_path = out_dir / f"{stem}_test_pred.npz"
    np.savez(pred_path, **pred, frame=te.y["frame"], video=te.y["video"])
    test = evaluate(pred, te.y, num_labels=num_labels)
    test.update(name=name, condition=condition, variant=arch, fusion=fusion, seed=seed, mdrop=mdrop, naug=naug,
                best_epoch=ck["epoch"], trainable_params=count_trainable(model),
                train_seconds=time.time() - t0, checkpoint=str(ckpt), test_pred=str(pred_path),
                history=history)
    return test


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Train one condition on the packed cache")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--condition", default="rgb+motion", choices=list(CONDITIONS))
    ap.add_argument("--fusion", default="bottleneck", choices=["bottleneck", "concat", "joint"])
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true", help="train in fp32 (about 4x slower on the GPU)")
    a = ap.parse_args()
    res = train_condition(a.condition, a.cache, a.out, a.fusion, a.seed, a.epochs, device=a.device,
                          amp=not a.no_amp)
    res.pop("history")
    print(json.dumps(res, indent=2))
