"""Step 3: additive-noise ablation (inference only).

Gaussian noise is added to ONE modality's backbone input at test time (the other
modality stays clean), and every trained checkpoint is re-scored. If the bottleneck
lets the model lean on the clean stream, fusion should degrade more slowly than the
single-modality model that owns the noisy input.

    python noise_ablation.py --cache cache/dvb_384 --runs-json results/ablation_runs.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from mbt_drone.common import get_device, describe_device
from mbt_drone.data import find_videos
from mbt_drone.features import extract_video
from mbt_drone.metrics import evaluate, predict
from mbt_drone.models import FrozenResNet34, load_checkpoint
from mbt_drone.packed import PackedSplit
from mbt_drone.train import load_meta

# Only conditions whose streams are (RGB, motion) can be noised per modality.
NOISABLE = ("rgb", "motion", "rgb+motion")


def noisy_test_set(test, meta, modality, sigma, rgb_bb, mot_bb, device, ann_lookup, seed):
    """Packed test split with `modality` re-extracted under noise; the other from the cache.
    Test only (~0.6 GB per stream), so holding it in RAM is fine."""
    data = {"rgb": torch.from_numpy(np.array(test.store["rgb"])),
            "mot": torch.from_numpy(np.array(test.store["mot"])), **test.y}
    if sigma == 0:
        return data
    key = "rgb" if modality == "rgb" else "mot"
    for i, stem in enumerate(test.videos):
        rows = np.flatnonzero(test.y["video"] == i)
        frames = test.y["frame"][rows]
        d = extract_video(meta["videos"][stem], ann_lookup[stem], meta["classes"], rgb_bb, mot_bb,
                          device, meta["img_size"], motion_gain=meta["motion_gain"],
                          frame_offset=meta.get("frame_offset", 0), frames=frames.tolist(),
                          rgb_noise=sigma if modality == "rgb" else 0.0,
                          mot_noise=sigma if modality == "motion" else 0.0, seed=seed)
        assert np.array_equal(d["frame"].numpy(), frames), f"frame mismatch in {stem}"
        data[key][torch.from_numpy(rows)] = d[key]
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs-json", default="results/ablation_runs.json")
    ap.add_argument("--annotations", help="same as for cache_features.py (default: video folder)")
    ap.add_argument("--ann-csv")
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0, 10, 25, 50, 100])
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = get_device(a.device)
    print("Device:", describe_device(device))
    meta = load_meta(a.cache)
    runs = [r for r in json.loads(Path(a.runs_json).read_text()) if r.get("condition") in NOISABLE]
    if not runs:
        raise SystemExit(f"No rgb / motion / rgb+motion runs in {a.runs_json}")
    test = PackedSplit(a.cache, "test")

    # Re-read annotations for the test videos (needed only for the label lookup).
    test_videos = {s for s, sp in meta["splits"].items() if sp == "test"}
    vdirs = {str(Path(meta["videos"][s]).parent) for s in test_videos}
    ann_lookup = {}
    for vd in vdirs:
        for v, ann in find_videos(vd, a.annotations, a.ann_csv):
            ann_lookup[v.stem] = ann

    pretrained = meta.get("pretrained", True)
    rgb_bb = FrozenResNet34(pretrained).to(device)
    mot_bb = FrozenResNet34(pretrained).to(device)
    models = [(r["name"], r["seed"], load_checkpoint(r["checkpoint"], device)[0]) for r in runs]

    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for modality in ("rgb", "motion"):
        for sigma in a.sigmas:
            data = noisy_test_set(test, meta, modality, sigma, rgb_bb, mot_bb, device,
                                  ann_lookup, seed=int(sigma) + 1)
            for variant, seed, model in models:
                ap50 = evaluate(predict(model, data["rgb"], data["mot"], device), data)["AP50"]
                raw[variant][modality][sigma].append(ap50)
            line = ", ".join(f"{v}={np.mean(raw[v][modality][sigma]):.3f}" for v in raw)
            print(f"noise on {modality:<6} sigma={sigma:>5}: AP50 {line}")

    summary = {v: {m: {str(s): [float(np.mean(x)), float(np.std(x))] for s, x in d.items()}
                   for m, d in md.items()} for v, md in raw.items()}
    Path(a.results).mkdir(parents=True, exist_ok=True)
    (Path(a.results) / "noise.json").write_text(json.dumps(
        {"summary": summary, "sigmas": a.sigmas, "metric": "AP50"}, indent=2))
    print(f"Saved {a.results}/noise.json")


if __name__ == "__main__":
    main()
