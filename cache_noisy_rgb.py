"""Noise-augmentation cache: RGB tokens of the TRAIN split re-extracted from noisy frames.

Training runs on cached backbone tokens, so pixel noise cannot be added on the fly.
This script re-extracts every packed train frame once with Gaussian pixel noise whose
std is drawn per frame, log-uniform in [--sigma-min, --sigma-max] (0-255 scale), and
writes packed/train_rgb_noisy.npy in exactly the packed frame order. Training with
--naug P then swaps in the noisy tokens for a fraction P of the samples
(train.noise_augment). Val and test stay clean. Takes ~30 min.

    python cache_noisy_rgb.py --cache cache/dvb_384 --annotations ~/data/svanstrom_labels
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from mbt_drone.common import describe_device, get_device
from mbt_drone.data import find_videos
from mbt_drone.features import extract_video
from mbt_drone.models import FrozenResNet34
from mbt_drone.packed import PackedSplit, pack_dir_of

NOISY_STREAM = "rgb_noisy"


def noisy_info_path(cache_dir, split="train"):
    return pack_dir_of(cache_dir) / f"{split}_{NOISY_STREAM}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--annotations", help="same as for cache_features.py (default: video folder)")
    ap.add_argument("--ann-csv")
    ap.add_argument("--sigma-min", type=float, default=5.0)
    ap.add_argument("--sigma-max", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = get_device(a.device)
    print("Device:", describe_device(device))
    meta = json.loads((Path(a.cache) / "meta.json").read_text())
    tr = PackedSplit(a.cache, "train", ("rgb",))
    shape = tr.store["rgb"].shape

    ann_lookup = {}
    for vd in {str(Path(meta["videos"][s]).parent) for s in tr.videos}:
        for v, ann in find_videos(vd, a.annotations, a.ann_csv):
            ann_lookup[v.stem] = ann

    pretrained = meta.get("pretrained", True)
    rgb_bb = FrozenResNet34(pretrained).to(device)
    mot_bb = FrozenResNet34(pretrained).to(device)

    out = pack_dir_of(a.cache) / f"train_{NOISY_STREAM}.npy"
    tmp = out.with_suffix(".npy.tmp")
    noisy_info_path(a.cache).unlink(missing_ok=True)
    t0, written = time.time(), 0
    with open(tmp, "wb") as f:
        np.lib.format.write_array_header_1_0(f, {"descr": np.lib.format.dtype_to_descr(np.dtype(np.float16)),
                                                 "fortran_order": False, "shape": shape})
        for i, stem in enumerate(tr.videos):
            rows = np.flatnonzero(tr.y["video"] == i)
            assert rows.size == 0 or np.array_equal(rows, np.arange(rows[0], rows[0] + rows.size)), \
                "packed frames of a video must be contiguous"
            assert rows.size == 0 or rows[0] == written, "packed videos out of order"
            frames = tr.y["frame"][rows]
            d = extract_video(meta["videos"][stem], ann_lookup[stem], meta["classes"], rgb_bb, mot_bb,
                              device, meta["img_size"], motion_gain=meta["motion_gain"],
                              frame_offset=meta.get("frame_offset", 0), frames=frames.tolist(),
                              rgb_noise=(a.sigma_min, a.sigma_max), seed=a.seed + i)
            assert d is not None and np.array_equal(d["frame"].numpy(), frames), f"frame mismatch in {stem}"
            f.write(np.ascontiguousarray(d["rgb"].numpy(), dtype=np.float16).tobytes())
            written += rows.size
            print(f"  {i + 1}/{len(tr.videos)} {stem}: {rows.size} frames ({time.time() - t0:.0f}s)", flush=True)
    assert written == shape[0], (written, shape)
    os.replace(tmp, out)
    noisy_info_path(a.cache).write_text(json.dumps(
        {"videos": tr.videos, "n_frames": int(shape[0]), "sigma_min": a.sigma_min,
         "sigma_max": a.sigma_max, "seed": a.seed}, indent=2))
    print(f"Saved {out} ({written} frames, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
