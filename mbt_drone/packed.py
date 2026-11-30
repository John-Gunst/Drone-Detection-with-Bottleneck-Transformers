"""Memory-safe feature store.

The per-video cache (`cache/<name>/<video>.pt`) holds fp16 ResNet34 tokens: about
150 KB per frame per stream. Loading every training video into RAM and then
concatenating them needed ~12 GB at peak and got the trainer killed by the kernel.

`pack_cache` copies the cache, one video at a time, into one `.npy` file per
split and stream (`packed/train_rgb.npy`, `packed/train_mot.npy`, ...). Training
opens them with `np.load(mmap_mode="r")`, so a batch is read from disk when it is
needed and Linux keeps whatever fits in its page cache. Process memory stays at a
few hundred MB whatever the dataset size.
"""
import json
from pathlib import Path

import numpy as np
import torch

SPLITS = ("train", "val", "test")
PACK_DIR = "packed"
LABEL_KEYS = ("label", "box", "size_px", "n_obj", "frame")
DIST_NAMES = ["unknown", "close", "medium", "distant"]   # index = code stored per frame


def pack_dir_of(cache_dir):
    return Path(cache_dir) / PACK_DIR


def load_pack_info(cache_dir):
    f = pack_dir_of(cache_dir) / "pack.json"
    if not f.exists():
        raise SystemExit(f"No packed cache at {f.parent}. Run first:\n"
                         f"    python pack_cache.py --cache {cache_dir}")
    return json.loads(f.read_text())


def read_distance_bins(xlsx_path):
    """Svanström `Video_dataset_description.xlsx` -> {"V_DRONE_001": "close", ...}."""
    import openpyxl
    ws = openpyxl.load_workbook(Path(xlsx_path).expanduser(), read_only=True).worksheets[0]
    out = {}
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if not row or len(row) < 4 or None in row[:4]:
            continue
        sensor, cls, num, dist = row[:4]
        out[f"{str(sensor).strip()}_{str(cls).strip()}_{int(num):03d}"] = str(dist).strip().lower()
    return out


def _load_video(path):
    # mmap=True maps the tensors instead of reading them: ~0 RAM until sliced
    return torch.load(path, mmap=True, weights_only=False)


def pack_cache(cache_dir, every=1, distance=None, verbose=True):
    """Per-video .pt cache -> packed/{split}_{rgb,mot}.npy + {split}_labels.npz + pack.json.

    every:    keep every Nth cached frame (2 halves disk reads; cached frames are
              already `stride` video frames apart).
    distance: optional {video_stem: "close"|"medium"|"distant"} (see read_distance_bins).
    pack.json is written last, so an interrupted pack is never mistaken for a finished one.
    """
    cache = Path(cache_dir)
    meta = json.loads((cache / "meta.json").read_text())
    out = pack_dir_of(cache)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pack.json").unlink(missing_ok=True)
    distance = distance or {}
    info = {"every": every, "splits": {}}

    for split in SPLITS:
        stems = [s for s, sp in sorted(meta["splits"].items())
                 if sp == split and (cache / f"{s}.pt").exists()]
        counts, tok_shape = [], None
        for s in stems:                                  # pass 1: sizes only
            d = _load_video(cache / f"{s}.pt")
            counts.append(len(range(0, len(d["label"]), every)))
            tok_shape = tok_shape or tuple(d["rgb"].shape[1:])
        n = sum(counts)
        if n == 0:
            info["splits"][split] = {"videos": [], "n_frames": 0}
            continue

        # Plain sequential writes (not a writable memmap), so written pages are never
        # mapped into this process and its memory stays at about one video.
        files = {s: open(out / f"{split}_{s}.npy", "wb") for s in ("rgb", "mot")}
        for f in files.values():
            np.lib.format.write_array_header_1_0(f, {"descr": np.lib.format.dtype_to_descr(np.dtype(np.float16)),
                                                     "fortran_order": False, "shape": (n, *tok_shape)})
        labels = {k: [] for k in LABEL_KEYS}
        video, dist = [], []
        try:
            for i, (s, k) in enumerate(zip(stems, counts)):  # pass 2: copy one video at a time
                d = _load_video(cache / f"{s}.pt")
                for stream, f in files.items():
                    f.write(np.ascontiguousarray(d[stream][::every].numpy(), dtype=np.float16).tobytes())
                for key in LABEL_KEYS:                       # .copy(): don't keep the file mapped
                    labels[key].append(d[key][::every].numpy().copy())
                video.append(np.full(k, i, np.int32))
                code = DIST_NAMES.index(distance[s]) if distance.get(s) in DIST_NAMES else 0
                dist.append(np.full(k, code, np.int8))
                del d
        finally:
            for f in files.values():
                f.close()
        np.savez(out / f"{split}_labels.npz", video=np.concatenate(video), dist=np.concatenate(dist),
                 **{key: np.concatenate(v) for key, v in labels.items()})
        info["splits"][split] = {"videos": stems, "n_frames": n,
                                 "distance": [distance.get(s, "unknown") for s in stems]}
        if verbose:
            gb = 2 * n * np.prod(tok_shape) * 2 / 1e9
            print(f"{split:>5}: {len(stems)} videos, {n} frames, {gb:.1f} GB on disk")

    (out / "pack.json").write_text(json.dumps(info, indent=2))
    return info


def shuffled_partner(video, seed=1234):
    """Frame index -> a frame from a DIFFERENT video, for the "shuffled motion" control.

    Videos are put in a random cycle and every video borrows its frames from the next
    one (wrapping round if it is shorter). The control stream then has real motion-map
    statistics but carries no information about the frame it is paired with.
    """
    video = np.asarray(video)
    vids = np.unique(video)
    if len(vids) < 2:
        raise ValueError("shuffled control needs at least two videos in the split")
    order = np.random.default_rng(seed).permutation(vids)
    nxt = dict(zip(order.tolist(), np.roll(order, -1).tolist()))
    partner = np.empty(len(video), np.int64)
    for v in vids.tolist():
        own, other = np.flatnonzero(video == v), np.flatnonzero(video == nxt[v])
        partner[own] = other[np.arange(len(own)) % len(other)]
    return partner


class PackedSplit:
    """One split of the packed cache. Token arrays are memory-mapped, labels are in RAM.

    tokens(source, idx) with source "rgb", "mot" or "mot_shuffled" returns a float16
    torch tensor (B, N, C). idx can be a slice or an index array (sorted is fastest).
    """

    def __init__(self, cache_dir, split, streams=("rgb", "mot")):
        pack = pack_dir_of(cache_dir)
        info = load_pack_info(cache_dir)["splits"][split]
        self.split, self.videos = split, info["videos"]
        self.distance = info.get("distance", [])
        if info["n_frames"] == 0:
            raise RuntimeError(f"split '{split}' has no frames")
        with np.load(pack / f"{split}_labels.npz") as z:
            self.y = {k: z[k] for k in z.files}
        self.store = {s: np.load(pack / f"{split}_{s}.npy", mmap_mode="r") for s in streams}
        self.partner = shuffled_partner(self.y["video"]) if len(self.videos) > 1 else None
        shape = next(iter(self.store.values())).shape
        self.n_tokens, self.in_dim = shape[1], shape[2]

    def __len__(self):
        return len(self.y["label"])

    def tokens(self, source, idx):
        if source == "mot_shuffled":
            if self.partner is None:
                raise RuntimeError(f"split '{self.split}' has one video; cannot shuffle")
            p = self.partner[idx]
            order = np.argsort(p, kind="stable")          # read in disk order, then undo
            arr = np.empty((len(p), *self.store["mot"].shape[1:]), np.float16)
            arr[order] = self.store["mot"][p[order]]
            return torch.from_numpy(arr)
        return torch.from_numpy(np.array(self.store[source][idx]))   # copy: memmap views are read-only
