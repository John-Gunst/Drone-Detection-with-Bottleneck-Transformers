"""Annotation parsing, video discovery and the video-level train/val/test split.

Supported annotation formats
----------------------------
1. Drone-vs-Bird / WOSDETC: one .txt per video, same stem as the video, one line per frame:
       framenum num_objs x_left y_top w h class [x_left y_top w h class ...]
2. Generic CSV (one file for everything) with header:
       video,frame,x,y,w,h,class          (x, y = top-left corner, pixels)
   'video' is the video file stem. Frames not listed are treated as "none".

The model predicts one object per frame. When a frame has several objects, the
largest is the target and the count is kept so you can report how often that happens.
"""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from .common import VIDEO_EXTS


def parse_dvb_txt(path):
    """Drone-vs-Bird annotation file -> {frame: [(x, y, w, h, cls), ...]}."""
    ann = defaultdict(list)
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            frame, n = int(parts[0]), int(parts[1])
            rest = parts[2:]
            for k in range(n):
                chunk = rest[5 * k: 5 * k + 5]
                if len(chunk) < 5:
                    break
                x, y, w, h = map(float, chunk[:4])
                ann[frame].append((x, y, w, h, chunk[4].lower()))
            ann.setdefault(frame, [])
    return dict(ann)


def parse_csv(path):
    """Generic CSV -> {video_stem: {frame: [(x, y, w, h, cls), ...]}}."""
    out = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out[row["video"]][int(row["frame"])].append(
                (float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"]),
                 row["class"].strip().lower()))
    return {v: dict(fr) for v, fr in out.items()}


def find_videos(video_dir, ann_dir=None, ann_csv=None):
    """Returns a sorted list of (video_path, {frame: objects}) for videos that have labels."""
    video_dir = Path(video_dir).expanduser()
    videos = sorted(p for p in video_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    csv_ann = parse_csv(Path(ann_csv).expanduser()) if ann_csv else None
    ann_dir = Path(ann_dir).expanduser() if ann_dir else video_dir

    pairs, missing = [], []
    for v in videos:
        if csv_ann is not None:
            if v.stem in csv_ann:
                pairs.append((v, csv_ann[v.stem]))
            else:
                missing.append(v.name)
            continue
        cands = list(ann_dir.rglob(v.stem + ".txt"))
        if cands:
            pairs.append((v, parse_dvb_txt(cands[0])))
        else:
            missing.append(v.name)
    if missing:
        print(f"Skipping {len(missing)} video(s) with no annotations, e.g. {missing[:3]}")
    return pairs


def split_of(video_stem: str, val_frac=0.15, test_frac=0.15, salt="mbt") -> str:
    """Deterministic split by VIDEO (never by frame), so neighbouring, near-identical
    frames can't land in both train and test and inflate the scores."""
    h = int(hashlib.md5((salt + video_stem).encode()).hexdigest(), 16) % 10_000 / 10_000
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


def assign_splits(stems, val_frac=0.15, test_frac=0.15, salt="mbt"):
    """Hash split, then make sure val and test each get at least one video."""
    splits = {s: split_of(s, val_frac, test_frac, salt) for s in stems}
    ordered = sorted(stems, key=lambda s: hashlib.md5((salt + s).encode()).hexdigest())
    for need in ("test", "val"):
        if len(stems) >= 3 and need not in splits.values():
            vals = list(splits.values())
            # take from the biggest other split, keeping at least one video in each
            donor = max(("train", "val", "test"), key=vals.count)
            for s in ordered:
                if splits[s] == donor and vals.count(donor) > 1:
                    splits[s] = need
                    break
    return splits


def frame_target(objects, classes):
    """objects -> (label_idx, box_xywh_px or None, n_objects). Label 0 = none."""
    known = [o for o in objects if o[4] in classes]
    if not known:
        return 0, None, 0
    x, y, w, h, c = max(known, key=lambda o: o[2] * o[3])
    return classes.index(c) + 1, (x, y, w, h), len(known)


def stratified_splits(strata, val_frac=0.15, test_frac=0.15, seed=0):
    """{video_stem: stratum} -> {video_stem: "train"|"val"|"test"}, balanced per stratum.

    Videos are shuffled inside each stratum and laid end to end, then each position
    gets a golden-ratio (low-discrepancy) number in [0, 1): test below test_frac, val
    below test_frac + val_frac, train otherwise. Any run of consecutive positions, so
    every stratum, gets close to the target fractions, and rounding does not always
    fall the same way. Still split by VIDEO, never by frame.
    """
    import random
    rng = random.Random(seed)
    groups = defaultdict(list)
    for stem in sorted(strata):
        groups[strata[stem]].append(stem)
    ordered = []
    for key in sorted(groups):
        g = groups[key][:]
        rng.shuffle(g)
        ordered += g
    phi, u = (5 ** 0.5 - 1) / 2, rng.random()
    out = {}
    for stem in ordered:
        u = (u + phi) % 1.0
        out[stem] = "test" if u < test_frac else "val" if u < test_frac + val_frac else "train"
    return out
