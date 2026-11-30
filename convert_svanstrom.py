"""Convert Svanström drone-detection dataset labels (*_LABELS.mat) to the pipeline's format.

The dataset (visible + IR videos of drones, birds, airplanes and helicopters, every
frame labelled) is on GitHub. Get only the visible-light videos:

    git clone --filter=blob:none --sparse https://github.com/DroneDetectionThesis/Drone-detection-dataset svanstrom
    cd svanstrom && git sparse-checkout set Data/Video_V && cd ..

Then:

    pip install mat-io
    python convert_svanstrom.py --data svanstrom/Data/Video_V --out ~/data/svanstrom_labels

and cache with  --videos svanstrom/Data/Video_V --annotations ~/data/svanstrom_labels \
                --classes drone bird airplane helicopter

The .mat files hold a MATLAB groundTruth object; `mat-io` reads it without MATLAB.
Each LabelData row is one frame (checked against the videos: same count, 30 fps), with
[x y w h] boxes per class in MATLAB's 1-based pixel coordinates. Frames with no box
are written as "none". These are human labels, so empty frames are real negatives.
"""
import argparse
from pathlib import Path

import numpy as np

CLASSES = ["DRONE", "BIRD", "AIRPLANE", "HELICOPTER"]


def read_label_rows(mat_path):
    """-> list (one per frame) of (time_seconds, [(x, y, w, h, class_lower), ...])."""
    import matio
    gt = matio.load_from_mat(str(mat_path))["gTruth"].properties["any"][0, 0]
    ld = gt["LabelData"]
    names = [n for n in ld.dtype.names if n != "Time"]
    rows = []
    for r in ld[:, 0]:
        t = np.asarray(r["Time"]).astype("timedelta64[ns]").astype(np.int64).item() / 1e9
        objs = []
        for n in names:
            cell = np.asarray(r[n])
            if cell.dtype.names and "Position" in cell.dtype.names:   # rare struct form
                cell = np.concatenate([np.asarray(p, dtype=float).reshape(-1, 4)
                                       for p in cell["Position"].ravel()]) if cell.size else cell
            b = np.asarray(cell, dtype=float)
            if b.size == 0:
                continue
            for x, y, w, h in b.reshape(-1, 4):
                objs.append((x - 1, y - 1, w, h, n.lower()))   # 1-based -> 0-based
        rows.append((t, objs))
    return rows


def video_fps(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps or None


def convert(mat_path, out_dir, video=None):
    rows = read_label_rows(mat_path)
    fps = video_fps(video) if video is not None and Path(video).exists() else None
    lines, used = [], set()
    for i, (t, objs) in enumerate(rows):
        f = int(round(t * fps)) if fps else i
        if f in used:          # never let rounding put two rows on one frame
            f = i
        used.add(f)
        line = f"{f} {len(objs)}" + "".join(f" {x:.1f} {y:.1f} {w:.1f} {h:.1f} {c}" for x, y, w, h, c in objs)
        lines.append(line)
    stem = Path(mat_path).name.replace("_LABELS.mat", "")
    (Path(out_dir) / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return stem, len(rows), sum(1 for _, o in rows if o)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with V_*.mp4 and V_*_LABELS.mat")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, out = Path(a.data).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    mats = sorted(data.rglob("*_LABELS.mat"))
    if not mats:
        raise SystemExit(f"No *_LABELS.mat under {data}")
    totals = {}
    for k, m in enumerate(mats, 1):
        video = m.with_name(m.name.replace("_LABELS.mat", ".mp4"))
        stem, n, npos = convert(m, out, video)
        cls = stem.split("_")[1].lower() if stem.count("_") >= 2 else "?"
        totals.setdefault(cls, [0, 0, 0])
        totals[cls][0] += 1
        totals[cls][1] += n
        totals[cls][2] += npos
        print(f"[{k}/{len(mats)}] {stem}: {n} frames, {npos} with a box")
    print("\nclass       videos  frames  boxed")
    for c, (v, n, p) in sorted(totals.items()):
        print(f"{c:<11}{v:>6}{n:>8}{p:>7}")
    print("Labels in", out.resolve())


if __name__ == "__main__":
    main()
