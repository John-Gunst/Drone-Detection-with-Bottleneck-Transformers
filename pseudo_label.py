"""Make Drone-vs-Bird style labels with your own YOLO drone detector (pseudo-labels).

For every frame, the most confident drone box from YOLO becomes the label. Two filters
keep bad boxes out:
  * confidence: only boxes >= --conf become labels
  * temporal support: a box must have a nearby detection in at least --min-support of
    the --window frames on either side. Real drones move smoothly; one-frame hits on a
    bird or a bug usually don't.

Frames without a kept box are left OUT of the file (not labelled "none"), because
every video contains a drone and a missing box usually means YOLO missed it. Cache with
`cache_features.py --skip-unlabeled` so those frames are skipped instead of becoming
false negatives.

    python pseudo_label.py --videos ~/data/dvb/videos --weights ~/yolo/best.pt \
        --out ~/data/dvb/pseudo_labels --imgsz 1280

These are YOLO's labels, not ground truth: hand-check the test videos (render them with
demo.py --annotations) before reporting numbers, and say on the metrics slide that
training labels are pseudo-labels.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mbt_drone.common import VIDEO_EXTS


def pick_classes(names, wanted):
    """names: {id: name} from the YOLO model. wanted: list of names/ids, or None = auto."""
    if wanted:
        ids = []
        for w in wanted:
            if w.isdigit():
                ids.append(int(w))
            else:
                ids += [i for i, n in names.items() if n.lower() == w.lower()]
        if not ids:
            raise SystemExit(f"None of {wanted} are in the model's classes: {names}")
        return sorted(set(ids))
    if len(names) == 1:
        return [next(iter(names))]
    ids = [i for i, n in names.items() if any(k in n.lower() for k in ("drone", "uav"))]
    if not ids:
        raise SystemExit(f"Can't tell which class is the drone; pass --class. Model classes: {names}")
    return ids


def detect_video(model, video, class_ids, imgsz, conf_floor, device, max_frames=None):
    """Returns a list (one per frame) of None or (x1, y1, x2, y2, conf) for the best box."""
    dets = []
    kw = dict(source=str(video), stream=True, conf=conf_floor, imgsz=imgsz, classes=class_ids,
              verbose=False)
    if device:
        kw["device"] = device
    for res in model.predict(**kw):
        b = res.boxes
        if b is None or len(b) == 0:
            dets.append(None)
        else:
            k = int(b.conf.argmax())
            x1, y1, x2, y2 = b.xyxy[k].tolist()
            dets.append((x1, y1, x2, y2, float(b.conf[k])))
        if max_frames and len(dets) >= max_frames:
            break
    return dets


def temporal_filter(dets, conf, window, min_support, max_jump_px):
    """Keep detections >= conf that have >= min_support neighbours within `window` frames
    whose centre is within max_jump_px per frame of separation."""
    n = len(dets)
    centers = [None if d is None else ((d[0] + d[2]) / 2, (d[1] + d[3]) / 2) for d in dets]
    keep = [None] * n
    for i, d in enumerate(dets):
        if d is None or d[4] < conf:
            continue
        support = 0
        for j in range(max(0, i - window), min(n, i + window + 1)):
            if j == i or centers[j] is None:
                continue
            dist = np.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1])
            if dist <= max_jump_px * abs(i - j):
                support += 1
        if support >= min_support:
            keep[i] = d
    return keep


def write_dvb(path, kept, label="drone", negatives=None):
    """Drone-vs-Bird format. Frames with no kept box are omitted unless listed in negatives."""
    lines = []
    for i, d in enumerate(kept):
        if d is not None:
            x1, y1, x2, y2, _ = d
            lines.append(f"{i} 1 {x1:.0f} {y1:.0f} {x2 - x1:.0f} {y2 - y1:.0f} {label}")
        elif negatives is not None and i in negatives:
            lines.append(f"{i} 0")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--weights", required=True, help="your YOLO 11x .pt file")
    ap.add_argument("--out", required=True, help="folder for <video stem>.txt label files")
    ap.add_argument("--class", dest="cls", nargs="+", help="drone class name(s) or id(s); default: auto")
    ap.add_argument("--conf", type=float, default=0.5, help="min confidence for a label")
    ap.add_argument("--imgsz", type=int, default=1280, help="YOLO input size; large helps tiny drones")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min-support", type=int, default=3)
    ap.add_argument("--max-jump", type=float, default=0.03,
                    help="max centre movement per frame, as a fraction of the frame diagonal")
    ap.add_argument("--write-negatives", action="store_true",
                    help="label frames with no detection at all as 'none' (risky if YOLO misses drones)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--device", default="", help="'' = YOLO's default, 'cpu', or '0'")
    a = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    model = YOLO(str(Path(a.weights).expanduser()))
    class_ids = pick_classes(model.names, a.cls)
    print("Drone class(es):", {i: model.names[i] for i in class_ids})
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in Path(a.videos).expanduser().rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit("No videos found")

    report = {}
    for k, v in enumerate(videos, 1):
        cap = cv2.VideoCapture(str(v))
        W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        dets = detect_video(model, v, class_ids, a.imgsz, min(0.1, a.conf), a.device, a.max_frames)
        kept = temporal_filter(dets, a.conf, a.window, a.min_support, a.max_jump * float(np.hypot(W, H)))
        negatives = {i for i, d in enumerate(dets) if d is None} if a.write_negatives else None
        write_dvb(out / f"{v.stem}.txt", kept, negatives=negatives)
        n_raw = sum(d is not None and d[4] >= a.conf for d in dets)
        n_kept = sum(d is not None for d in kept)
        report[v.stem] = {"frames": len(dets), "confident": n_raw, "kept": n_kept}
        print(f"[{k}/{len(videos)}] {v.name}: {len(dets)} frames, {n_raw} confident, "
              f"{n_kept} kept after temporal filter ({n_kept / max(len(dets), 1):.0%})")
    (out / "pseudo_label_report.json").write_text(json.dumps(
        {"weights": str(a.weights), "conf": a.conf, "imgsz": a.imgsz, "window": a.window,
         "min_support": a.min_support, "max_jump": a.max_jump, "videos": report}, indent=2))
    print("Labels in", out.resolve())


if __name__ == "__main__":
    main()
