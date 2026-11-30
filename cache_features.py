"""Step 1: frame differencing + frozen ResNet34 features, cached to disk once.

Example (Drone-vs-Bird layout, annotations next to or apart from the videos):
    python cache_features.py --videos ~/data/dvb/videos --annotations ~/data/dvb/annotations \
        --out cache/dvb_384 --img-size 384 --stride 3
"""
import argparse
import json
import time
from pathlib import Path

import torch

from mbt_drone.common import DEFAULT_CLASSES, get_device, describe_device
from mbt_drone.data import find_videos, assign_splits
from mbt_drone.features import extract_video
from mbt_drone.models import FrozenResNet34


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="folder of videos (searched recursively)")
    ap.add_argument("--annotations", help="folder of per-video .txt files (default: --videos)")
    ap.add_argument("--ann-csv", help="single CSV with video,frame,x,y,w,h,class instead")
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--img-size", type=int, default=384, help="multiple of 32; 384 -> 12x12 tokens")
    ap.add_argument("--stride", type=int, default=3, help="keep every Nth frame")
    ap.add_argument("--neg-keep", type=float, default=0.3, help="fraction of empty frames kept")
    ap.add_argument("--motion-gain", type=float, default=4.0)
    ap.add_argument("--frame-offset", type=int, default=0,
                    help="add to video frame index before looking up labels (1 if labels start at 1)")
    ap.add_argument("--skip-unlabeled", action="store_true",
                    help="skip frames missing from the label file (use with pseudo_label.py output)")
    ap.add_argument("--max-frames-per-video", type=int)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true", help="random backbones (testing only)")
    a = ap.parse_args()
    assert a.img_size % 32 == 0

    device = get_device(a.device)
    print("Device:", describe_device(device))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = [c.lower() for c in a.classes]

    pairs = find_videos(a.videos, a.annotations, a.ann_csv)
    if not pairs:
        raise SystemExit("No labelled videos found")
    splits = assign_splits([v.stem for v, _ in pairs], a.val_frac, a.test_frac)
    old_meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    if old_meta.get("split_method") and set(old_meta["splits"]) == {v.stem for v, _ in pairs}:
        splits = old_meta["splits"]          # keep the stratified split made by resplit.py
        print("Keeping the existing", old_meta["split_method"]["type"], "split from meta.json")
    meta = {"img_size": a.img_size, "n_tokens": (a.img_size // 32) ** 2, "classes": classes,
            "motion_gain": a.motion_gain, "stride": a.stride, "neg_keep": a.neg_keep,
            "frame_offset": a.frame_offset, "skip_unlabeled": a.skip_unlabeled, "pretrained": not a.no_pretrained,
            "splits": splits, **({"split_method": old_meta["split_method"]} if splits is old_meta.get("splits") else {}),
            "videos": {v.stem: str(v.resolve()) for v, _ in pairs}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    counts = {s: list(splits.values()).count(s) for s in ("train", "val", "test")}
    print(f"{len(pairs)} videos -> split by video: {counts}")

    rgb_bb = FrozenResNet34(not a.no_pretrained).to(device)
    mot_bb = FrozenResNet34(not a.no_pretrained).to(device)

    t0 = time.time()
    for i, (video, ann) in enumerate(pairs, 1):
        dst = out / f"{video.stem}.pt"
        if dst.exists():
            print(f"[{i}/{len(pairs)}] {video.name}: cached already")
            continue
        d = extract_video(video, ann, classes, rgb_bb, mot_bb, device, a.img_size, a.stride,
                          a.neg_keep, a.motion_gain, a.frame_offset, batch=a.batch,
                          max_frames=a.max_frames_per_video, seed=i,
                          skip_unlabeled=a.skip_unlabeled)
        if d is None:
            print(f"[{i}/{len(pairs)}] {video.name}: no frames kept")
            continue
        torch.save(d, dst)
        n, npos = len(d["label"]), int((d["label"] > 0).sum())
        print(f"[{i}/{len(pairs)}] {video.name} ({splits[video.stem]}): {n} frames, "
              f"{npos} with objects, {time.time() - t0:.0f}s elapsed")
    print("Done. Cache:", out.resolve())


if __name__ == "__main__":
    main()
