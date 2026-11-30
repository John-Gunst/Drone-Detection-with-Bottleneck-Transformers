"""Replace the hash-based video split with one stratified by class x distance, then re-pack.

The hash split came out unbalanced (e.g. 16 of 37 val videos were helicopters, test had
5 birds). The split only lives in cache meta.json, so no features are re-extracted.
The old split is saved next to it as meta.splits_<timestamp>.json.

    python resplit.py --cache cache/dvb_384 \
        --description ~/data/svanstrom/Data/Video_dataset_description.xlsx
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

from mbt_drone.data import stratified_splits
from mbt_drone.packed import pack_cache, read_distance_bins

SPLITS = ("train", "val", "test")


def video_class(stem):
    return stem.split("_")[1].lower() if stem.count("_") >= 2 else "?"


def table(splits, dist):
    classes = sorted({video_class(s) for s in splits})
    print(f"{'':>6}" + "".join(f"{c:>11}" for c in classes) + "".join(f"{d:>9}" for d in ("close", "medium", "distant")))
    for sp in SPLITS:
        stems = [s for s, v in splits.items() if v == sp]
        cc, dc = Counter(map(video_class, stems)), Counter(dist.get(s, "?") for s in stems)
        print(f"{sp:>6}" + "".join(f"{cc[c]:>11}" for c in classes) + "".join(f"{dc[d]:>9}" for d in ("close", "medium", "distant")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--description", required=True, help="Svanström Video_dataset_description.xlsx")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=1, help="passed to the re-pack")
    a = ap.parse_args()

    cache = Path(a.cache)
    meta_path = cache / "meta.json"
    meta = json.loads(meta_path.read_text())
    dist = read_distance_bins(Path(a.description).expanduser())
    missing = [s for s in meta["splits"] if s not in dist]
    if missing:
        print(f"warning: {len(missing)} videos have no distance class, e.g. {missing[:3]}")

    print("old split:")
    table(meta["splits"], dist)
    new = stratified_splits({s: (video_class(s), dist.get(s, "?")) for s in meta["splits"]},
                            a.val_frac, a.test_frac, a.seed)
    print("\nnew split (stratified by class x distance):")
    table(new, dist)

    backup = cache / f"meta.splits_{time.strftime('%Y%m%d_%H%M%S')}.json"
    backup.write_text(json.dumps({"splits": meta["splits"]}, indent=2))
    meta["splits"] = new
    meta["split_method"] = {"type": "stratified class x distance", "seed": a.seed,
                            "val_frac": a.val_frac, "test_frac": a.test_frac}
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"\nold split saved to {backup}; meta.json updated. Re-packing...")
    pack_cache(cache, every=a.every, distance=dist)
    print("Done. Results from runs on the old split are not comparable: train with --fresh.")


if __name__ == "__main__":
    main()
