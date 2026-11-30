"""Step 1b: pack the per-video feature cache into memory-mapped files (one-time, minutes).

Training reads batches straight from these files instead of loading the whole
cache into RAM, which is what ran the machine out of memory. Reads one video at a
time, so this step itself needs only ~100 MB of RAM. Needs about as much free disk
as the cache (or half with --every 2).

    python pack_cache.py --cache cache/dvb_384 \
        --description ~/data/svanstrom/Data/Video_dataset_description.xlsx
"""
import argparse
from collections import Counter
from pathlib import Path

from mbt_drone.packed import pack_cache, read_distance_bins


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--every", type=int, default=1,
                    help="keep every Nth cached frame (2 halves disk use and epoch time)")
    ap.add_argument("--description", help="Svanström Video_dataset_description.xlsx, for the "
                                          "close/medium/distant breakdown (optional)")
    a = ap.parse_args()
    distance = None
    if a.description:
        distance = read_distance_bins(Path(a.description).expanduser())
        print("distance bins (all V videos):", dict(Counter(v for k, v in distance.items() if k.startswith("V_"))))
    info = pack_cache(a.cache, every=a.every, distance=distance)
    for split, s in info["splits"].items():
        if s.get("distance"):
            print(f"{split:>5} videos by distance: {dict(Counter(s['distance']))}")
    print("Packed into", (Path(a.cache) / "packed").resolve())


if __name__ == "__main__":
    main()
