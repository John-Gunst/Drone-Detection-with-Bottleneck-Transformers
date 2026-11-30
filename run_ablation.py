"""Step 2: the controlled experiment. Same recipe for every condition, several seeds.

Conditions (see mbt_drone/conditions.py):
    rgb, rgb+rgb (capacity control), rgb+shuffled_motion (information control),
    rgb+motion (main), motion
Main test (H1): rgb+motion vs rgb+rgb, compared on the same test videos with a
video-level bootstrap, overall and per distance bin (H2). Drone<->bird confusion
is compared with the same paired bootstrap (H3). H2 is also broken down by class and
for drone videos by distance, since distance and class overlap in this dataset.

    python run_ablation.py --cache cache/dvb_384 --seeds 0 1 2 --epochs 20
    python run_ablation.py --cache cache/dvb_384 --fusion-compare   # + concat/joint on rgb+motion

Finished runs are kept in results/ablation_runs.json; re-running the command skips
them, so a crash or Ctrl-C loses at most the run in progress. --fresh starts over.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from mbt_drone.conditions import CONDITIONS, COMPARISONS, run_name
from mbt_drone.metrics import JOHNSON_BINS, DISTANCE_BINS, bootstrap_ap_diff, bootstrap_confusion_diff
from mbt_drone.models import attention_pairs
from mbt_drone.packed import load_pack_info
from mbt_drone.train import load_splits, load_meta, train_condition


def mean_std(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return float("nan"), float("nan")
    return float(np.mean(xs)), float(np.std(xs))


def confusion_rate(cm, true, pred):
    cm = np.asarray(cm)
    tot = cm[true].sum()
    return float(cm[true, pred] / tot) if tot else float("nan")


def summarise(runs, n_tokens, n_bottleneck, classes):
    summary = {}
    for name in dict.fromkeys(r["name"] for r in runs):
        rs = [r for r in runs if r["name"] == name]
        s = {"condition": rs[0]["condition"], "fusion": rs[0]["fusion"], "variant": rs[0]["variant"],
             "seeds": [r["seed"] for r in rs], "trainable_params": rs[0]["trainable_params"],
             "attn_pairs_per_fusion_layer": attention_pairs(rs[0]["variant"], n_tokens, n_bottleneck)}
        for k in ("AP50", "mean_iou", "frame_acc", "recall@0.5", "false_alarm_rate"):
            s[k] = mean_std([r[k] for r in rs])
        s["by_size"] = {b: mean_std([r["by_size"][b]["recall@0.5"] for r in rs]) for _, _, b in JOHNSON_BINS}
        s["by_size_n"] = {b: rs[0]["by_size"][b]["n"] for _, _, b in JOHNSON_BINS}
        dists = rs[0].get("by_distance", {})
        s["by_distance"] = {d: {"AP50": mean_std([r["by_distance"][d]["AP50"] for r in rs]),
                                "recall@0.5": mean_std([r["by_distance"][d]["recall@0.5"] for r in rs]),
                                "n_frames": dists[d]["n_frames"]} for d in dists}
        if "drone" in classes and "bird" in classes and "confusion" in rs[0]:
            d, b = classes.index("drone") + 1, classes.index("bird") + 1
            s["drone_as_bird"] = mean_std([confusion_rate(r["confusion"], d, b) for r in rs])
            s["bird_as_drone"] = mean_std([confusion_rate(r["confusion"], b, d) for r in rs])
        summary[name] = s
    return summary


# Comparisons that also get the per-class and drone-by-distance breakdowns (H2 without
# the class confound: distance bins and object classes overlap a lot in this dataset).
DETAILED = {("rgb+motion", "rgb+rgb"), ("rgb+motion", "rgb"),
            ("rgb+motion/mdrop+naug", "rgb+rgb/mdrop+naug"), ("rgb+motion/mdrop+naug", "rgb/naug")}


def split_id(pack):
    """Fingerprint of which videos are in which split. Runs from another split are never reused."""
    key = json.dumps({s: sorted(v["videos"]) for s, v in pack["splits"].items()}, sort_keys=True)
    return hashlib.md5(key.encode()).hexdigest()[:12]


def video_class(test_y, classes):
    """Per-frame class of the frame's VIDEO (majority non-zero label), 0 if unknown."""
    out = np.zeros(len(test_y["video"]), np.int64)
    for v in np.unique(test_y["video"]):
        m = test_y["video"] == v
        lab = test_y["label"][m]
        lab = lab[lab > 0]
        if len(lab):
            out[m] = np.bincount(lab).argmax()
    return out


def subsets_for(test_y, classes, detailed):
    subs = [("all", None)]
    has_dist = "dist" in test_y
    if has_dist:
        subs += [(n, test_y["dist"] == c) for c, n in DISTANCE_BINS if (test_y["dist"] == c).any()]
    if detailed:
        vc = video_class(test_y, classes)
        subs += [(f"class:{name}", vc == i + 1) for i, name in enumerate(classes) if (vc == i + 1).any()]
        if has_dist and "drone" in classes:
            d = classes.index("drone") + 1
            subs += [(f"drone/{n}", (vc == d) & (test_y["dist"] == c)) for c, n in DISTANCE_BINS
                     if ((vc == d) & (test_y["dist"] == c)).any()]
    return subs


def load_preds(runs, test_y):
    preds = {}
    for r in runs:
        with np.load(r["test_pred"]) as z:
            assert np.array_equal(z["frame"], test_y["frame"]), "test frames changed; re-run with --fresh"
            preds.setdefault(r["name"], {})[r["seed"]] = {k: z[k] for k in ("score", "cls", "box")}
    return preds


def paired(preds, a, b):
    seeds = sorted(set(preds.get(a, {})) & set(preds.get(b, {})))
    return seeds, [preds[a][s] for s in seeds], [preds[b][s] for s in seeds]


def compare(preds, test_y, classes, n_boot):
    """Paired, video-level bootstrap of AP50 differences for every comparison we have runs for."""
    out = []
    for a, b, meaning in COMPARISONS:
        seeds, pa, pb = paired(preds, a, b)
        if not seeds:
            continue
        for sub, mask in subsets_for(test_y, classes, (a, b) in DETAILED):
            res = bootstrap_ap_diff(pa, pb, test_y, test_y["video"], mask=mask, n_boot=n_boot)
            if res:
                out.append({"a": a, "b": b, "meaning": meaning, "subset": sub, "seeds": seeds, **res})
    return out


def compare_confusion(preds, test_y, classes, n_boot):
    """H3: does motion lower drone<->bird confusion? Paired video-level bootstrap of the rates."""
    if "drone" not in classes or "bird" not in classes:
        return []
    d, b = classes.index("drone") + 1, classes.index("bird") + 1
    out = []
    for a, c, meaning in COMPARISONS:
        if (a, c) not in DETAILED and (a, c) != ("rgb+motion", "rgb+shuffled_motion"):
            continue
        seeds, pa, pb = paired(preds, a, c)
        if not seeds:
            continue
        for name, t, p in (("drone→bird", d, b), ("bird→drone", b, d)):
            res = bootstrap_confusion_diff(pa, pb, test_y, test_y["video"], t, p, n_boot=n_boot)
            if res:
                out.append({"a": a, "b": c, "confusion": name, "seeds": seeds, **res})
    return out


def print_tables(summary, comparisons, confusions=()):
    f = lambda ms: "  n/a  " if math.isnan(ms[0]) else f"{ms[0]:.3f}±{ms[1]:.3f}"
    print(f"\n{'condition':<24} {'AP50':>13} {'mean IoU':>13} {'frame acc':>13} {'drone→bird':>13} {'params':>8}")
    for v, s in summary.items():
        db = f(s["drone_as_bird"]) if "drone_as_bird" in s else "  n/a  "
        print(f"{v:<24} {f(s['AP50']):>13} {f(s['mean_iou']):>13} {f(s['frame_acc']):>13} {db:>13} "
              f"{s['trainable_params'] / 1e6:>7.2f}M")
    dists = [n for _, n in DISTANCE_BINS if any(n in s["by_distance"] for s in summary.values())]
    if dists:
        print(f"\nAP50 by distance\n{'condition':<24}" + "".join(f"{d:>14}" for d in dists))
        for v, s in summary.items():
            print(f"{v:<24}" + "".join(f"{f(s['by_distance'][d]['AP50']) if d in s['by_distance'] else 'n/a':>14}"
                                       for d in dists))
    if comparisons:
        print("\nPaired comparisons (ΔAP50 = A − B, 95% interval from resampling test videos)")
        print(f"{'A':<22} {'B':<22} {'subset':<18} {'ΔAP50':>8} {'95% interval':>18} {'P(A≤B)':>8} {'videos':>7}")
        for c in comparisons:
            print(f"{c['a']:<22} {c['b']:<22} {c['subset']:<18} {c['diff']:>+8.3f} "
                  f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] {c['share_a_not_better']:>8.3f} {c['n_videos']:>7}")
        print("An interval that excludes 0 is a difference the test set can actually resolve.")
    if confusions:
        print("\nH3 confusion (Δrate = A − B; negative = A confuses less)")
        print(f"{'A':<22} {'B':<22} {'confusion':<11} {'rate A':>7} {'rate B':>7} {'Δrate':>8} "
              f"{'95% interval':>18} {'videos':>7}")
        for c in confusions:
            print(f"{c['a']:<22} {c['b']:<22} {c['confusion']:<11} {c['rate_a']:>7.3f} {c['rate_b']:>7.3f} "
                  f"{c['diff']:>+8.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] {c['n_videos']:>7}")
    if all(math.isnan(s["false_alarm_rate"][0]) for s in summary.values()):
        print("\nfalse-alarm rate: n/a (test set has almost no empty frames)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--fusion", default="bottleneck", choices=["bottleneck", "concat", "joint"],
                    help="fusion block for the two-stream conditions")
    ap.add_argument("--fusion-compare", action="store_true",
                    help="also train rgb+motion with concat and joint fusion (side experiment)")
    ap.add_argument("--mdrop", type=float, default=0.0, metavar="P",
                    help="also train rgb+motion with modality dropout: each stream blanked with "
                         "probability P per training sample, never both (side experiment)")
    ap.add_argument("--naug", type=float, default=0.0, metavar="P",
                    help="also train rgb+motion with RGB noise augmentation (noisy tokens for a "
                         "fraction P of samples; combined with --mdrop if given). Needs "
                         "cache_noisy_rgb.py first")
    ap.add_argument("--naug-baselines", action="store_true",
                    help="with --naug: also train rgb (noise aug) and rgb+rgb (same recipe as the "
                         "augmented rgb+motion), so H1 can be tested under the augmented recipe")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--fusion-start", type=int, default=2)
    ap.add_argument("--bottleneck", type=int, default=4)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--fresh", action="store_true", help="ignore finished runs and retrain everything")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true", help="train in fp32 (about 4x slower on the GPU)")
    a = ap.parse_args()

    plan = [(c, a.fusion, 0.0, 0.0) for c in a.conditions]
    if a.fusion_compare:
        plan += [("rgb+motion", f, 0.0, 0.0) for f in ("bottleneck", "concat", "joint")]
    if a.mdrop > 0:
        plan += [("rgb+motion", "bottleneck", a.mdrop, 0.0)]
    if a.naug > 0:
        plan += [("rgb+motion", "bottleneck", a.mdrop, a.naug)]
        if a.naug_baselines:
            plan += [("rgb", "bottleneck", 0.0, a.naug), ("rgb+rgb", "bottleneck", a.mdrop, a.naug)]
    plan = list(dict.fromkeys(plan))

    pack = load_pack_info(a.cache)
    sid = split_id(pack)
    data = load_splits(a.cache, [p[0] for p in plan])
    print(f"packed cache: every {pack['every']} cached frame(s); streams on disk, read per batch")
    for s, d in data.items():
        print(f"{s:>5}: {len(d.videos)} videos, {len(d)} frames ({int((d.y['label'] > 0).sum())} with objects)")

    res_dir = Path(a.results)
    res_dir.mkdir(parents=True, exist_ok=True)
    runs_path = res_dir / "ablation_runs.json"
    runs = [] if a.fresh or not runs_path.exists() else json.loads(runs_path.read_text())
    n_old = len(runs)
    runs = [r for r in runs if "name" in r and r.get("split_id") == sid
            and Path(r["checkpoint"]).exists() and Path(r["test_pred"]).exists()]
    if len(runs) < n_old:
        print(f"ignoring {n_old - len(runs)} saved run(s) from another split or with missing files")
    done = {(r["name"], r["seed"]) for r in runs}

    for cond, fusion, mdrop, naug in plan:
        name = run_name(cond, fusion, mdrop, naug)
        for seed in a.seeds:
            if (name, seed) in done:
                print(f"{name} seed {seed}: already done, skipping")
                continue
            res = train_condition(cond, a.cache, a.runs, fusion, seed, a.epochs, a.batch,
                                  layers=a.layers, fusion_start=a.fusion_start,
                                  n_bottleneck=a.bottleneck, dim=a.dim, heads=a.heads,
                                  device=a.device, data=data, amp=not a.no_amp, mdrop=mdrop, naug=naug)
            res["split_id"] = sid
            runs.append(res)
            print(f"{name} seed {seed}: test AP50 {res['AP50']:.3f}, IoU {res['mean_iou']:.3f}")
            runs_path.write_text(json.dumps(runs, indent=2))   # saved as we go

    wanted = {(run_name(*p), s) for p in plan for s in a.seeds}
    runs = [r for r in runs if (r["name"], r["seed"]) in wanted]
    meta = load_meta(a.cache)
    summary = summarise(runs, data["train"].n_tokens, a.bottleneck, meta["classes"])
    print(f"\nbootstrapping comparisons ({a.n_boot} resamples)...")
    preds = load_preds(runs, data["test"].y)
    comparisons = compare(preds, data["test"].y, meta["classes"], a.n_boot)
    confusions = compare_confusion(preds, data["test"].y, meta["classes"], a.n_boot)
    payload = {"summary": summary, "comparisons": comparisons, "confusion_comparisons": confusions,
               "config": vars(a), "split_id": sid, "split_method": meta.get("split_method"),
               "cache_meta": {k: meta[k] for k in ("img_size", "n_tokens", "classes", "stride",
                                                     "neg_keep", "pretrained")},
               "pack_every": pack["every"],
               "split_frames": {s: len(d) for s, d in data.items()},
               "split_videos": {s: len(d.videos) for s, d in data.items()}}
    (res_dir / "ablation.json").write_text(json.dumps(payload, indent=2))
    print_tables(summary, comparisons, confusions)
    print(f"\nSaved {res_dir}/ablation.json")


if __name__ == "__main__":
    main()
