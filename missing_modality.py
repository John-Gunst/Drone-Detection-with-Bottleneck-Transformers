"""Missing-modality test (inference only, on cached tokens; ~1 min).

Every trained rgb+motion model (with and without modality dropout) is scored on the test
split three ways: both streams, RGB blanked (all-zero tokens), motion blanked. A model that
can fall back on the remaining stream keeps a usable AP50 when one is blanked. The models
are compared with the same paired, video-level bootstrap as the main ablation, and the
single-stream models (rgb, motion) are listed as the reference for "the other stream alone".

    python missing_modality.py --cache cache/dvb_384
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mbt_drone.common import get_device
from mbt_drone.metrics import bootstrap_ap_diff, evaluate
from mbt_drone.models import load_checkpoint
from mbt_drone.packed import PackedSplit
from mbt_drone.train import autocast

SETTINGS = ("both", "rgb blanked", "motion blanked")


@torch.no_grad()
def predict_blanked(model, split, setting, device, batch=256, amp=True):
    model.eval()
    scores, classes, boxes = [], [], []
    for i in range(0, len(split), batch):
        idx = slice(i, i + batch)
        r = split.tokens("rgb", idx).to(device)
        m = split.tokens("mot", idx).to(device)
        if setting == "rgb blanked":
            r = torch.zeros_like(r)
        elif setting == "motion blanked":
            m = torch.zeros_like(m)
        with autocast(device, amp):
            out = model(r, m)
        p = out["logits"].float().softmax(-1)
        scores.append((1 - p[:, 0]).cpu())
        classes.append((p[:, 1:].argmax(-1) + 1).cpu())
        boxes.append(out["box"].float().cpu())
    return {"score": torch.cat(scores).numpy(), "cls": torch.cat(classes).numpy(),
            "box": torch.cat(boxes).numpy()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = get_device(a.device)
    res = Path(a.results)
    runs = json.loads((res / "ablation_runs.json").read_text())
    summary = json.loads((res / "ablation.json").read_text())["summary"]
    fused = [r for r in runs if r["condition"] == "rgb+motion" and r.get("fusion", "bottleneck") == "bottleneck"]
    names = list(dict.fromkeys(r["name"] for r in fused))
    test = PackedSplit(a.cache, "test", ("rgb", "mot"))

    preds = {n: {s: [] for s in SETTINGS} for n in names}
    ap50 = {n: {s: [] for s in SETTINGS} for n in names}
    for r in fused:
        model, ck = load_checkpoint(r["checkpoint"], device)
        for s in SETTINGS:
            p = predict_blanked(model, test, s, device, amp=ck.get("amp", True))
            preds[r["name"]][s].append(p)
            ap50[r["name"]][s].append(evaluate(p, test.y)["AP50"])
        print(f"{r['name']} seed {r['seed']}: " + ", ".join(f"{s} {ap50[r['name']][s][-1]:.3f}" for s in SETTINGS))

    table = {n: {s: [float(np.mean(v)), float(np.std(v))] for s, v in d.items()} for n, d in ap50.items()}
    reference = {"rgb only": summary.get("rgb", {}).get("AP50"), "motion only": summary.get("motion", {}).get("AP50")}
    comps = []
    for ca, cb in (("rgb+motion/mdrop", "rgb+motion"), ("rgb+motion/mdrop+naug", "rgb+motion/mdrop")):
        if ca in preds and cb in preds:
            for s in SETTINGS:
                c = bootstrap_ap_diff(preds[ca][s], preds[cb][s], test.y, test.y["video"], n_boot=a.n_boot)
                comps.append({"a": ca, "b": cb, "setting": s, **c})

    print(f"\n{'model':<20}" + "".join(f"{s:>18}" for s in SETTINGS))
    for n, d in table.items():
        print(f"{n:<20}" + "".join(f"{d[s][0]:>11.3f}±{d[s][1]:.3f}" for s in SETTINGS))
    ref = ", ".join(f"{k} model {v[0]:.3f}" for k, v in reference.items() if v)
    if ref:
        print("reference (single-stream models):", ref)
    if comps:
        print("\nPaired ΔAP50 = A − B (95% interval over test videos)")
        for c in comps:
            print(f"  {c['a']} − {c['b']:<18} {c['setting']:<16} {c['diff']:+.3f} "
                  f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
    (res / "missing_modality.json").write_text(json.dumps(
        {"ap50": table, "reference_single_stream": reference, "comparisons": comps,
         "seeds": {n: [r["seed"] for r in fused if r["name"] == n] for n in names}}, indent=2))
    print(f"Saved {res}/missing_modality.json")


if __name__ == "__main__":
    main()
