"""
1) Results only (works with just the results/ folder):
    python show_results.py

2) Also test a trained checkpoint on a video (saves a few snapshot frames):
    python show_results.py --checkpoint runs/rgb+motion_seed0.pt --video some_clip.mpg
.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("out/show")
METRICS = ["AP50", "mean_iou", "recall@0.5", "frame_acc"]
MAIN = ["rgb", "rgb+rgb", "rgb+shuffled_motion", "rgb+motion", "motion"]


def load(name, results):
    p = Path(results) / name
    return json.loads(p.read_text()) if p.exists() else None


def show_ablation(results):
    d = load("ablation.json", results)
    if d is None:
        return print("no ablation.json")
    s = d["summary"]

    # table in the terminal
    print("\n=== Ablation (mean +- std over seeds) ===")
    print(f"{'condition':28s}" + "".join(f"{m:>16s}" for m in METRICS))
    for c, row in s.items():
        cells = "".join(f"{row[m][0]:>9.3f} +-{row[m][1]:.3f}" if m in row else f"{'-':>16s}" for m in METRICS)
        print(f"{c:28s}{cells}")

    # bar chart, the 5 main conditions
    conds = [c for c in MAIN if c in s]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 4))
    for ax, m in zip(axes, METRICS):
        ax.bar(conds, [s[c][m][0] for c in conds], yerr=[s[c][m][1] for c in conds], capsize=4,
               color=["#888", "#aaa", "#c9a", "#3a7", "#58c"][:len(conds)])
        ax.set_title(m)
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png", dpi=120)
    plt.close(fig)

    # hypothesis tests (paired bootstrap over videos)
    print("\n=== Paired comparisons (a - b, 95% CI) ===")
    for c in d.get("comparisons", []):
        if c.get("subset", "all") != "all":
            continue
        lo, hi = c["ci95"]
        verdict = "a better" if lo > 0 else ("b better" if hi < 0 else "no clear difference")
        print(f"{c['a']:>24s} vs {c['b']:<22s} diff={c['diff']:+.3f}  CI=[{lo:+.3f}, {hi:+.3f}]  -> {verdict}")


def show_noise(results):
    d = load("noise.json", results)
    if d is None:
        return print("no noise.json")
    s, sig = d["summary"], [str(x) for x in d["sigmas"]]
    mods = sorted({mod for model in s.values() for mod in model})
    fig, axes = plt.subplots(1, len(mods), figsize=(6 * len(mods), 4), squeeze=False)
    for ax, mod in zip(axes[0], mods):
        for model, by_mod in s.items():
            if mod in by_mod:
                ax.plot(d["sigmas"], [by_mod[mod][k][0] for k in sig], marker="o", label=model)
        ax.set_title(f"Gaussian noise on {mod} at test time")
        ax.set_xlabel("noise sigma")
        ax.set_ylabel(d.get("metric", "AP50"))
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "noise.png", dpi=120)
    plt.close(fig)


def show_missing(results):
    d = load("missing_modality.json", results)
    if d is None:
        return print("no missing_modality.json")
    ap = d["ap50"]
    models, cases = list(ap), ["both", "rgb blanked", "motion blanked"]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(cases)
    for i, case in enumerate(cases):
        xs = [j + i * w for j in range(len(models))]
        ax.bar(xs, [ap[m][case][0] for m in models], w, yerr=[ap[m][case][1] for m in models], capsize=3, label=case)
    ax.set_xticks([j + w for j in range(len(models))], models)
    ax.set_ylabel("AP50")
    ax.set_title("Missing modality at test time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "missing_modality.png", dpi=120)
    plt.close(fig)


def test_checkpoint(ckpt, video, n_snaps, threshold):
    """Run the trained model on a video and save a few frames with its prediction drawn on."""
    import cv2
    import torch
    from mbt_drone.common import get_device, label_names
    from mbt_drone.models import FrozenResNet34, load_checkpoint, preprocess
    from mbt_drone.motion import MotionBuffer

    device = get_device("auto")
    model, ck = load_checkpoint(ckpt, device)
    names, size, gain = label_names(ck["classes"]), ck["img_size"], ck["motion_gain"]
    rgb_bb = FrozenResNet34(ck.get("pretrained", True)).to(device)
    mot_bb = FrozenResNet34(ck.get("pretrained", True)).to(device)

    cap = cv2.VideoCapture(str(Path(video).expanduser()))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
    want = set(int(i) for i in torch.linspace(3, total - 1, n_snaps).tolist())
    buf, idx, snaps = MotionBuffer(), -1, []
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            mmap = buf.push(frame)
            if mmap is None or idx not in want:
                continue
            H, W = frame.shape[:2]
            r = rgb_bb(preprocess([cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)], size).to(device))
            m = mot_bb(preprocess([mmap], size, gain=gain).to(device))
            out = model(r if model.use_rgb else None, m if model.use_mot else None)
            p = out["logits"].softmax(-1)[0]
            score, cls = float(1 - p[0]), int(p[1:].argmax()) + 1
            title = f"frame {idx}: background ({1 - score:.2f})"
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if score >= threshold:
                x1, y1, x2, y2 = (out["box"][0].cpu().numpy() * [W, H, W, H]).astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 3)
                title = f"frame {idx}: {names[cls]} ({score:.2f})"
            snaps.append((img, title))
            print(title)
    cap.release()
    if not snaps:
        return print("No frames read from the video.")

    cols = min(3, len(snaps))
    rows = (len(snaps) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, title) in zip(axes.flat, snaps):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
    fig.suptitle(f"{Path(ckpt).name} on {Path(video).name}")
    fig.tight_layout()
    fig.savefig(OUT / "predictions.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--checkpoint", help="e.g. runs/rgb+motion_seed0.pt")
    ap.add_argument("--video", help="video to run the checkpoint on")
    ap.add_argument("--snaps", type=int, default=6, help="how many frames to show")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    show_ablation(a.results)
    show_noise(a.results)
    show_missing(a.results)
    if a.checkpoint:
        if not a.video:
            raise SystemExit("--checkpoint needs --video")
        test_checkpoint(a.checkpoint, a.video, a.snaps, a.threshold)
    print(f"\nPictures saved in {OUT.resolve()}")


if __name__ == "__main__":
    main()
