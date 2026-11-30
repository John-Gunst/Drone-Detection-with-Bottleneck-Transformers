"""Tiny synthetic dataset for smoke-testing the pipeline (NOT for results).

Writes videos with a drifting sky background and one small moving object (a dark
"drone" cross or a flapping "bird"), plus Drone-vs-Bird style annotation files.

    python make_synthetic.py --out synthetic --videos 8 --frames 90
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def sky(h, w, rng):
    y = np.linspace(0, 1, h)[:, None]
    base = np.stack([200 - 60 * y, 170 - 40 * y, 120 - 30 * y], -1) * np.ones((1, w, 1))
    clouds = cv2.GaussianBlur(rng.normal(0, 25, (h // 8, w // 8)).astype(np.float32), (0, 0), 3)
    clouds = cv2.resize(clouds, (w, h))[..., None]
    return np.clip(base + clouds, 0, 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic")
    ap.add_argument("--videos", type=int, default=8)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W, H = a.width, a.height

    for v in range(a.videos):
        rng = np.random.default_rng(v)
        cls = "drone" if v % 3 else "bird"
        bg = sky(H, W * 2, rng)
        size0, size1 = rng.uniform(6, 20), rng.uniform(15, 45)
        p0 = np.array([rng.uniform(0.1, 0.4) * W, rng.uniform(0.2, 0.8) * H])
        p1 = np.array([rng.uniform(0.6, 0.9) * W, rng.uniform(0.2, 0.8) * H])
        enter = int(rng.integers(5, 20))
        writer = cv2.VideoWriter(str(out / f"synth_{v:02d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
        lines = []
        for f in range(a.frames):
            shift = int(f * 1.5) % W
            frame = bg[:, shift:shift + W].copy()
            frame += rng.normal(0, 3, frame.shape)
            objs = []
            if f >= enter:
                t = (f - enter) / max(1, a.frames - enter)
                cx, cy = p0 + t * (p1 - p0) + rng.normal(0, 0.5, 2)
                s = size0 + t * (size1 - size0)
                if cls == "drone":
                    hw = s / 2
                    cv2.line(frame, (int(cx - hw), int(cy - hw / 3)), (int(cx + hw), int(cy + hw / 3)), (40, 40, 40), max(1, int(s / 6)))
                    cv2.line(frame, (int(cx - hw), int(cy + hw / 3)), (int(cx + hw), int(cy - hw / 3)), (40, 40, 40), max(1, int(s / 6)))
                    w, h = s, s * 2 / 3
                else:
                    flap = 0.5 + 0.5 * np.sin(f * 0.8)
                    w, h = s, s * (0.3 + 0.4 * flap)
                    cv2.ellipse(frame, (int(cx), int(cy)), (int(w / 2), max(1, int(h / 2))), 0, 0, 360, (60, 50, 45), -1)
                objs.append((cx - w / 2, cy - h / 2, w, h))
            writer.write(np.clip(frame, 0, 255).astype(np.uint8))
            lines.append(f"{f} {len(objs)}" + "".join(f" {x:.0f} {y:.0f} {w:.0f} {h:.0f} {cls}" for x, y, w, h in objs))
        writer.release()
        (out / f"synth_{v:02d}.txt").write_text("\n".join(lines) + "\n")
    print(f"Wrote {a.videos} synthetic videos to {out.resolve()}")


if __name__ == "__main__":
    main()
