"""Primary artifact: side-by-side video, RGB with detection (left) | motion map (right).

    python demo.py --video ~/Downloads/00_02_45_to_00_03_10_cut.mpg \
        --checkpoint runs/rgb+motion_seed0.pt --out ~/Downloads/mbt_demo.mp4

Add --annotations DIR to draw the ground-truth box in green as well (handy for
checking that labels line up with frames before trusting any metric).
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from mbt_drone.common import DEFAULT_CLASSES, get_device, describe_device, label_names
from mbt_drone.data import parse_dvb_txt, frame_target
from mbt_drone.models import FrozenResNet34, load_checkpoint, preprocess
from mbt_drone.motion import MotionBuffer, motion_for_display


def draw(img, box, color, text=None):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if text:
        cv2.putText(img, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--checkpoint", help="omit to only draw ground truth + motion map (label check)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole video")
    ap.add_argument("--annotations", help="folder with <video stem>.txt to overlay ground truth")
    ap.add_argument("--frame-offset", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = get_device(a.device)
    print("Device:", describe_device(device))
    model = None
    classes, gain = DEFAULT_CLASSES, 4.0
    if a.checkpoint:
        model, ck = load_checkpoint(a.checkpoint, device)
        classes, size, gain = ck["classes"], ck["img_size"], ck["motion_gain"]
        names = label_names(classes)
        pretrained = ck.get("pretrained", True)
        rgb_bb, mot_bb = FrozenResNet34(pretrained).to(device), FrozenResNet34(pretrained).to(device)
    elif not a.annotations:
        raise SystemExit("Give --checkpoint, or --annotations for a label check")

    gt = None
    if a.annotations:
        f = next(Path(a.annotations).expanduser().rglob(Path(a.video).stem + ".txt"), None)
        if f is None:
            print(f"WARNING: no {Path(a.video).stem}.txt under {a.annotations}: no green boxes will be drawn")
        else:
            gt = parse_dvb_txt(f)
            labelled = sorted(k for k, objs in gt.items() if objs)
            if not labelled:
                print(f"WARNING: {f.name} has no boxes in it (YOLO kept nothing for this video)")
            else:
                print(f"Labels: {len(labelled)} frames with a box in {f.name}, "
                      f"first at frame {labelled[0]}, last at {labelled[-1]}")
                if a.max_frames and labelled[0] >= a.max_frames:
                    print(f"WARNING: first labelled frame is after --max-frames {a.max_frames}")

    cap = cv2.VideoCapture(str(Path(a.video).expanduser()))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {a.video}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_path = Path(a.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * W, H))

    buf, idx, t0 = MotionBuffer(), -1, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        mmap = buf.push(frame)
        left = frame.copy()
        right = np.zeros_like(frame) if mmap is None else motion_for_display(mmap)

        if model is not None and mmap is not None:
            r = rgb_bb(preprocess([cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)], size).to(device))
            m = mot_bb(preprocess([mmap], size, gain=gain).to(device))
            out = model(r if model.use_rgb else None, m if model.use_mot else None)
            p = out["logits"].softmax(-1)[0]
            score = float(1 - p[0])
            cls = int(p[1:].argmax()) + 1
            if score >= a.threshold:
                box = out["box"][0].cpu().numpy() * [W, H, W, H]
                text = f"{names[cls]} {score:.2f}"
                draw(left, box, (0, 0, 255), text)
                draw(right, box, (0, 0, 255))

        if gt is not None:
            lab, b, _ = frame_target(gt.get(idx + a.frame_offset, []), classes)
            if b is not None:
                x, y, w, h = b
                draw(left, (x, y, x + w, y + h), (0, 200, 0))

        cv2.putText(left, f"Frame {idx}  [{model.variant if model else 'labels only'}]", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        cv2.putText(right, "Motion map (3-frame diff)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        writer.write(np.hstack([left, right]))
        if a.max_frames and idx + 1 >= a.max_frames:
            break

    cap.release()
    writer.release()
    n = idx + 1
    print(f"Wrote {n} frames to {out_path} ({n / max(time.time() - t0, 1e-6):.1f} fps end to end)")


if __name__ == "__main__":
    main()
