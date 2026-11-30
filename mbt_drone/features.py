"""Run the frozen backbones over a video once and keep the tokens.

Because both ResNet34s are frozen, their output never changes during training, so
this is the only expensive pass. Everything after it trains on cached tokens.
"""
import cv2
import numpy as np
import torch

from .data import frame_target
from .models import preprocess
from .motion import MotionBuffer


@torch.no_grad()
def extract_video(video_path, ann, classes, rgb_bb, mot_bb, device, img_size=384,
                  stride=3, neg_keep=0.3, motion_gain=4.0, frame_offset=0,
                  frames=None, rgb_noise=0.0, mot_noise=0.0, seed=0, batch=32,
                  max_frames=None, skip_unlabeled=False):
    """Returns a dict of tensors for the sampled frames of one video.

    frames:     explicit frame indices to extract (used by the noise ablation to hit
                exactly the cached test frames). Otherwise every `stride`-th frame,
                keeping only `neg_keep` of the frames that contain no object.
    rgb_noise / mot_noise: Gaussian noise std (0-255 scale) for that modality only.
    skip_unlabeled: drop frames missing from the label file instead of calling them
                "none" (use with pseudo-labels, where a gap means "unknown").
    """
    rng = np.random.default_rng(seed)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wanted = set(frames) if frames is not None else None

    buf = MotionBuffer()
    out = {k: [] for k in ("rgb", "mot", "label", "box", "size_px", "n_obj", "frame")}
    pend_rgb, pend_mot = [], []

    def flush():
        if not pend_rgb:
            return
        r = preprocess(pend_rgb, img_size, noise=rgb_noise, rng=rng).to(device)
        m = preprocess(pend_mot, img_size, gain=motion_gain, noise=mot_noise, rng=rng).to(device)
        out["rgb"].append(rgb_bb(r).half().cpu())
        out["mot"].append(mot_bb(m).half().cpu())
        pend_rgb.clear()
        pend_mot.clear()

    idx, kept = -1, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        mmap = buf.push(frame)
        if mmap is None:
            continue
        if wanted is not None:
            if idx not in wanted:
                continue
        elif idx % stride:
            continue
        if skip_unlabeled and wanted is None and (idx + frame_offset) not in ann:
            continue
        label, box, n_obj = frame_target(ann.get(idx + frame_offset, []), classes)
        if wanted is None and label == 0 and rng.random() > neg_keep:
            continue

        if box is not None:
            x, y, w, h = box
            xyxy = [x / W, y / H, (x + w) / W, (y + h) / H]
            size_px = min(w, h)
        else:
            xyxy, size_px = [0.0, 0.0, 0.0, 0.0], 0.0
        out["label"].append(label)
        out["box"].append(xyxy)
        out["size_px"].append(size_px)
        out["n_obj"].append(n_obj)
        out["frame"].append(idx)
        pend_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pend_mot.append(mmap)
        if len(pend_rgb) >= batch:
            flush()
        kept += 1
        if max_frames and kept >= max_frames:
            break
    flush()
    cap.release()

    if not out["label"]:
        return None
    return {
        "rgb": torch.cat(out["rgb"]), "mot": torch.cat(out["mot"]),
        "label": torch.tensor(out["label"], dtype=torch.long),
        "box": torch.tensor(out["box"], dtype=torch.float32).clamp(0, 1),
        "size_px": torch.tensor(out["size_px"], dtype=torch.float32),
        "n_obj": torch.tensor(out["n_obj"], dtype=torch.long),
        "frame": torch.tensor(out["frame"], dtype=torch.long),
        "width": W, "height": H,
    }
