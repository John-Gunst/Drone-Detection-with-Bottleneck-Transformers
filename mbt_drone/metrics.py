"""Metrics for one-object-per-frame detection.

Every frame produces exactly one prediction: a box, a class, and a score
(score = 1 - P(none)). A prediction is a true positive only if the frame really has
an object, the class is right AND IoU >= 0.5. Everything else that is scored is a
false positive; every labelled object not matched is a false negative. That makes
AP50 here directly comparable in meaning to the usual detection AP50.

Johnson criteria bins use the object's smaller side in ORIGINAL video pixels
(~2 px per cycle): <8 px is below recognition (4 cycles), 8-13 px is recognition,
13 px (6.4 cycles) and up is identification.

Distance bins (close / medium / distant) are per video, from the dataset sheet, so
AP50 can be computed inside each bin (empty frames of those videos included).
"""
import numpy as np
import torch

JOHNSON_BINS = [(0, 8, "<8 px (detect only)"), (8, 13, "8-13 px (recognize)"),
                (13, 32, "13-32 px (identify)"), (32, 1e9, ">=32 px")]
# per-video distance class from the Svanström description sheet (code stored per frame)
DISTANCE_BINS = [(1, "close"), (2, "medium"), (3, "distant")]
MIN_EMPTY_FRAMES = 50   # below this the false-alarm rate is reported as n/a


def paired_iou(a, b):
    """IoU of a[i] with b[i] (xyxy). Elementwise, so it never builds an N x N matrix."""
    a, b = np.asarray(a, dtype=np.float64).reshape(-1, 4), np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0:
        return np.zeros(0)
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    area = lambda x: np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)
    union = area(a) + area(b) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def average_precision(scores, tp, n_gt):
    """All-point interpolated AP (VOC 2010+ / COCO-style envelope)."""
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(np.float64)
    fp = 1.0 - tp
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    recall = tpc / n_gt
    precision = tpc / np.maximum(tpc + fpc, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]   # precision envelope (vectorised)
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def frame_hits(pred, gt, iou_thr=0.5):
    """-> score, hit (TP at iou_thr with right class), pos (object present), iou."""
    score = np.asarray(pred["score"], dtype=np.float64)
    pcls = np.asarray(pred["cls"])
    label = np.asarray(gt["label"])
    pos = label > 0
    iou = np.where(pos, paired_iou(pred["box"], gt["box"]), 0.0)
    hit = pos & (pcls == label) & (iou >= iou_thr)
    return score, hit, pos, iou


def evaluate(pred, gt, iou_thr=0.5, score_thr=0.5, num_labels=None):
    """pred: dict score (N,), cls (N,), box (N,4)  |  gt: label (N,), box (N,4), size_px (N,),
    optional dist (N,) distance-bin code per frame (1 close, 2 medium, 3 distant)."""
    score, hit, pos, iou = frame_hits(pred, gt, iou_thr)
    label = np.asarray(gt["label"])
    pcls = np.asarray(pred["cls"])
    n_gt = int(pos.sum())
    full_pred = np.where(score >= 0.5, pcls, 0)
    found = hit & (score >= score_thr)
    res = {
        "n_frames": int(len(label)), "n_objects": n_gt,
        "AP50": average_precision(score, hit, n_gt),
        "frame_acc": float((full_pred == label).mean()) if len(label) else float("nan"),
        "mean_iou": float(iou[pos].mean()) if n_gt else float("nan"),
        "recall@0.5": float(found.sum() / max(n_gt, 1)),
        # Too few empty frames (Svanström has ~none) makes this rate noise, so report n/a.
        "n_empty_frames": int((~pos).sum()),
        "false_alarm_rate": (float(((score >= score_thr) & ~pos).sum() / (~pos).sum())
                             if (~pos).sum() >= MIN_EMPTY_FRAMES else float("nan")),
    }
    size = np.asarray(gt["size_px"])
    by_size = {}
    for lo, hi, name in JOHNSON_BINS:
        m = pos & (size >= lo) & (size < hi)
        by_size[name] = {"n": int(m.sum()),
                         "recall@0.5": float(found[m].mean()) if m.any() else float("nan"),
                         "mean_iou": float(iou[m].mean()) if m.any() else float("nan")}
    res["by_size"] = by_size
    if "dist" in gt:
        dist = np.asarray(gt["dist"])
        res["by_distance"] = {}
        for code, name in DISTANCE_BINS:
            m = dist == code
            if m.any():
                res["by_distance"][name] = {
                    "n_frames": int(m.sum()),
                    "AP50": average_precision(score[m], hit[m], int(pos[m].sum())),
                    "recall@0.5": float(found[m & pos].mean()) if (m & pos).any() else float("nan")}
    if num_labels:
        cm = np.zeros((num_labels, num_labels), dtype=np.int64)   # rows = true, cols = predicted
        np.add.at(cm, (label, full_pred), 1)
        res["confusion"] = cm.tolist()
    return res


def bootstrap_ap_diff(preds_a, preds_b, gt, video, mask=None, n_boot=1000, seed=0, iou_thr=0.5):
    """Paired comparison of two conditions on the same test frames, resampling VIDEOS.

    preds_a / preds_b: lists of prediction dicts, one per seed. On every resample each
    condition's AP50 is averaged over its seeds, then A - B is taken. Resampling whole
    videos (not frames) is what makes the interval honest: frames of one video are
    near-duplicates, and with ~40 test videos the spread between videos dominates.
    Returns point difference, 95% interval, and the share of resamples where A <= B.
    """
    video = np.asarray(video)
    keep = np.ones(len(video), bool) if mask is None else np.asarray(mask, bool)
    vids = np.unique(video[keep])
    if len(vids) == 0 or not preds_a or not preds_b:
        return None
    groups = [np.flatnonzero(keep & (video == v)) for v in vids]
    ha = [frame_hits(p, gt, iou_thr)[:3] for p in preds_a]
    hb = [frame_hits(p, gt, iou_thr)[:3] for p in preds_b]

    def mean_ap(hs, idx):
        vals = [average_precision(s[idx], h[idx], int(p[idx].sum())) for s, h, p in hs]
        vals = [v for v in vals if not np.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")

    full = np.concatenate(groups)
    point = mean_ap(ha, full) - mean_ap(hb, full)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(mean_ap(ha, idx) - mean_ap(hb, idx))
    diffs = np.asarray(diffs)
    diffs = diffs[~np.isnan(diffs)]
    if len(diffs) == 0:
        return None
    return {"diff": float(point), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "share_a_not_better": float((diffs <= 0).mean()), "n_videos": int(len(vids)),
            "n_frames": int(len(full)), "n_boot": int(len(diffs))}


def bootstrap_confusion_diff(preds_a, preds_b, gt, video, true_cls, pred_cls, n_boot=1000,
                             seed=0, score_thr=0.5):
    """Paired, video-level bootstrap of a confusion rate, e.g. drone frames called bird.

    rate = (# frames with label true_cls predicted as pred_cls) / (# frames with label true_cls),
    averaged over seeds, A - B. Only videos that contain true_cls frames are resampled.
    Negative diff = A confuses less. Returns None if no frame has label true_cls.
    """
    label, video = np.asarray(gt["label"]), np.asarray(video)
    keep = label == true_cls
    vids = np.unique(video[keep])
    if len(vids) == 0 or not preds_a or not preds_b:
        return None
    vid_of = {v: i for i, v in enumerate(vids)}
    vi = np.array([vid_of[v] for v in video[keep]])

    def per_video(preds):   # (seeds, videos): confused count; denominators shared
        rows = []
        for p in preds:
            full = np.where(np.asarray(p["score"]) >= score_thr, np.asarray(p["cls"]), 0)
            rows.append(np.bincount(vi, weights=(full[keep] == pred_cls), minlength=len(vids)))
        return np.stack(rows)

    ca, cb = per_video(preds_a), per_video(preds_b)
    n = np.bincount(vi, minlength=len(vids)).astype(np.float64)
    rate = lambda c, w: float((c @ w).mean() / (n @ w))
    one = np.ones(len(vids))
    point = (rate(ca, one) - rate(cb, one), rate(ca, one), rate(cb, one))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        w = np.bincount(rng.integers(0, len(vids), len(vids)), minlength=len(vids)).astype(np.float64)
        diffs[k] = rate(ca, w) - rate(cb, w)
    return {"diff": point[0], "rate_a": point[1], "rate_b": point[2],
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "share_a_not_lower": float((diffs >= 0).mean()), "n_videos": int(len(vids)),
            "n_frames": int(keep.sum()), "n_boot": int(n_boot)}


@torch.no_grad()
def predict(model, rgb, mot, device, batch=256):
    """Run a FusionDetector over cached tokens. Returns numpy score/cls/box."""
    model.eval()
    scores, classes, boxes = [], [], []
    for i in range(0, len(rgb), batch):
        r = rgb[i:i + batch].to(device) if model.use_rgb else None
        m = mot[i:i + batch].to(device) if model.use_mot else None
        out = model(r, m)
        p = out["logits"].softmax(-1)
        scores.append((1 - p[:, 0]).cpu())
        classes.append((p[:, 1:].argmax(-1) + 1).cpu())
        boxes.append(out["box"].cpu())
    return {"score": torch.cat(scores).numpy(), "cls": torch.cat(classes).numpy(),
            "box": torch.cat(boxes).numpy()}
