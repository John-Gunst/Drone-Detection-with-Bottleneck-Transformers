"""Packed (memory-mapped) cache, experiment controls, and the paired bootstrap."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbt_drone.conditions import CONDITIONS, arch_for, run_name, streams_needed  # noqa: E402
from mbt_drone.metrics import bootstrap_ap_diff, evaluate, paired_iou  # noqa: E402
from mbt_drone.packed import PackedSplit, pack_cache, shuffled_partner  # noqa: E402
from mbt_drone.train import load_splits, train_condition  # noqa: E402

N_TOK, DIM = 16, 32
SPLIT = {"V_DRONE_001": "train", "V_DRONE_002": "train", "V_BIRD_001": "train",
         "V_DRONE_003": "val", "V_BIRD_002": "val", "V_DRONE_004": "test", "V_BIRD_003": "test"}


def fake_cache(root, n_frames=10):
    """Per-video .pt files like cache_features.py writes. Token values encode (video, frame)."""
    for i, (stem, _) in enumerate(sorted(SPLIT.items())):
        lab = 1 if "DRONE" in stem else 2
        frames = torch.arange(n_frames) * 3 + 2
        rgb = torch.zeros(n_frames, N_TOK, DIM)
        rgb[:, 0, 0], rgb[:, 0, 1] = i, frames.float()
        mot = rgb.clone()
        mot[:, 0, 2] = 1.0                                 # marks the motion stream
        cx = torch.rand(n_frames) * 0.6 + 0.2
        box = torch.stack([cx - 0.05, cx - 0.05, cx + 0.05, cx + 0.05], 1)
        torch.save({"rgb": rgb.half(), "mot": mot.half(), "label": torch.full((n_frames,), lab),
                    "box": box, "size_px": torch.full((n_frames,), 10.0),
                    "n_obj": torch.ones(n_frames, dtype=torch.long), "frame": frames,
                    "width": 640, "height": 512}, root / f"{stem}.pt")
    meta = {"img_size": 128, "n_tokens": N_TOK, "classes": ["drone", "bird"], "motion_gain": 4.0,
            "stride": 3, "neg_keep": 0.3, "pretrained": False, "splits": SPLIT,
            "videos": {s: f"/nowhere/{s}.mp4" for s in SPLIT}}
    (root / "meta.json").write_text(json.dumps(meta))
    return root


@pytest.fixture
def cache(tmp_path):
    return fake_cache(tmp_path)


def test_pack_round_trip(cache):
    info = pack_cache(cache, every=2, distance={"V_DRONE_004": "distant"}, verbose=False)
    assert info["splits"]["train"]["n_frames"] == 3 * 5
    te = PackedSplit(cache, "test")
    assert len(te) == 10 and te.n_tokens == N_TOK and te.in_dim == DIM
    assert isinstance(te.store["rgb"], np.memmap)            # on disk, not in RAM
    for row in range(len(te)):
        stem = te.videos[te.y["video"][row]]
        d = torch.load(cache / f"{stem}.pt", weights_only=False)
        k = int((d["frame"] == int(te.y["frame"][row])).nonzero())
        assert k % 2 == 0                                    # every=2 keeps even rows
        assert torch.equal(te.tokens("rgb", [row])[0], d["rgb"][k])
        assert torch.equal(te.tokens("mot", [row])[0], d["mot"][k])
        assert te.y["label"][row] == d["label"][k]
    assert set(te.y["dist"][te.y["video"] == te.videos.index("V_DRONE_004")]) == {3}
    assert set(te.y["dist"][te.y["video"] == te.videos.index("V_BIRD_003")]) == {0}


def test_unfinished_pack_is_rejected(cache):
    pack_cache(cache, verbose=False)
    (cache / "packed" / "pack.json").unlink()
    with pytest.raises(SystemExit):
        PackedSplit(cache, "train")


def test_shuffled_partner_never_same_video_and_fixed():
    video = np.repeat(np.arange(5), [3, 7, 2, 5, 4])
    p = shuffled_partner(video)
    assert (video[p] != video).all()
    assert np.array_equal(p, shuffled_partner(video))       # same for every condition and seed
    assert len(set(video[p][video == 1])) == 1               # a video borrows from ONE other video


def test_shuffled_tokens_come_from_other_video(cache):
    pack_cache(cache, verbose=False)
    tr = PackedSplit(cache, "train")
    idx = np.arange(len(tr))
    own, shuf = tr.tokens("mot", idx), tr.tokens("mot_shuffled", idx)
    assert (shuf[:, 0, 2] == 1).all()                        # it is motion-stream data
    assert (own[:, 0, 0] != shuf[:, 0, 0]).all()             # ...from a different video
    assert torch.equal(shuf, tr.tokens("mot", tr.partner))


def test_conditions_map():
    assert arch_for("rgb") == "rgb" and arch_for("motion") == "motion"
    assert arch_for("rgb+rgb") == "bottleneck" and arch_for("rgb+motion", "concat") == "concat"
    assert run_name("rgb+motion", "joint") == "rgb+motion/joint" and run_name("rgb", "joint") == "rgb"
    assert streams_needed(["rgb", "rgb+rgb"]) == ("rgb",)
    assert streams_needed(["rgb+shuffled_motion"]) == ("mot", "rgb")


def test_paired_iou_matches_torchvision():
    from torchvision.ops import box_iou
    rng = np.random.default_rng(0)
    a = np.sort(rng.random((50, 4)).reshape(50, 2, 2), 1).reshape(50, 4)[:, [0, 2, 1, 3]]
    b = np.sort(rng.random((50, 4)).reshape(50, 2, 2), 1).reshape(50, 4)[:, [0, 2, 1, 3]]
    ref = box_iou(torch.tensor(a), torch.tensor(b)).diagonal().numpy()
    assert np.allclose(paired_iou(a, b), ref, atol=1e-6)


def _gt_and_preds(n_vid=12, per=20, seed=0):
    rng = np.random.default_rng(seed)
    video = np.repeat(np.arange(n_vid), per)
    n = len(video)
    box = np.tile([0.4, 0.4, 0.5, 0.5], (n, 1))
    gt = {"label": np.ones(n, int), "box": box, "size_px": np.full(n, 10.0),
          "dist": np.repeat(rng.integers(1, 4, n_vid), per)}
    good = {"score": rng.random(n), "cls": np.ones(n, int), "box": box}
    bad = {"score": rng.random(n), "cls": np.where(rng.random(n) < 0.5, 1, 2), "box": box}
    return gt, video, good, bad


def test_bootstrap_identical_is_zero_and_better_is_positive():
    gt, video, good, bad = _gt_and_preds()
    same = bootstrap_ap_diff([good], [good], gt, video, n_boot=200)
    assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0]
    res = bootstrap_ap_diff([good, good], [bad, bad], gt, video, n_boot=200)
    assert res["diff"] > 0.3 and res["ci95"][0] > 0 and res["share_a_not_better"] == 0
    assert res["n_videos"] == 12
    sub = bootstrap_ap_diff([good], [bad], gt, video, mask=gt["dist"] == 3, n_boot=50)
    assert sub is None or sub["n_videos"] == len(np.unique(video[gt["dist"] == 3]))


def test_evaluate_distance_and_confusion():
    gt, video, good, bad = _gt_and_preds()
    good = dict(good, score=np.ones(len(video)))
    r = evaluate(good, gt, num_labels=3)
    assert set(r["by_distance"]) <= {"close", "medium", "distant"}
    assert all(v["AP50"] == pytest.approx(1.0) for v in r["by_distance"].values())
    cm = np.array(r["confusion"])
    assert cm.sum() == len(video) and cm[1, 1] == len(video)


@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_every_condition_trains(cache, tmp_path, condition):
    pack_cache(cache, verbose=False)
    data = load_splits(cache, [condition])
    res = train_condition(condition, cache, tmp_path / "runs", seed=0, epochs=1, batch=8,
                          dim=32, heads=4, layers=2, fusion_start=1, device="cpu",
                          data=data, verbose=False)
    assert res["condition"] == condition and Path(res["checkpoint"]).exists()
    with np.load(res["test_pred"]) as z:
        assert len(z["score"]) == len(data["test"])
    assert np.array(res["confusion"]).shape == (3, 3)


def test_stratified_splits_balanced_and_deterministic():
    from collections import Counter
    from mbt_drone.data import stratified_splits
    strata = {}
    for cls, n in [("drone", 114), ("bird", 51), ("airplane", 59), ("helicopter", 61)]:
        for i in range(n):
            strata[f"V_{cls.upper()}_{i:03d}"] = (cls, ["close", "medium", "distant"][i % 3])
    sp = stratified_splits(strata)
    assert sp == stratified_splits(strata) and set(sp) == set(strata)
    for cls in ("drone", "bird", "airplane", "helicopter"):
        c = Counter(v for s, v in sp.items() if strata[s][0] == cls)
        n = sum(c.values())
        for part in ("val", "test"):
            assert abs(c[part] - 0.15 * n) <= 2, (cls, c)
    total = Counter(sp.values())
    assert abs(total["test"] - 0.15 * len(sp)) <= 2 and abs(total["val"] - 0.15 * len(sp)) <= 2


def test_average_precision_matches_reference_loop():
    from mbt_drone.metrics import average_precision
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(1, 300))
        s, tp = rng.random(n), rng.random(n) < 0.6
        n_gt = int(tp.sum()) + int(rng.integers(0, 5))
        if n_gt == 0:
            continue
        o = np.argsort(-s, kind="stable")
        t = tp[o].astype(float)
        rec, pre = np.cumsum(t) / n_gt, np.cumsum(t) / np.arange(1, n + 1)
        mrec, mpre = np.r_[0, rec, 1], np.r_[1, pre, 0]
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        i = np.where(mrec[1:] != mrec[:-1])[0]
        assert abs(average_precision(s, tp, n_gt) - np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])) < 1e-12


def test_bootstrap_confusion_diff():
    from mbt_drone.metrics import bootstrap_confusion_diff
    video = np.repeat(np.arange(10), 20)
    label = np.where(video < 5, 1, 2)                    # videos 0-4 drone, 5-9 bird
    gt = {"label": label}
    ones = np.ones(len(label))
    a = {"score": ones, "cls": label.copy()}             # never confuses
    bcls = label.copy(); bcls[(label == 1) & (np.arange(len(label)) % 4 == 0)] = 2
    b = {"score": ones, "cls": bcls}                     # calls 25% of drone frames bird
    r = bootstrap_confusion_diff([a], [b], gt, video, 1, 2, n_boot=200)
    assert r["rate_a"] == 0 and abs(r["rate_b"] - 0.25) < 1e-9 and r["diff"] < 0
    assert r["ci95"][1] < 0 and r["n_videos"] == 5
    same = bootstrap_confusion_diff([b], [b], gt, video, 1, 2, n_boot=50)
    assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0]


def test_false_alarm_rate_na_without_empty_frames():
    from mbt_drone.metrics import evaluate
    n = 30
    gt = {"label": np.ones(n, int), "box": np.tile([0.1, 0.1, 0.3, 0.3], (n, 1)), "size_px": np.full(n, 20)}
    pred = {"score": np.ones(n), "cls": np.ones(n, int), "box": gt["box"]}
    assert np.isnan(evaluate(pred, gt)["false_alarm_rate"])


def test_modality_dropout_masks_one_stream_at_most():
    import torch
    from mbt_drone.conditions import run_name
    from mbt_drone.train import drop_modalities
    g = torch.Generator().manual_seed(0)
    r, m = torch.ones(4000, 3, 2), torch.ones(4000, 3, 2)
    r2, m2 = drop_modalities(r, m, 0.25, g)
    dr, dm = (r2.sum((1, 2)) == 0), (m2.sum((1, 2)) == 0)
    assert not (dr & dm).any()                               # never both
    assert abs(dr.float().mean() - 0.25) < 0.03 and abs(dm.float().mean() - 0.25) < 0.03
    assert r.sum() == r.numel()                              # inputs untouched
    assert drop_modalities(r, m, 0.0, g)[0] is r             # p=0 is a no-op
    assert drop_modalities(r, None, 0.25, g)[0] is r         # single-stream untouched
    assert run_name("rgb+motion", "bottleneck", 0.25) == "rgb+motion/mdrop"
    assert run_name("rgb+motion") == "rgb+motion"


def test_noise_augment_swaps_selected_rows():
    import numpy as np
    import torch
    from mbt_drone.conditions import run_name
    from mbt_drone.models import preprocess
    from mbt_drone.train import noise_augment

    class Split:
        def tokens(self, source, idx):
            assert source == "rgb_noisy"
            return torch.from_numpy(np.asarray(idx, np.float32)[:, None, None] + 1000).expand(-1, 3, 2).half()

    g = torch.Generator().manual_seed(0)
    idx = np.arange(0, 8000, 2)
    r = torch.zeros(len(idx), 3, 2, dtype=torch.float16)
    r2 = noise_augment(r, idx, Split(), 0.5, g)
    swapped = r2[:, 0, 0] != 0
    assert abs(swapped.float().mean() - 0.5) < 0.03
    assert torch.equal(r2[swapped, 0, 0], torch.from_numpy(idx[swapped.numpy()] + 1000.0).half())  # right frame
    assert r.abs().sum() == 0                                       # input untouched
    assert noise_augment(r, idx, Split(), 0.0, g) is r
    assert run_name("rgb+motion", "bottleneck", 0.25, 0.5) == "rgb+motion/mdrop+naug"
    assert run_name("rgb+motion", "bottleneck", 0.0, 0.5) == "rgb+motion/naug"
    # per-image noise range: images get different noise strengths, within the range
    rng = np.random.default_rng(0)
    flat = [np.full((64, 64, 3), 128, np.uint8)] * 200
    x = preprocess(flat, 64, noise=(5, 120), rng=rng)
    stds = (x[:, 0] * 0.229 * 255).flatten(1).std(1).numpy()     # back to the 0-255 scale
    assert stds.min() > 3 and stds.max() < 125 and stds.max() / stds.min() > 5
