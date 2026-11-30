"""Pseudo-label filtering and the round trip into the pipeline's label format."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pseudo_label import temporal_filter, write_dvb, pick_classes  # noqa: E402
from mbt_drone.data import parse_dvb_txt  # noqa: E402


def track(n=20, x0=100, step=4, conf=0.9):
    return [(x0 + step * i, 50, x0 + step * i + 10, 60, conf) for i in range(n)]


def test_smooth_track_kept_isolated_hit_dropped():
    dets = track()
    dets[10] = (900, 500, 910, 510, 0.95)          # one-frame jump far away (a bird)
    kept = temporal_filter(dets, conf=0.5, window=5, min_support=3, max_jump_px=10)
    assert kept[10] is None
    assert sum(k is not None for k in kept) == 19


def test_low_confidence_not_labelled_but_still_supports_neighbours():
    dets = track()
    for i in range(0, 20, 2):
        dets[i] = dets[i][:4] + (0.2,)
    kept = temporal_filter(dets, conf=0.5, window=5, min_support=3, max_jump_px=10)
    assert all(kept[i] is None for i in range(0, 20, 2))
    assert all(kept[i] is not None for i in range(1, 20, 2))


def test_roundtrip_and_gaps(tmp_path):
    dets = track(6) + [None, None] + track(4, x0=124)
    kept = temporal_filter(dets, 0.5, 5, 2, 10)
    f = tmp_path / "v.txt"
    write_dvb(f, kept)
    ann = parse_dvb_txt(f)
    assert 6 not in ann and 7 not in ann            # gaps stay unknown, not "none"
    x, y, w, h, c = ann[0][0]
    assert (x, y, w, h, c) == (100, 50, 10, 10, "drone")
    write_dvb(f, kept, negatives={6, 7})
    assert parse_dvb_txt(f)[6] == []


def test_pick_classes():
    assert pick_classes({0: "drone"}, None) == [0]
    assert pick_classes({0: "bird", 1: "UAV"}, None) == [1]
    assert pick_classes({0: "a", 1: "b"}, ["1"]) == [1]
