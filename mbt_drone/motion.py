"""Motion maps from frame differencing.

A motion map at frame t uses the three most recent frames (t-2, t-1, t), so it is
causal and works on a live stream. Its three channels are:
  0: |t - t-1|                 (newest change)
  1: |t-1 - t-2|               (previous change)
  2: min of the two            (3-frame difference: suppresses ghosting and
                                one-frame flicker, keeps things that keep moving)
"""
from collections import deque

import cv2
import numpy as np


def to_gray(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def motion_map(g_t2: np.ndarray, g_t1: np.ndarray, g_t: np.ndarray) -> np.ndarray:
    """Three uint8 grayscale frames (oldest first) -> HxWx3 uint8 motion map."""
    d_new = cv2.absdiff(g_t, g_t1)
    d_old = cv2.absdiff(g_t1, g_t2)
    d_both = cv2.min(d_new, d_old)
    return np.stack([d_new, d_old, d_both], axis=-1)


class MotionBuffer:
    """Feed frames one at a time; returns a motion map once three frames are seen."""

    def __init__(self):
        self.grays = deque(maxlen=3)

    def push(self, frame_bgr: np.ndarray):
        self.grays.append(to_gray(frame_bgr))
        if len(self.grays) < 3:
            return None
        return motion_map(*self.grays)


def motion_for_display(mmap: np.ndarray, gain: float = 4.0) -> np.ndarray:
    """Newest-difference channel, brightened, as BGR for side-by-side output."""
    vis = np.clip(mmap[..., 0].astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
