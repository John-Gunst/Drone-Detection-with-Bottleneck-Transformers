"""Shared helpers: device selection, seeding, class list."""
import os
import random

# RX 7700S (gfx1102) usually needs to report as gfx1100 for ROCm PyTorch.
# Has to be set before torch initialises HIP; harmless on CPU/NVIDIA.
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")

import numpy as np
import torch

# Index 0 is always "none" (no object in frame).
DEFAULT_CLASSES = ["drone", "bird", "bug"]
VIDEO_EXTS = (".mpg", ".mpeg", ".mp4", ".avi", ".mov", ".mkv", ".m4v")


def get_device(prefer: str = "auto") -> torch.device:
    """'auto' -> GPU if PyTorch can see one (ROCm shows up as torch.cuda), else CPU."""
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "cuda":
        print("WARNING: GPU requested but not visible to PyTorch, using CPU")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
        return f"{backend}: {torch.cuda.get_device_name(0)}"
    return f"CPU ({torch.get_num_threads()} threads)"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def label_names(classes):
    return ["none"] + list(classes)
