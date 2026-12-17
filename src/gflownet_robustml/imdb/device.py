"""Pick the torch device for the BERT parts of the IMDb experiments."""

from __future__ import annotations

import torch


def resolve_device(name: str) -> str:
    """``"auto"`` prefers CUDA (cluster GPUs), then Apple's MPS, then the CPU.

    Any other value is returned unchanged, so a config can still force a device. CUDA comes
    first because a machine with an NVIDIA GPU never has MPS, and silently falling back to the
    CPU on a GPU node would make a run many times slower without any error.
    """
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
