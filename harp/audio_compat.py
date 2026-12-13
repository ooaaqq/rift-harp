"""Audio compatibility for environments without a matching torchaudio wheel."""

from __future__ import annotations

import importlib.machinery
import sys
import types

import torch
import torch.nn.functional as F
from torch import Tensor


def _resample(waveform: Tensor, orig_freq: int, new_freq: int) -> Tensor:
    if orig_freq == new_freq:
        return waveform
    size = round(waveform.shape[-1] * new_freq / orig_freq)
    values = F.interpolate(
        waveform.reshape(-1, 1, waveform.shape[-1]),
        size=size,
        mode="linear",
        align_corners=False,
    )
    return values.reshape(*waveform.shape[:-1], size)


class _Resample(torch.nn.Module):
    def __init__(self, orig_freq: int, new_freq: int, **_: object) -> None:
        super().__init__()
        self.orig_freq = orig_freq
        self.new_freq = new_freq

    def forward(self, waveform: Tensor) -> Tensor:
        return _resample(waveform, self.orig_freq, self.new_freq)


def ensure_torchaudio() -> None:
    """Install a torch-only subset when torchaudio is absent or ABI-incompatible."""
    try:
        import torchaudio  # noqa: F401
        return
    except (ImportError, OSError):
        pass
    module = types.ModuleType("torchaudio")
    functional = types.ModuleType("torchaudio.functional")
    transforms = types.ModuleType("torchaudio.transforms")
    functional.resample = _resample
    transforms.Resample = _Resample
    module.functional = functional
    module.transforms = transforms
    for item in (module, functional, transforms):
        item.__spec__ = importlib.machinery.ModuleSpec(item.__name__, loader=None)
    sys.modules.update(
        {
            "torchaudio": module,
            "torchaudio.functional": functional,
            "torchaudio.transforms": transforms,
        }
    )
