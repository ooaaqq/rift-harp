"""Inference-only HARP entry point with content/F0 feature caching.

This module deliberately exposes no training objects or training commands.  The
model implementation remains shared with the training repository so checkpoint
contracts stay exact, while the resident runtime only loads the inference path.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor

from .singer_conversion import SingerConverter


class FeatureSource(Protocol):
    def extract(
        self, input_path: Path
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, int]: ...


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            stat = item.stat()
            digest.update(str(item.relative_to(path)).encode())
            digest.update(str(stat.st_size).encode())
            digest.update(str(stat.st_mtime_ns).encode())
    return digest.hexdigest()


class FeatureCache:
    """ContentVec/FCPE cache keyed by source and frontend identity."""

    def __init__(
        self,
        source: FeatureSource,
        *,
        root: Path,
        config_digest: str,
        content_model: Path,
    ) -> None:
        self.source = source
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = _tree_fingerprint(content_model)
        self.config_digest = config_digest

    def _path(self, input_path: Path) -> Path:
        key = hashlib.sha256(
            f"v1:{_sha256(input_path)}:{self.config_digest}:{self.identity}".encode()
        ).hexdigest()
        return self.root / f"{key}.pt"

    def extract(self, input_path: Path) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
        path = self._path(input_path)
        if path.is_file():
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload.get("input_sha256") == _sha256(input_path):
                return (
                    payload["waveform"],
                    payload["content"],
                    payload["f0"],
                    payload["rms"],
                    int(payload["samples"]),
                )
        waveform, content, f0, rms, samples = self.source.extract(input_path)
        payload = {
            "input_sha256": _sha256(input_path),
            "waveform": waveform.detach().cpu(),
            "content": content.detach().cpu(),
            "f0": f0.detach().cpu(),
            "rms": rms.detach().cpu(),
            "samples": int(samples),
        }
        temporary = Path(
            tempfile.mkstemp(prefix="feature-cache-", suffix=".pt", dir=self.root)[1]
        )
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return waveform, content, f0, rms, samples


@dataclass(frozen=True)
class InferenceDefaults:
    """The speed-first LuZao inference profile for the dedicated runtime."""

    steps: int = 48
    guidance: float = 1.0
    seed: int = 7
    window_batch_size: int = 16
    vocoder_batch_size: int = 16
    flow_dtype: str = "fp16"
    vocoder_dtype: str = "fp16"


class InferenceConverter:
    """Resident singer converter with inference-only feature caching."""

    def __init__(
        self,
        *,
        feature_cache: Path | None = None,
        flow_dtype: str = "auto",
        vocoder_dtype: str = "auto",
        compile_flow: bool = False,
        **kwargs: object,
    ):
        self.converter = SingerConverter(**kwargs)
        if flow_dtype not in {"auto", "bf16", "fp16"}:
            raise ValueError("flow_dtype must be auto, bf16, or fp16")
        if flow_dtype != "auto":
            self.converter.system.compute_dtype = {
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
            }[flow_dtype]
        if vocoder_dtype not in {"auto", "bf16", "fp16"}:
            raise ValueError("vocoder_dtype must be auto, bf16, or fp16")
        self.vocoder_dtype = (
            None
            if vocoder_dtype == "auto"
            else {"bf16": torch.bfloat16, "fp16": torch.float16}[vocoder_dtype]
        )
        if compile_flow:
            self.converter.system.model.compile(
                mode="reduce-overhead", dynamic=False, fullgraph=False
            )
        if feature_cache is not None:
            content_model = Path(kwargs["content_model"])
            self.converter.features = FeatureCache(
                self.converter.features,
                root=feature_cache,
                config_digest=self.converter.config.digest(),
                content_model=content_model,
            )

    def convert(
        self,
        input_path: Path,
        *,
        steps: int = InferenceDefaults.steps,
        guidance: float = InferenceDefaults.guidance,
        seed: int = InferenceDefaults.seed,
        window_batch_size: int = InferenceDefaults.window_batch_size,
        vocoder_batch_size: int = InferenceDefaults.vocoder_batch_size,
    ) -> tuple[Tensor, dict]:
        return self.converter.convert(
            input_path,
            steps=steps,
            guidance=guidance,
            seed=seed,
            window_batch_size=window_batch_size,
            vocoder_batch_size=vocoder_batch_size,
            vocoder_dtype=self.vocoder_dtype,
        )
