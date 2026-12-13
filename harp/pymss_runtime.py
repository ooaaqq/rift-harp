"""PyMSS inference worker, launched by Studio with its locked runtime environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


class FlexAttention(TorchFunctionMode):
    """Route dense inference SDPA through public PyTorch function dispatch."""

    def __init__(self):
        super().__init__()
        from torch.nn.attention.flex_attention import flex_attention

        self.compiled = torch.compile(flex_attention, dynamic=False)
        self.calls = Counter()

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if function is not F.scaled_dot_product_attention:
            return function(*args, **kwargs)
        q, k, v = args[:3]
        names = ("attn_mask", "dropout_p", "is_causal")
        options = dict(zip(names, args[3:], strict=False)) | kwargs
        if (
            options.get("attn_mask") is not None
            or options.get("dropout_p", 0.0) != 0.0
            or options.get("is_causal", False)
            or options.get("enable_gqa", False)
            or torch.is_grad_enabled()
            and any(t.requires_grad for t in (q, k, v))
        ):
            raise ValueError("Flex runtime requires dense, unmasked inference SDPA")
        if any(t.ndim != 4 or not t.is_cuda for t in (q, k, v)):
            raise ValueError("Flex runtime requires 4D GPU Q/K/V")
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError("Flex runtime requires matching Q/K/V shapes")
        self.calls[str((tuple(q.shape), str(q.dtype)))] += 1
        return self.compiled(q, k, v, scale=options.get("scale"))


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def execute(request):
    from pymss import MSSeparator
    from torch.nn.attention import SDPBackend, sdpa_kernel

    device, backend, precision = (
        request[k] for k in ("device", "backend", "precision")
    )
    if device not in ("cpu", "rocm") or backend not in ("math", "flex"):
        raise ValueError("unsupported device or attention backend")
    if precision not in ("fp16", "fp32"):
        raise ValueError("unsupported precision")
    if device == "cpu" and (backend != "math" or precision != "fp32"):
        raise ValueError("CPU requires math attention and FP32")
    gpu = device == "rocm"
    if gpu and (not torch.version.hip or not torch.cuda.is_available()):
        raise RuntimeError("requested ROCm GPU is unavailable")
    source = Path(request["input"])
    if sha256(source) != request["input_sha256"]:
        raise ValueError("input SHA-256 mismatch")
    spec = request["model"]
    cache = Path(request["model_cache"]) / spec["model_id"]
    for key in ("checkpoint", "config"):
        if sha256(cache / spec[key]) != spec[key + "_sha256"]:
            raise ValueError(f"{key} SHA-256 mismatch")
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    if rate != 44100 or audio.ndim != 2 or audio.shape[1] != 2 or not len(audio):
        raise ValueError("expected nonempty 44.1 kHz stereo input")
    if not np.isfinite(audio).all():
        raise ValueError("non-finite input")
    output = Path(request["output"])
    output.mkdir()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
    params = dict(
        batch_size=1,
        use_amp=precision == "fp16",
        use_tta=False,
        normalize=False,
        standardize=False,
        cuda_attention_backend="default",
        chunk_size=spec["chunk_size"],
        overlap_size=spec["overlap_size"],
    )
    separator = MSSeparator(
        model_type=spec["model_type"],
        model_path=str(cache / spec["checkpoint"]),
        config_path=str(cache / spec["config"]),
        device=device,
        device_ids=[0],
        store_dirs={},
        use_tta=False,
        inference_params=params,
    )
    try:
        separator.config.training["use_amp"] = params["use_amp"]
        separator.config.inference["use_amp"] = params["use_amp"]
        separator.model.float()
        expected_device = "cuda" if gpu else "cpu"
        if next(separator.model.parameters()).device.type != expected_device:
            raise RuntimeError("PyMSS resolved an unexpected model device")
        if (
            int(separator.config.audio["chunk_size"]),
            int(separator.config.inference["overlap_size"]),
        ) != (spec["chunk_size"], spec["overlap_size"]):
            raise RuntimeError("PyMSS changed the requested window/overlap")
        mode = FlexAttention() if backend == "flex" else None
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        with torch.no_grad(), mode if mode is not None else nullcontext():
            with sdpa_kernel(SDPBackend.MATH):
                result = separator.separate(
                    np.ascontiguousarray(audio.T),
                    pbar=True,
                    stems=None,
                )
        if gpu:
            torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        if mode is not None and not mode.calls:
            raise RuntimeError("selected Flex backend was never invoked")
        if (
            not isinstance(result, dict)
            or not set(spec["output_keys"]) <= result.keys()
        ):
            raise RuntimeError("PyMSS did not return all declared model outputs")
        outputs = []
        for index, (key, value) in enumerate(result.items(), 1):
            value = np.asarray(value, dtype=np.float32)
            if value.shape != audio.shape or not np.isfinite(value).all():
                raise RuntimeError(f"invalid output {key}: {value.shape}")
            path = (
                output
                / f"{index:02d}. {key.replace('/', '_').replace(chr(92), '_')}.wav"
            )
            sf.write(path, value, rate, subtype="FLOAT")
            outputs.append(
                dict(key=key, name=path.name, sha256=sha256(path), frames=len(value))
            )
        return dict(
            job_id=request["job_id"],
            device=device,
            backend=backend,
            precision=precision,
            inference=params,
            elapsed_seconds=elapsed,
            attention_calls=dict(mode.calls) if mode is not None else {},
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else 0,
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if gpu else 0,
            torch=torch.__version__,
            hip=torch.version.hip,
            gpu=torch.cuda.get_device_name(0) if gpu else None,
            gfx_override=os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
            sdk_target=os.environ.get("ROCM_SDK_TARGET_FAMILY"),
            outputs=outputs,
            packages={
                d.metadata["Name"]: d.version
                for d in importlib.metadata.distributions()
            },
        )
    finally:
        separator.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    try:
        result = execute(request)
    except Exception as error:
        failure = dict(
            job_id=request["job_id"], error_type=type(error).__name__, error=str(error)
        )
        with args.request.with_name("failure.json").open("x") as handle:
            json.dump(failure, handle, indent=2)
        raise
    with args.request.with_name("result.json").open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
