"""Minimal inference-only HARP command."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import soundfile as sf

from .inference_only import InferenceConverter, InferenceDefaults


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--finetune", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--content-model", type=Path, required=True)
    parser.add_argument("--pc-nsf-checkout", type=Path, required=True)
    parser.add_argument("--pc-nsf-lock", type=Path, required=True)
    parser.add_argument("--vocoder-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--state", choices=("raw", "ema"), default="ema")
    parser.add_argument("--steps", type=int, default=InferenceDefaults.steps)
    parser.add_argument("--guidance", type=float, default=InferenceDefaults.guidance)
    parser.add_argument("--seed", type=int, default=InferenceDefaults.seed)
    parser.add_argument(
        "--window-batch-size",
        type=int,
        default=InferenceDefaults.window_batch_size,
    )
    parser.add_argument(
        "--vocoder-batch-size", type=int, default=InferenceDefaults.vocoder_batch_size
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--flow-dtype",
        choices=("auto", "bf16", "fp16"),
        default=InferenceDefaults.flow_dtype,
    )
    parser.add_argument(
        "--vocoder-dtype",
        choices=("auto", "bf16", "fp16"),
        default=InferenceDefaults.vocoder_dtype,
    )
    parser.add_argument("--compile-flow", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    converter = InferenceConverter(
        config=args.config,
        finetune=args.finetune,
        content_model=args.content_model,
        pc_nsf_checkout=args.pc_nsf_checkout,
        pc_nsf_lock=args.pc_nsf_lock,
        vocoder_checkpoint=args.vocoder_checkpoint,
        device=args.device,
        state=args.state,
        feature_cache=args.feature_cache,
        flow_dtype=args.flow_dtype,
        vocoder_dtype=args.vocoder_dtype,
        compile_flow=args.compile_flow,
    )
    audio, record = converter.convert(
        args.input,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        window_batch_size=args.window_batch_size,
        vocoder_batch_size=args.vocoder_batch_size,
    )
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output.name}.", dir=args.output.parent)
    )
    try:
        sf.write(
            staging / "converted.wav",
            audio.numpy(),
            record["sample_rate"],
            subtype="FLOAT",
        )
        (staging / "manifest.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(staging / "converted.wav", args.output)
        print(json.dumps(record, indent=2))
    finally:
        for item in staging.iterdir():
            item.unlink(missing_ok=True)
        staging.rmdir()


if __name__ == "__main__":
    main()
