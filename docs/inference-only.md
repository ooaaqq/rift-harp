# Inference-only runtime

`harp-infer` is the dedicated local inference entry point. It shares the
checkpoint and model primitives with RIFT-HARP, but it does not load training
commands, optimizers, datasets, or training state. The old `harp-convert-singer`
CLI remains available for existing Kaggle jobs.

The speed profile keeps the established quality parameters and changes only
runtime execution:

| Parameter | Value |
| --- | ---: |
| checkpoint | LuZao 20M EMA |
| Euler steps | 48 |
| guidance | 1.0 |
| seed | 7 |
| Flow window batch | 16 |
| vocoder chunk batch | 16 |
| Flow precision | fp16 |
| vocoder precision | fp16 |

Use `--flow-dtype bf16` or `--vocoder-dtype bf16` when listening tests show a
quality regression. The sampler steps, guidance, seed, visible window, core,
and overlap geometry are independent of these runtime switches.

## Cache

`--feature-cache` stores the CPU tensors produced by ContentVec, FCPE, and RMS
extraction. Each entry is keyed by the source hash, the HARP config digest, and
the ContentVec directory fingerprint. A cache hit skips feature extraction but
still runs Flow sampling and PC-NSF vocoding. Delete the cache after changing
the frontend, ContentVec files, or feature extraction code.

## ROCm

The AMD path requires a ROCm PyTorch environment and the gfx override used by
the current RX 6750 GRE setup:

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export ROCM_SDK_TARGET_FAMILY=gfx1030
```

The current MIOpen package asks for a `gfx1030_20` database while shipping
`gfx1030_36`. A user-owned MIOpen system database directory can provide the
runtime alias; do not rename files inside the Python environment. HIPRTC also
needs the ROCm clang headers, libstdc++ headers, and glibc headers on its
compile include path. These are environment setup concerns, not model inputs.

The ROCm runtime reports math SDPA and keeps Flow/vocoder overlap-add buffers on
the GPU. It records allocated and reserved peak memory in the conversion
manifest.

## Performance switches

`--window-batch-size` controls concurrent HARP windows. `--vocoder-batch-size`
controls same-length PC-NSF chunks. Larger values reduce Python and kernel
launch overhead until memory or kernel efficiency becomes the limit. The
vocoder groups only chunks with identical visible lengths, so the first and
last boundary chunks may remain separate.

`--compile-flow` uses `torch.compile` for the acoustic model. On the current
ROCm/gfx1030 stack, first-run compilation can cost more than it saves for a
single song. It is appropriate for a resident process or a persistent compiler
cache, not for one-shot jobs by default.

The GPU overlap-add path deliberately transfers data to CPU only once per
stage. This is the main reason the inference-only path is separate from the
older compatibility-oriented entry point.

## Validation

Before publishing a speed-profile result, compare it with the established
20M/batch-4 or 20M/batch-4 48-step output on a voiced excerpt. Check high
frequency consonants, breath tails, long notes, and boundary regions. Peak
values alone do not establish perceptual equivalence.
