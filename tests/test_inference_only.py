from pathlib import Path

import torch

from harp.inference_only import FeatureCache, InferenceDefaults


class _Source:
    calls = 0

    def extract(self, input_path: Path):
        self.calls += 1
        return (
            torch.zeros(8),
            torch.ones(2, 3),
            torch.ones(2),
            torch.ones(2),
            8,
        )


def test_inference_defaults_preserve_quality_profile() -> None:
    assert InferenceDefaults.steps == 48
    assert InferenceDefaults.guidance == 1.0
    assert InferenceDefaults.seed == 7
    assert InferenceDefaults.window_batch_size == 16
    assert InferenceDefaults.vocoder_batch_size == 16
    assert InferenceDefaults.flow_dtype == "fp16"
    assert InferenceDefaults.vocoder_dtype == "fp16"


def test_feature_cache_reuses_exact_source_features(tmp_path: Path) -> None:
    source = _Source()
    model = tmp_path / "content"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"stable input")
    cache = FeatureCache(
        source,
        root=tmp_path / "cache",
        config_digest="config-digest",
        content_model=model,
    )

    first = cache.extract(audio)
    second = cache.extract(audio)

    assert source.calls == 1
    assert all(
        torch.equal(left, right)
        for left, right in zip(first[:4], second[:4], strict=False)
    )
    assert first[4] == second[4] == 8
