"""Public dispatch is scoped and rejects unsupported attention explicitly."""

import pytest
import torch
from torch.nn import functional as F

from harp.pymss_runtime import FlexAttention


def test_dispatch_does_not_patch_global_functions():
    original = F.scaled_dot_product_attention
    q = torch.ones(1, 1, 4, 8)
    expected = F.scaled_dot_product_attention(q, q, q)
    mode = FlexAttention()
    with mode:
        assert torch.equal(q + q, q * 2)
        with pytest.raises(ValueError, match="GPU"):
            F.scaled_dot_product_attention(q, q, q)
    assert F.scaled_dot_product_attention is original
    assert torch.equal(F.scaled_dot_product_attention(q, q, q), expected)
    assert not mode.calls


@pytest.mark.parametrize(
    "options",
    [{"dropout_p": 0.1}, {"is_causal": True}, {"attn_mask": torch.ones(4, 4)}],
)
def test_unsupported_attention_never_falls_back(options):
    q = torch.ones(1, 1, 4, 8)
    with FlexAttention(), pytest.raises(ValueError, match="unmasked inference"):
        F.scaled_dot_product_attention(q, q, q, **options)


def test_training_is_not_silently_treated_as_inference():
    q = torch.ones(1, 1, 4, 8, requires_grad=True)
    with FlexAttention(), pytest.raises(ValueError, match="inference"):
        F.scaled_dot_product_attention(q, q, q)
