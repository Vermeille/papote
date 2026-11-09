from contextlib import nullcontext
from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from papote.model import Transformer


def test_transformer_linear_cross_entropy_matches_materialized_logits():
    torch.manual_seed(0)
    model = Transformer(
        num_tokens=17,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        head_size=4,
        context_size=6,
    )
    input_ids = torch.randint(0, 17, (2, 6))
    output_ids = torch.randint(0, 17, (2, 6))

    logits = model(input_ids)
    expected = F.cross_entropy(
        logits.transpose(1, 2), output_ids, reduction="none"
    )
    actual = model(input_ids, output_ids=output_ids)

    assert actual.shape == output_ids.shape
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_transformer_linear_cross_entropy_backpropagates():
    torch.manual_seed(0)
    model = Transformer(
        num_tokens=17,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        head_size=4,
        context_size=6,
    )
    input_ids = torch.randint(0, 17, (2, 6))
    output_ids = torch.randint(0, 17, (2, 6))

    model(input_ids, output_ids=output_ids).mean().backward()

    assert model.token_embedding.unembed.weight.grad is not None
    assert model.transformer_blocks[0].sa.qkv.weight.grad is not None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "parameter_dtype,autocast_dtype",
    [
        (torch.float32, None),
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float16),
        (torch.bfloat16, None),
        (torch.float16, None),
    ],
    ids=["fp32", "autocast-bf16", "autocast-fp16", "bf16", "fp16"],
)
def test_transformer_linear_cross_entropy_precision(
    device, parameter_dtype, autocast_dtype
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if (
        device == "cuda"
        and torch.bfloat16 in (parameter_dtype, autocast_dtype)
        and not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("CUDA BF16 is unavailable")

    torch.manual_seed(0)
    model = Transformer(
        num_tokens=17,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        head_size=4,
        context_size=6,
    ).to(device=device, dtype=parameter_dtype)
    reference = deepcopy(model)
    input_ids = torch.randint(0, 17, (2, 6), device=device)
    output_ids = torch.randint(0, 17, (2, 6), device=device)
    output_ids[0, 0] = -100
    token_weights = torch.rand(2, 6, device=device)
    context = (
        torch.autocast(device, dtype=autocast_dtype)
        if autocast_dtype is not None
        else nullcontext()
    )
    with context:
        expected = F.cross_entropy(
            reference(input_ids).transpose(1, 2), output_ids, reduction="none"
        )
        actual = model(input_ids, output_ids=output_ids)

    compute_dtype = autocast_dtype or parameter_dtype
    rtol, atol = {
        torch.float32: (1e-5, 1e-6),
        torch.bfloat16: (3e-2, 5e-3),
        torch.float16: (5e-3, 5e-4),
    }[compute_dtype]
    assert actual.shape == output_ids.shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=rtol, atol=atol
    )

    (actual.float() * token_weights).mean().backward()
    (expected.float() * token_weights).mean().backward()
    for parameter, reference_parameter in zip(
        model.parameters(), reference.parameters()
    ):
        assert parameter.grad is not None
        assert parameter.grad.dtype == parameter_dtype
        assert torch.isfinite(parameter.grad).all()
        torch.testing.assert_close(
            parameter.grad, reference_parameter.grad, rtol=rtol, atol=atol
        )
