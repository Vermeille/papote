import pytest
import torch
from papote.model import (
    Transformer,
    Rotary,
    NoRotary,
    make_transformer,
    transformer_from_checkpoint,
)


@pytest.mark.parametrize("rotary", [True, False])
def test_transformer_rotary_flag(rotary):
    model = Transformer(
        num_tokens=10,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        head_size=4,
        context_size=8,
        rotary=rotary,
    )
    expected = Rotary if rotary else NoRotary
    assert isinstance(model.transformer_blocks[0].sa.rotary, expected)


@pytest.mark.parametrize("rotary", [True, False])
def test_rotary_flag_checkpoint_roundtrip(rotary):
    model = make_transformer(
        "tiny-1M",
        vocab_size=10,
        context_len=8,
        rotary=rotary,
    )
    ckpt = {"model_type": "tiny-1M", "model": model.state_dict()}
    loaded = transformer_from_checkpoint(ckpt)
    loaded.load_state_dict(ckpt["model"])
    expected = Rotary if rotary else NoRotary
    assert isinstance(loaded.transformer_blocks[0].sa.rotary, expected)


@pytest.mark.parametrize("rotary", [True, False])
def test_forward_rotary_flag(rotary):
    model = Transformer(
        num_tokens=10,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        head_size=4,
        context_size=8,
        rotary=rotary,
    )
    x = torch.randint(0, 10, (1, 8))
    out = model(x)
    assert out.shape == (1, 8, 10)
