import torch

from papote.model import (
    Transformer,
    default_swiglu_dim,
    make_transformer,
    transformer_from_checkpoint,
)
from papote.train import build_optimizer


def test_dense_residual_noop_init_and_kv_cache():
    torch.manual_seed(0)
    plain = Transformer(
        num_tokens=256,
        hidden_size=64,
        num_layers=3,
        num_heads=4,
        head_size=16,
        context_size=32,
        unembed_init="xavier",
        dense_residual=False,
    ).eval()
    dense = Transformer(
        num_tokens=256,
        hidden_size=64,
        num_layers=3,
        num_heads=4,
        head_size=16,
        context_size=32,
        unembed_init="xavier",
        dense_residual=True,
    ).eval()
    missing, unexpected = dense.load_state_dict(plain.state_dict(), strict=False)
    assert unexpected == []
    assert len(missing) == 2 * 3 + 1

    x = torch.randint(0, 256, (2, 10))
    with torch.no_grad():
        assert torch.allclose(plain(x), dense(x), atol=1e-5, rtol=1e-5)

        for k, p in enumerate(dense.dense_alphas):
            p.copy_(torch.linspace(-0.2, 1.3, k + 1))
        for blk in dense.transformer_blocks:
            blk.canon_a.weight.zero_()
            blk.canon_c.weight.zero_()
        full = dense(x)
        kv_cache = []
        inc = torch.cat(
            [dense(x[:, t : t + 1], kv_cache=kv_cache) for t in range(x.shape[1])],
            dim=1,
        )
    assert len(kv_cache) == 3
    assert kv_cache[0][0].shape[2] == x.shape[1]
    assert torch.allclose(full, inc, atol=1e-4, rtol=1e-4)


def test_dense_alphas_zero_weight_decay_and_fim_xs_dense():
    model = make_transformer("fim-xs-dense", vocab_size=512, context_len=64)
    assert model.dense_residual is True
    assert len(model.dense_alphas) == 17
    assert sum(p.numel() for p in model.dense_alphas) == 153

    opt = build_optimizer(model, optimizer_name="muon")
    alpha_ids = {id(p) for p in model.dense_alphas}
    found = 0
    for grp in opt.param_groups:
        for p in grp["params"]:
            if id(p) in alpha_ids:
                assert grp["weight_decay"] == 0.0
                found += 1
    assert found == len(model.dense_alphas)


def test_swiglu_default_dim_and_legacy_checkpoint_reload():
    assert default_swiglu_dim(384) == 1024
    assert default_swiglu_dim(512) == 1344
    assert default_swiglu_dim(768) == 2048

    model = make_transformer("fim-xs-dense", vocab_size=256, context_len=32)
    assert model.transformer_blocks[0].feed_forward[2].in_features == 1344

    # Legacy 4*d checkpoints must still rebuild cleanly via transformer_from_checkpoint
    legacy = make_transformer("fim-xs-dense", vocab_size=256, context_len=32, mlp_dim=2048)
    rebuilt = transformer_from_checkpoint(
        {"model_type": "fim-xs-dense", "model": legacy.state_dict()}
    )
    rebuilt.load_state_dict(legacy.state_dict(), strict=True)
    assert rebuilt.transformer_blocks[0].feed_forward[2].in_features == 2048
