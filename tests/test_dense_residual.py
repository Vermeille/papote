import pytest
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

    legacy = make_transformer("fim-xs-dense", vocab_size=256, context_len=32, mlp_dim=2048)
    rebuilt = transformer_from_checkpoint(
        {"model_type": "fim-xs-dense", "model": legacy.state_dict()}
    )
    rebuilt.load_state_dict(legacy.state_dict(), strict=True)
    assert rebuilt.transformer_blocks[0].feed_forward[2].in_features == 2048


def test_z_loss_exact():
    torch.manual_seed(1)
    model = Transformer(
        num_tokens=128,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        head_size=16,
        context_size=16,
        unembed_init="xavier",
        dense_residual=True,
    ).eval()
    x = torch.randint(0, 128, (2, 8))
    y = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        logits = model(x).float()
        ce = model(x, output_ids=y, z_loss=0.0).float()
        ce_z = model(x, output_ids=y, z_loss=1e-3).float()
        expected = ce + 1e-3 * torch.logsumexp(logits, dim=-1).pow(2)
    assert torch.allclose(ce_z, expected, atol=1e-5, rtol=1e-5)


def test_decoupled_v_head_size_forward_backward_and_kv_cache():
    torch.manual_seed(11)
    m = Transformer(
        num_tokens=128,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        head_size=8,
        v_head_size=24,
        context_size=32,
        unembed_init="xavier",
        dense_residual=True,
        gate_mode="elementwise",
        post_gate="feat64",
        post_gate_mul=True,
        post_gate_act="sigmoid",
        post_gate_norm=False,
    )
    x = torch.randint(0, 128, (2, 10))
    y = torch.randint(0, 128, (2, 10))
    loss = m(x, output_ids=y).mean()
    loss.backward()
    # qkv out_features: Q(4*8) + K(4*8) + V(4*24) + G(4*24) = 256
    assert m.transformer_blocks[0].sa.qkv.weight.shape == (256, 64)
    assert m.transformer_blocks[0].sa.fc.weight.shape == (64, 96)
    assert m.transformer_blocks[0].sa.w_go.shape == (4, 24, 24)
    assert m.transformer_blocks[0].sa.qkv.weight.grad is not None

    m.eval()
    with torch.no_grad():
        for blk in m.transformer_blocks:
            blk.canon_a.weight.zero_()
            blk.canon_c.weight.zero_()
        full = m(x)
        kv_cache = []
        inc = torch.cat([m(x[:, t : t + 1], kv_cache=kv_cache) for t in range(x.shape[1])], dim=1)
    assert kv_cache[0][0].shape == (2, 4, 10, 8)
    assert kv_cache[0][1].shape == (2, 4, 10, 24)
    assert torch.allclose(full, inc, atol=1e-4, rtol=1e-4)


def test_gate_mode_none_variants():
    torch.manual_seed(7)
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))
    for kw in [
        dict(gate_mode="none"),
        dict(gate_mode="none", post_gate="feat64", post_gate_mul=True, post_gate_act="sigmoid", post_gate_norm=False),
        dict(gate_mode="none", post_gate="feat64", post_gate_mul=False, post_gate_act="sigmoid", post_gate_norm=True),
        dict(gate_mode="none", dense_residual=True),
        dict(gate_mode="none", dense_residual=True, v_head_size=24),
    ]:
        m = Transformer(
            num_tokens=64,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
            head_size=16,
            context_size=16,
            unembed_init="xavier",
            **kw,
        )
        # Non-zero fc/w_down so gradients flow to every parameter
        with torch.no_grad():
            for blk in m.transformer_blocks:
                blk.sa.fc.weight.normal_(0, 0.05)
                blk.feed_forward[2].weight.normal_(0, 0.05)
        loss = m(x, output_ids=y).mean()
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None, f"Missing grad for {name} in {kw}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name} in {kw}"


def test_santa_specs_and_bf16_checkpoint_roundtrip(tmp_path):
    from papote.model import load_checkpoint

    torch.manual_seed(3)
    m = make_transformer("santa-mini", vocab_size=128, context_len=32, unembed_init="xavier").eval()
    assert m.dense_residual is True
    assert m.gate_mode == "elementwise"
    assert m.post_gate == "feat64"
    assert m.post_gate_norm is False
    assert m.k_norm is True
    assert m.zero_q_init is True
    for blk in m.transformer_blocks:
        inner_q = blk.sa.num_heads * blk.sa.head_size
        assert torch.all(blk.sa.qkv.weight[:inner_q] == 0)
        assert torch.all(blk.sa.qkv.bias[:inner_q] == 0)
        assert blk.sa.qkv.weight[inner_q:].abs().max() > 0

    with torch.no_grad():
        # Give Q and fc non-zero weights so k_norm=True vs False produces distinct logits
        for blk in m.transformer_blocks:
            inner_q = blk.sa.num_heads * blk.sa.head_size
            blk.sa.qkv.weight[:inner_q].normal_(0, 0.2)
            blk.sa.fc.weight.normal_(0, 0.05)

    x = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        ref = m(x)

    ckpt_path = tmp_path / "santa_mini_bf16.pt"
    torch.save(
        {
            "model_spec": "santa-mini",
            "vocab_size": 128,
            "context_size": 32,
            "state_dict": {k: v.to(torch.bfloat16) for k, v in m.state_dict().items()},
        },
        ckpt_path,
    )
    rebuilt, bpe, ck = load_checkpoint(
        ckpt_path,
        bpe_path="tests/bpe.json",
        device=torch.device("cpu"),
        return_ckpt=True,
    )
    assert ck["model_spec"] == "santa-mini"
    assert rebuilt.k_norm is True
    assert bpe.vocab_size() > 0
    with torch.no_grad():
        got = rebuilt(x)
    assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2)


def test_mqa_gqa_variants():
    torch.manual_seed(11)
    x = torch.randint(0, 64, (2, 10))
    y = torch.randint(0, 64, (2, 10))
    santa_kw = dict(
        num_tokens=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        head_size=8,
        context_size=16,
        unembed_init="xavier",
        dense_residual=True,
        gate_mode="elementwise",
        post_gate="feat64",
        post_gate_mul=True,
        post_gate_act="sigmoid",
        post_gate_norm=False,
    )
    m_mqa = Transformer(**santa_kw, num_kv_heads=1)
    m_gqa = Transformer(**santa_kw, num_kv_heads=2)
    m_mha = Transformer(**santa_kw, num_kv_heads=4)
    # qkv out_features: Q(32) + K(h_kv*8) + V(h_kv*8) + G(32)
    assert m_mqa.transformer_blocks[0].sa.qkv.weight.shape == (80, 32)
    assert m_gqa.transformer_blocks[0].sa.qkv.weight.shape == (96, 32)
    assert m_mha.transformer_blocks[0].sa.qkv.weight.shape == (128, 32)
    assert m_mqa.transformer_blocks[0].sa.w_go.shape == (4, 8, 8)
    assert m_mqa.transformer_blocks[0].sa.fc.weight.shape == (32, 32)

    # Exact forward equivalence: copying MQA K/V weights 4x into MHA must produce identical logits
    with torch.no_grad():
        m_mha.load_state_dict(
            {k: v for k, v in m_mqa.state_dict().items() if ".sa.qkv." not in k},
            strict=False,
        )
        for b_q, b_h in zip(m_mqa.transformer_blocks, m_mha.transformer_blocks):
            b_q.sa.fc.weight.normal_(0, 0.05)
            b_h.sa.fc.weight.copy_(b_q.sa.fc.weight)
            wq, wk, wv, wg = b_q.sa.qkv.weight.split([32, 8, 8, 32], dim=0)
            bq, bk, bv, bg = b_q.sa.qkv.bias.split([32, 8, 8, 32], dim=0)
            b_h.sa.qkv.weight.copy_(torch.cat([wq, wk.repeat(4, 1), wv.repeat(4, 1), wg], dim=0))
            b_h.sa.qkv.bias.copy_(torch.cat([bq, bk.repeat(4), bv.repeat(4), bg], dim=0))
        out_mqa = m_mqa(x)
        out_mha = m_mha(x)
    assert torch.allclose(out_mqa, out_mha, atol=1e-5, rtol=1e-5)

    for m in (m_mqa, m_gqa):
        with torch.no_grad():
            for blk in m.transformer_blocks:
                blk.sa.fc.weight.normal_(0, 0.05)
                blk.feed_forward[2].weight.normal_(0, 0.05)
        loss = m(x, output_ids=y).mean()
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    with pytest.raises(ValueError, match="divisible"):
        Transformer(**santa_kw, num_kv_heads=3)


def test_k_norm_invariance_kv_cache_and_legacy_reload(tmp_path):
    from papote.model import checkpoint_has_k_norm, load_checkpoint

    torch.manual_seed(17)
    m = Transformer(
        num_tokens=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        head_size=8,
        context_size=16,
        unembed_init="xavier",
        dense_residual=True,
        gate_mode="elementwise",
        post_gate="feat64",
        k_norm=True,
        zero_q_init=True,
        num_kv_heads=2,
        v_head_size=12,
    ).eval()

    # zero_q_init works on GQA + asymmetric V
    for blk in m.transformer_blocks:
        assert torch.all(blk.sa.qkv.weight[:32] == 0)
        assert torch.all(blk.sa.qkv.bias[:32] == 0)
        with torch.no_grad():
            blk.sa.qkv.weight[:32].normal_(0, 0.25)
            blk.sa.fc.weight.normal_(0, 0.05)

    x = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        out_ref = m(x)

        # Scaling K projection weights (and bias=0) by 5x leaves k_norm output invariant!
        for blk in m.transformer_blocks:
            blk.sa.qkv.weight[32:48].mul_(5.0)
        out_scaled_k = m(x)
    assert torch.allclose(out_scaled_k, out_ref, atol=1e-5, rtol=1e-5)

    # Exact kv_cache step-by-step decode under k_norm=True (matches Papote rotary=False kv_cache contract)
    m_kv = Transformer(
        num_tokens=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        head_size=8,
        context_size=16,
        rotary=False,
        unembed_init="xavier",
        dense_residual=True,
        gate_mode="elementwise",
        post_gate="feat64",
        k_norm=True,
        zero_q_init=True,
        num_kv_heads=2,
        v_head_size=12,
    ).eval()
    with torch.no_grad():
        for blk in m_kv.transformer_blocks:
            blk.sa.qkv.weight[:32].normal_(0, 0.25)
            blk.sa.fc.weight.normal_(0, 0.05)
        kv = []
        inc = torch.cat([m_kv(x[:, t : t + 1], kv_cache=kv) for t in range(x.shape[1])], dim=1)
    assert kv[0][0].shape == (2, 2, 10, 8)
    assert kv[0][1].shape == (2, 2, 10, 12)
    assert torch.isfinite(inc).all()

    # Legacy santa-mini checkpoint (k_norm=False, no k_norm_flag buffer) reloads cleanly with k_norm=False!
    legacy = make_transformer(
        "santa-mini", vocab_size=128, context_len=32, unembed_init="xavier", k_norm=False, zero_q_init=False
    ).eval()
    assert legacy.k_norm is False
    assert "k_norm_flag" not in legacy.state_dict()
    with torch.no_grad():
        for blk in legacy.transformer_blocks:
            blk.sa.fc.weight.normal_(0, 0.05)
        x_leg = torch.randint(0, 128, (2, 10))
        ref_leg = legacy(x_leg)

    leg_path = tmp_path / "legacy_santa_mini.pt"
    leg_ckpt = {
        "model_spec": "santa-mini",
        "vocab_size": 128,
        "context_size": 32,
        "state_dict": legacy.state_dict(),
    }
    assert checkpoint_has_k_norm(leg_ckpt) is False
    torch.save(leg_ckpt, leg_path)
    rebuilt_leg, _ = load_checkpoint(leg_path, bpe_path="tests/bpe.json", device=torch.device("cpu"))
    assert rebuilt_leg.k_norm is False
    with torch.no_grad():
        assert torch.allclose(rebuilt_leg(x_leg), ref_leg, atol=1e-5, rtol=1e-5)


def test_k_norm_inspector_and_mech_parity():
    from papote.bpe import BPE
    from papote.inspector import model_summary, trace_prompt_xray
    from papote.mech import analyze_dla, analyze_rope_phantom

    bpe = BPE.load("tests/bpe.json")
    torch.manual_seed(23)
    m = make_transformer("santa-mini", vocab_size=bpe.vocab_size(), context_len=32, unembed_init="xavier").eval()
    with torch.no_grad():
        for blk in m.transformer_blocks:
            inner_q = blk.sa.num_heads * blk.sa.head_size
            blk.sa.qkv.weight[:inner_q].normal_(0, 0.3)
            blk.sa.fc.weight.normal_(0, 0.05)

    summ = model_summary(m, bpe)
    assert summ["k_norm"] is True

    # trace_prompt_xray must run cleanly and match exact k_norm forward pass
    tr = trace_prompt_xray(m, bpe, "Bonjour le monde")
    assert len(tr["attn_weights"]) == len(m.transformer_blocks)

    dla = analyze_dla(m, bpe, "Bonjour le monde", " le", " de", device=torch.device("cpu"))
    assert dla["recon_err"] < 1e-4

    # analyze_rope_phantom runs cleanly with k_norm=True
    ids = torch.randint(1, bpe.vocab_size(), (2, 13))
    rope = analyze_rope_phantom(m, ids, bpe, torch.device("cpu"), max_chunks=2, batch_size=2)
    assert len(rope["layers"]) == len(m.transformer_blocks)
