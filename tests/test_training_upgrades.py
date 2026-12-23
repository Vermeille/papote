"""Unit tests for non-architectural training, optimizer, scheduler, and kernel upgrades."""

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from papote.bpe import BPE
from papote.data_utils import NFKC
from papote.model import Canon, RMSNorm, Rotary, SelfAttention, TokenDict, Transformer
from papote.sampler import default_sampler
from papote.train import (
    CompositeOptimizer,
    CosineDecayWithFloor,
    build_optimizer,
    default_lr_for_width,
    default_muon_lr_for_width,
)


def _tiny_model(hidden_size=64, num_heads=2, num_layers=2, context_size=32, **kwargs):
    return Transformer(
        num_tokens=64,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        head_size=hidden_size // num_heads,
        context_size=context_size,
        **kwargs,
    )


def test_cosine_decay_step0_warmup_no_peak_spike():
    p = nn.Parameter(torch.zeros(4))
    opt = torch.optim.SGD([{"params": [p], "lr": 1.0, "momentum": 0.95}])
    sched = CosineDecayWithFloor(
        opt,
        total_iters=100,
        warmup_ratio=0.1,
        min_lr_ratio=0.05,
        mom_warmup_iters=20,
        mom_start=0.85,
    )

    # At step 0 (immediately after __init__), LR must start at 0.0 (not peak 1.0!)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)
    assert opt.param_groups[0]["momentum"] == pytest.approx(0.85, abs=1e-12)

    # Monotonic warmup across steps 1..10 up to peak 1.0
    prev = 0.0
    for step in range(1, 11):
        sched.step()
        cur = opt.param_groups[0]["lr"]
        assert cur > prev
        prev = cur
    assert opt.param_groups[0]["lr"] == pytest.approx(1.0, rel=1e-6)
    assert opt.param_groups[0]["momentum"] == pytest.approx(0.95, rel=1e-6)

    # Exceeding total_iters floors cleanly at min_lr_ratio * initial_lr
    for _ in range(120):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.05, rel=1e-6)


def test_cosine_decay_zero_warmup_starts_at_peak_and_resume_restores_lr():
    p = nn.Parameter(torch.zeros(4))
    opt = torch.optim.SGD([{"params": [p], "lr": 2.0, "momentum": 0.95}])
    sched = CosineDecayWithFloor(opt, total_iters=100, warmup_ratio=0.0, min_lr_ratio=0.1)
    assert opt.param_groups[0]["lr"] == pytest.approx(2.0, rel=1e-6)

    for _ in range(50):
        sched.step()
    mid_lr = opt.param_groups[0]["lr"]
    mid_mom = opt.param_groups[0]["momentum"]
    sd = sched.state_dict()

    # Load into a fresh scheduler and verify LR & momentum are restored immediately
    opt2 = torch.optim.SGD([{"params": [p], "lr": 2.0, "momentum": 0.95}])
    sched2 = CosineDecayWithFloor(opt2, total_iters=100, warmup_ratio=0.0, min_lr_ratio=0.1)
    sched2.load_state_dict(sd)
    assert opt2.param_groups[0]["lr"] == pytest.approx(mid_lr, rel=1e-6)
    assert opt2.param_groups[0]["momentum"] == pytest.approx(mid_mom, rel=1e-6)


def test_embed_lr_and_width_scaled_defaults():
    for d in (256, 512, 768):
        model = _tiny_model(hidden_size=d, num_heads=d // 64, num_layers=1)
        opt = build_optimizer(model, lr=None, optimizer_name="adamw", use_cuda=False)
        emb_p = model.token_embedding.token_embedding.weight
        emb_groups = [g for g in opt.param_groups if any(p is emb_p for p in g["params"])]
        other_groups = [g for g in opt.param_groups if not any(p is emb_p for p in g["params"])]
        assert len(emb_groups) == 1
        assert emb_groups[0]["lr"] == pytest.approx(0.3 / math.sqrt(d), rel=1e-6)
        assert emb_groups[0]["weight_decay"] == 0.0
        for g in other_groups:
            assert g["lr"] == pytest.approx(default_lr_for_width(d), rel=1e-6)

    assert default_lr_for_width(256) == pytest.approx(3e-3, rel=1e-6)
    assert default_lr_for_width(512) < default_lr_for_width(256)
    assert default_muon_lr_for_width(256) == pytest.approx(1.8e-2, rel=1e-6)
    assert default_muon_lr_for_width(512) < default_muon_lr_for_width(256)


def test_unembed_no_weight_decay_and_optional_lr():
    model = _tiny_model(hidden_size=64, num_heads=2, num_layers=1)
    unemb_p = model.token_embedding.unembed.weight

    opt = build_optimizer(model, lr=2e-3, optimizer_name="adamw", use_cuda=False)
    unemb_groups = [g for g in opt.param_groups if any(p is unemb_p for p in g["params"])]
    assert len(unemb_groups) == 1
    assert unemb_groups[0]["weight_decay"] == 0.0
    assert unemb_groups[0]["lr"] == pytest.approx(2e-3, rel=1e-6)

    opt_custom = build_optimizer(
        model, lr=2e-3, unembed_lr=5e-3, optimizer_name="adamw", use_cuda=False
    )
    unemb_groups = [g for g in opt_custom.param_groups if any(p is unemb_p for p in g["params"])]
    assert len(unemb_groups) == 1
    assert unemb_groups[0]["weight_decay"] == 0.0
    assert unemb_groups[0]["lr"] == pytest.approx(5e-3, rel=1e-6)

    if torch.cuda.is_available() and hasattr(torch.optim, "Muon"):
        model_cuda = _tiny_model(hidden_size=64, num_heads=2, num_layers=2).cuda()
        unemb_cuda = model_cuda.token_embedding.unembed.weight
        opt_muon = build_optimizer(
            model_cuda, lr=2e-3, unembed_lr=4e-3, optimizer_name="muon", use_cuda=True
        )
        adam_opt, muon_opt = opt_muon.optimizers
        assert not any(p is unemb_cuda for g in muon_opt.param_groups for p in g["params"])
        ug = [g for g in adam_opt.param_groups if any(p is unemb_cuda for p in g["params"])]
        assert len(ug) == 1
        assert ug[0]["weight_decay"] == 0.0
        assert ug[0]["lr"] == pytest.approx(4e-3, rel=1e-6)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and hasattr(torch.optim, "Muon")),
    reason="CUDA Muon unavailable",
)
def test_muon_original_adjust_and_fused_adamw_on_cuda():
    model = _tiny_model(hidden_size=64, num_heads=2, num_layers=2).cuda()
    opt = build_optimizer(model, lr=None, optimizer_name="muon", use_cuda=True)
    assert isinstance(opt, CompositeOptimizer)
    adam_opt, muon_opt = opt.optimizers
    assert adam_opt.defaults.get("fused") is True
    assert muon_opt.defaults.get("adjust_lr_fn") == "original"
    assert muon_opt.param_groups[0]["lr"] == pytest.approx(default_muon_lr_for_width(64), rel=1e-6)
    expected_muon_wd = 0.4 * 0.1 * (default_lr_for_width(64) / default_muon_lr_for_width(64))
    assert muon_opt.param_groups[0]["weight_decay"] == pytest.approx(expected_muon_wd, rel=1e-6)
    assert (
        muon_opt.param_groups[0]["lr"] * muon_opt.param_groups[0]["weight_decay"]
        == pytest.approx(0.4 * default_lr_for_width(64) * 0.1, rel=1e-6)
    )

    opt_custom_wd = build_optimizer(
        model, lr=None, optimizer_name="muon", muon_weight_decay=0.01, use_cuda=True
    )
    assert opt_custom_wd.optimizers[1].param_groups[0]["weight_decay"] == pytest.approx(0.01, rel=1e-6)

    # AdamW fallback on CUDA should also use fused=True
    opt_adam = build_optimizer(model, lr=None, optimizer_name="adamw", use_cuda=True)
    assert opt_adam.defaults.get("fused") is True


def test_zero_unembed_init_default_and_xavier_option():
    td_zero = TokenDict(32, 16)
    assert torch.count_nonzero(td_zero.unembed.weight) == 0
    assert torch.count_nonzero(td_zero.unembed.bias) == 0

    td_xav = TokenDict(32, 16, unembed_init="xavier")
    assert torch.count_nonzero(td_xav.unembed.weight) > 0


def test_rotary_preallocated_non_persistent_and_dtype_preserving():
    rot = Rotary(16, max_seq_len=32)
    assert rot.cos_cached is not None
    assert rot.cos_cached.shape == (32, 16)
    assert "cos_cached" not in rot.state_dict()
    assert "sin_cached" not in rot.state_dict()

    q = torch.randn(2, 4, 16, 16, dtype=torch.bfloat16)
    k = torch.randn(2, 4, 16, 16, dtype=torch.bfloat16)
    v = torch.randn(2, 4, 16, 16, dtype=torch.bfloat16)
    qo, ko, vo = rot(q, k, v)
    assert qo.dtype == torch.bfloat16
    assert ko.dtype == torch.bfloat16
    assert vo.dtype == torch.bfloat16


def test_canon_transpose_free_matches_conv1d():
    torch.manual_seed(0)
    canon = Canon(16, kernel_size=4)
    with torch.no_grad():
        canon.weight.normal_(std=0.5)
    x = torch.randn(2, 11, 16)
    actual = canon(x)
    padded = F.pad(x.transpose(1, 2), (3, 0))
    expected = F.conv1d(padded, canon.weight, bias=None, groups=16).transpose(1, 2)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_bf16_sdpa_and_chunked_ce_defaults():
    model = _tiny_model(hidden_size=32, num_heads=2, num_layers=1, context_size=16)
    assert model.bf16_sdpa is True
    assert model.chunked_ce is True
    assert isinstance(model.transformer_blocks[0].sa, SelfAttention)
    assert model.transformer_blocks[0].sa.bf16_sdpa is True
    assert model.transformer_blocks[0].sa.rotary.cos_cached.shape == (16, 16)


def test_rmsnorm_preserves_bf16_and_matches_nn_rmsnorm():
    torch.manual_seed(0)
    rn_fast = RMSNorm(32)
    rn_ref = nn.RMSNorm(32)
    rn_ref.load_state_dict(rn_fast.state_dict(), strict=True)
    assert set(rn_fast.state_dict().keys()) == {"weight"}

    x_bf = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    y_fast = rn_fast(x_bf)
    y_ref = rn_ref(x_bf.float()).to(torch.bfloat16)
    assert y_fast.dtype == torch.bfloat16
    torch.testing.assert_close(y_fast, y_ref, rtol=1e-2, atol=1e-2)


def test_nfkc_fast_path_and_mojibake_fallback():
    nfkc = NFKC()
    assert nfkc("ｔｅｓｔ café") == "test café"
    assert nfkc("CafÃ©") == "Café"


def test_sampler_sample_batch_returns_multiple_continuations():
    from pathlib import Path

    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _tiny_model(hidden_size=32, num_heads=2, num_layers=1, context_size=16)
    model = Transformer(
        num_tokens=len(bpe.vocab),
        hidden_size=32,
        num_layers=1,
        num_heads=2,
        head_size=16,
        context_size=16,
    )
    sampler = default_sampler(model, bpe, length=8)
    outs = sampler.sample_batch(["<|SOH|>"] * 4)
    assert len(outs) == 4
    assert all(isinstance(s, str) and len(s) > 0 for s in outs)

