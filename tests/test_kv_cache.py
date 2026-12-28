"""Strict numerical equivalence tests for centralized KVCache + Canon state in papote/model.py."""

from __future__ import annotations

import pytest
import torch

from papote.bpe import BPE
from papote.chatml import generate_chatml_reply, generate_chatml_think_reply
from papote.eval import DEFAULT_BPE
from papote.inspector import stream_generate_rich
from papote.model import KVCache, Transformer
from papote.probe import generate_continuation
from papote.sampler import PromptCFG, Sampler, StopTooLong, Temperature, LogitsComposite


def _make_non_trivial_model(
    *,
    vocab_size: int = 128,
    hidden_size: int = 32,
    num_heads: int = 4,
    num_kv_heads: int | None = None,
    head_size: int = 8,
    v_head_size: int | None = None,
    num_layers: int = 3,
    context_size: int = 32,
    dense_residual: bool = True,
    k_norm: bool = True,
    rotary: bool = True,
    rope_base: float = 20000.0,
    seed: int = 42,
) -> Transformer:
    torch.manual_seed(seed)
    m = Transformer(
        num_tokens=vocab_size,
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_size=head_size,
        num_layers=num_layers,
        mlp_dim=hidden_size * 2,
        context_size=context_size,
        rotary=rotary,
        rope_base=rope_base,
        dense_residual=dense_residual,
        post_gate="feat64",
        post_gate_mul=True,
        post_gate_act="sigmoid",
        post_gate_norm=False,
        v_head_size=v_head_size,
        num_kv_heads=num_kv_heads,
        k_norm=k_norm,
        zero_q_init=False,
    )
    # Randomize zero-init output layers AND Canon causal conv kernels so any Canon/RoPE/KV bug fails loudly!
    with torch.no_grad():
        m.token_embedding.unembed.weight.normal_(0.0, 0.2)
        m.token_embedding.unembed.bias.normal_(0.0, 0.1)
        for blk in m.transformer_blocks:
            blk.sa.fc.weight.normal_(0.0, 0.2)
            blk.feed_forward[2].weight.normal_(0.0, 0.2)
            blk.canon_a.weight.normal_(0.0, 0.5)
            blk.canon_c.weight.normal_(0.0, 0.5)
            if blk.sa.w_go is not None:
                blk.sa.w_go.normal_(0.0, 0.2)
        if m.dense_alphas is not None:
            for a in m.dense_alphas:
                a.normal_(0.5, 0.2)
    m.eval()
    return m


@pytest.mark.parametrize("dense_residual", [True, False])
@pytest.mark.parametrize("k_norm", [True, False])
@pytest.mark.parametrize("rotary", [True, False])
def test_kv_cache_prefill_and_decode_exact_match(dense_residual: bool, k_norm: bool, rotary: bool):
    m = _make_non_trivial_model(dense_residual=dense_residual, k_norm=k_norm, rotary=rotary)
    torch.manual_seed(123)
    x = torch.randint(0, 128, (2, 16))

    with torch.no_grad():
        full_logits = m(x)  # (2, 16, 128)

        cache = m.make_kv_cache(batch_size=2, max_seq_len=32)
        assert isinstance(cache, KVCache)
        pref = m(x[:, :7], kv_cache=cache)
        assert torch.allclose(pref, full_logits[:, :7], atol=1e-4)
        assert cache.seq_len == 7

        steps = []
        for t in range(7, 16):
            lg_t = m(x[:, t : t + 1], kv_cache=cache, last_only=True)
            steps.append(lg_t)
        dec = torch.cat(steps, dim=1)
        assert cache.seq_len == 16
        assert torch.allclose(dec, full_logits[:, 7:], atol=1e-4)


def test_kv_cache_gqa_and_asymmetric_v_head_size():
    m = _make_non_trivial_model(
        hidden_size=32, num_heads=4, num_kv_heads=2, head_size=8, v_head_size=16, dense_residual=True, k_norm=True
    )
    torch.manual_seed(9)
    x = torch.randint(0, 128, (2, 14))
    with torch.no_grad():
        full = m(x)
        cache = m.make_kv_cache(batch_size=2, max_seq_len=32)
        out_chunks = [
            m(x[:, :5], kv_cache=cache),
            m(x[:, 5:9], kv_cache=cache),  # multi-token continuation chunk
            *[m(x[:, t : t + 1], kv_cache=cache) for t in range(9, 14)],
        ]
        got = torch.cat(out_chunks, dim=1)
        assert torch.allclose(got, full, atol=1e-4)


def test_kv_cache_single_token_prefill_below_canon_kernel():
    m = _make_non_trivial_model(dense_residual=True, k_norm=True, rotary=True)
    torch.manual_seed(11)
    x = torch.randint(0, 128, (1, 12))
    with torch.no_grad():
        full = m(x)
        cache = m.make_kv_cache(batch_size=1, max_seq_len=32)
        outs = [m(x[:, t : t + 1], kv_cache=cache) for t in range(12)]
        got = torch.cat(outs, dim=1)
        assert torch.allclose(got, full, atol=1e-4)


@pytest.mark.parametrize("dense_residual", [True, False])
def test_kv_cache_left_padded_variable_length_batch_matches_single_unpadded(dense_residual: bool):
    """Exactness contract for batched RL rollouts and Sampler.sample_batch."""
    m = _make_non_trivial_model(
        dense_residual=dense_residual, k_norm=True, rotary=True, num_kv_heads=2, context_size=32
    )
    torch.manual_seed(77)
    prompts = [
        torch.randint(1, 128, (3,)),
        torch.randint(1, 128, (7,)),
        torch.randint(1, 128, (11,)),
    ]
    gen_steps = torch.randint(1, 128, (3, 5))
    max_p = max(len(p) for p in prompts)
    pad_id = 0

    x_pref = torch.full((3, max_p), pad_id, dtype=torch.long)
    am_pref = torch.zeros((3, max_p), dtype=torch.bool)
    for b, p in enumerate(prompts):
        x_pref[b, max_p - len(p) :] = p
        am_pref[b, max_p - len(p) :] = True

    with torch.no_grad():
        cache = m.make_kv_cache(batch_size=3, max_seq_len=32)
        lg_pref = m(x_pref, kv_cache=cache, attention_mask=am_pref, last_only=True)[:, 0, :]
        step_lgs = [lg_pref]
        for s in range(5):
            lg_s = m(gen_steps[:, s : s + 1], kv_cache=cache, last_only=True)[:, 0, :]
            step_lgs.append(lg_s)
        batched_all = torch.stack(step_lgs, dim=1)  # (3, 6, V)

        # Verify every row matches unpadded single-sequence full forward!
        for b, p in enumerate(prompts):
            full_seq = torch.cat([p, gen_steps[b]], dim=0).unsqueeze(0)
            ref_full = m(full_seq)[0, len(p) - 1 :, :]  # (6, V)
            max_err = (batched_all[b] - ref_full).abs().max().item()
            assert max_err < 1e-4, f"Row {b} (prompt_len={len(p)}) mismatch: max_err={max_err}"


def test_kv_cache_step_window_rollover_and_prefix_edit():
    m = _make_non_trivial_model(context_size=12, dense_residual=True, k_norm=True)
    cache = m.make_kv_cache(1, max_seq_len=12)
    seq = [5, 12, 33, 44, 55, 66, 77, 88, 99, 10, 20, 30, 40, 50]

    with torch.no_grad():
        # Grow from 4 -> 14 (triggers sliding-window rollover once len > 12)
        for end in range(4, len(seq) + 1):
            win = seq[max(0, end - 12) : end]
            got = cache.step_window(m, win, last_only=True)[0, 0]
            ref = m(torch.tensor([win], dtype=torch.long))[0, -1]
            assert torch.allclose(got, ref, atol=1e-4)

        # Edit an earlier token (simulating TokenHealer backtrack) -> auto-reset & exact match
        edited = list(seq[-10:])
        edited[2] = 91
        got_edit = cache.step_window(m, edited, last_only=True)[0, 0]
        ref_edit = m(torch.tensor([edited], dtype=torch.long))[0, -1]
        assert torch.allclose(got_edit, ref_edit, atol=1e-4)


def test_callers_greedy_exact_equivalence_and_cfg():
    bpe = BPE.load(str(DEFAULT_BPE))
    m = _make_non_trivial_model(
        vocab_size=bpe.vocab_size(), hidden_size=32, num_heads=4, head_size=8, num_layers=2, context_size=64
    )
    prompt = "Claire poussa lentement la porte."

    # 1. probe.generate_continuation greedy matches manual uncached greedy token-for-token
    _, cached_ids = generate_continuation(m, bpe, prompt, max_new_tokens=10, temperature=0.0, return_ids=True)
    soh = bpe.token_to_id("<|SOH|>")
    eot = bpe.token_to_id("<|EOT|>")
    ref_ids = ([soh] if soh is not None else []) + list(bpe.encode_text(prompt))
    p_len = len(ref_ids)
    with torch.no_grad():
        for _ in range(10):
            nxt = int(m(torch.tensor([ref_ids[-64:]], dtype=torch.long))[0, -1].argmax().item())
            if eot is not None and nxt == eot:
                break
            ref_ids.append(nxt)
    assert cached_ids == ref_ids[p_len:]

    # 2. inspector.stream_generate_rich (standard + CFG) matches exact greedy tokens
    events = list(stream_generate_rich(m, bpe, prompt, max_new_tokens=10, temperature=0.0, top_k=0, top_p=1.0))
    insp_ids = [e["token"]["id"] for e in events if e["type"] == "token"]
    assert insp_ids == ref_ids[p_len:]

    events_cfg = list(
        stream_generate_rich(m, bpe, prompt, max_new_tokens=8, temperature=0.0, top_k=0, top_p=1.0, cfg=1.5)
    )
    assert any(e["type"] == "done" for e in events_cfg)

    # 3. chatml.generate_chatml_reply & generate_chatml_think_reply run cleanly with shared cache
    msgs = [("system", "Un café."), ("user", "Salut !")]
    rep, _ = generate_chatml_reply(m, bpe, msgs, temperature=0.0, max_new_tokens=6)
    th, rep2, _ = generate_chatml_think_reply(
        m, bpe, msgs, temperature=0.0, max_thought_tokens=5, max_reply_tokens=5
    )
    assert isinstance(rep, str) and isinstance(th, str) and isinstance(rep2, str)

    # 4. sampler.Sampler.sample + PromptCFG + sample_batch with unequal prompt lengths
    sampler = Sampler(
        m,
        bpe,
        logits_policy=LogitsComposite(PromptCFG(m, 1.3, bpe), Temperature(1.0)),
        stopping_criterion=StopTooLong(14),
    )
    out1 = sampler.sample("Bonjour")
    assert isinstance(out1, str) and len(out1) >= len("Bonjour")

    batch_sampler = Sampler(m, bpe, stopping_criterion=StopTooLong(14))
    outs = batch_sampler.sample_batch(["Salut", "Bonjour tout le monde ici"])
    assert len(outs) == 2 and all(isinstance(s, str) for s in outs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kv_cache_cuda_bf16_autocast_equivalence():
    dev = torch.device("cuda")
    m = _make_non_trivial_model(dense_residual=True, k_norm=True, rotary=True, context_size=64).to(dev)
    torch.manual_seed(2026)
    x = torch.randint(0, 128, (2, 20), device=dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        full = m(x).float()
        cache = m.make_kv_cache(batch_size=2, max_seq_len=64, device=dev)
        pref = m(x[:, :10], kv_cache=cache).float()
        decs = [m(x[:, t : t + 1], kv_cache=cache, last_only=True).float() for t in range(10, 20)]
        got = torch.cat([pref] + decs, dim=1)
    assert (got - full).abs().max().item() < 0.08
