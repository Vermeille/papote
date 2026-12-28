"""Unit tests for the canonical Papote pipeline: naming, growth, BF16 RoPE, SWA, soup, posttrain, and plan."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from model_specs.fim import list_models
from papote.bpe import BPE
from papote.eval import DEFAULT_BPE
from papote.grow import (
    _warn_or_block_non_ws,
    apply_knorm_surgery,
    grow_width_orthogonal_dual,
    save_grown_checkpoint,
)
from papote.model import Transformer, load_checkpoint, make_transformer
from papote.naming import (
    canonical_model_name,
    format_tokens_label,
    inspect_checkpoint_shape,
    link_canonical_checkpoint,
    name_from_spec,
    parse_canonical_name,
)
from papote.pipeline import PipelineConfig, build_pipeline_plan, format_plan, merge_task_vector_soup
from papote.swa import average_checkpoints
from papote.train import EndSWACallback, save_bf16_snapshot


def _tiny_santa(*, hidden_size: int = 32, num_heads: int = 4, mlp_dim: int = 64, k_norm: bool = True, dense: bool = True, rope_base: float = 10000.0) -> Transformer:
    return Transformer(
        num_tokens=128,
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_size=hidden_size // num_heads,
        num_layers=2,
        mlp_dim=mlp_dim,
        context_size=32,
        dense_residual=dense,
        post_gate="feat64",
        post_gate_mul=True,
        post_gate_act="sigmoid",
        post_gate_norm=False,
        k_norm=k_norm,
        zero_q_init=False,
        rope_base=rope_base,
    )


def test_santa_l_wide_spec_and_param_counts():
    specs = list_models()
    assert "santa-l-wide" in specs
    cfg = specs["santa-l-wide"]
    assert cfg["num_layers"] == 8
    assert cfg["hidden_size"] == 1024
    assert cfg["num_heads"] == 16
    assert cfg["head_size"] == 64
    assert cfg["mlp_dim"] == 2624
    assert cfg["k_norm"] is True
    m = make_transformer("santa-l-wide", vocab_size=16384, context_len=64)
    assert 139e6 < m.num_parameters() < 142e6
    assert 106e6 < m.num_parameters_without_embeddings() < 108e6


def test_canonical_naming_format_parse_and_symlinks(tmp_path: Path):
    name = canonical_model_name(
        arch="santa", num_layers=8, hidden_size=1024, gen=3, tokens=1_725_000_000, stage="WS"
    )
    assert name == "santa-L8-d1024-v3-1.73Btoks-WS"
    parsed = parse_canonical_name(f"{name}.pt")
    assert parsed["arch"] == "santa"
    assert parsed["num_layers"] == 8
    assert parsed["hidden_size"] == 1024
    assert parsed["gen"] == 3
    assert parsed["stage"] == "WS"
    assert parsed["tokens"] == 1_730_000_000

    assert format_tokens_label(971_000_000) == "971M"
    assert format_tokens_label(1_500_000_000_000) == "1.5T"
    assert name_from_spec("santa-l-wide", gen=3, tokens="2.6B", stage="WSD") == "santa-L8-d1024-v3-2.6Btoks-WSD"

    with pytest.raises(ValueError):
        parse_canonical_name("santa_w1024_pilot_clean_endSWA4_bf16.pt")

    ckpt_file = tmp_path / "raw_ckpt.pt"
    m = _tiny_santa(hidden_size=32, num_heads=4)
    torch.save({"state_dict": m.state_dict()}, ckpt_file)
    assert inspect_checkpoint_shape(ckpt_file) == (2, 32)
    link_p = link_canonical_checkpoint(ckpt_file, "santa-L2-d32-v1-10Mtoks-WS", models_dir=tmp_path / "models")
    assert link_p.is_symlink()
    assert link_p.resolve() == ckpt_file.resolve()


def test_bf16_snapshot_and_end_swa_preserve_fp32_inv_freq(tmp_path: Path):
    bpe = BPE.load(str(DEFAULT_BPE))
    m = make_transformer("santa-mini", vocab_size=bpe.vocab_size(), context_len=64, rope_base=20000.0)
    snap_path = tmp_path / "snap_bf16.pt"
    save_bf16_snapshot(m, "santa-mini", bpe, snap_path)

    raw = torch.load(snap_path, map_location="cpu", weights_only=False)
    assert raw["cfg"]["rope_base"] == pytest.approx(20000.0)
    inv_keys = [k for k in raw["state_dict"] if k.endswith(".inv_freq")]
    assert inv_keys
    for k in inv_keys:
        assert raw["state_dict"][k].dtype == torch.float32

    reloaded, _ = load_checkpoint(snap_path, device="cpu")
    assert reloaded.transformer_blocks[0].sa.rotary.base == pytest.approx(20000.0, rel=1e-4)

    cb = EndSWACallback(m, snap_iters={1})
    cb.on_batch_end({"iters": 0})
    avg_sd = cb.averaged_bf16_state_dict()
    assert avg_sd is not None
    for k in inv_keys:
        assert avg_sd[k].dtype == torch.float32


def test_orthogonal_dual_width_growth_and_knorm_surgery(tmp_path: Path):
    torch.manual_seed(7)
    src = _tiny_santa(hidden_size=32, num_heads=4, mlp_dim=64, k_norm=True)
    with torch.no_grad():
        for blk in src.transformer_blocks:
            blk.sa.fc.weight.normal_(0.0, 0.05)
            blk.feed_forward[2].weight.normal_(0.0, 0.05)
        src.token_embedding.unembed.weight.normal_(0.0, 0.05)

    dst = grow_width_orthogonal_dual(
        src,
        new_hidden=48,
        new_heads=6,
        new_mlp_dim=96,
        target_ctx=64,
        rope_base=20000.0,
        seed=123,
    )
    assert dst.token_embedding.hidden_size == 48
    assert int(dst.context_size.item()) == 64
    assert dst.transformer_blocks[0].sa.rotary.base == pytest.approx(20000.0)

    # New reader slices on [32:] must be exact zero at step 0
    assert dst.token_embedding.unembed.weight[:, 32:].abs().max().item() == 0.0
    assert dst.transformer_blocks[0].feed_forward[0].weight[:, 32:].abs().max().item() == 0.0

    # Step-1 backward must deliver non-zero gradient immediately into new reader columns
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    loss = dst(x, output_ids=y).mean()
    loss.backward()
    assert dst.token_embedding.unembed.weight.grad[:, 32:].abs().sum().item() > 0.0
    assert dst.transformer_blocks[0].feed_forward[0].weight.grad[:, 32:].abs().sum().item() > 0.0

    # Safety check refuses SWA / WSD source unless overridden
    with pytest.raises(ValueError):
        _warn_or_block_non_ws("santa-L8-d768-v2-1.56Btoks-SWA.pt", {"swa_sources": []}, allow_non_ws=False)
    _warn_or_block_non_ws("santa-L8-d768-v2-1.56Btoks-SWA.pt", {"swa_sources": []}, allow_non_ws=True)

    # W_q-rescaled k_norm=False -> True surgery
    src_no_knorm = _tiny_santa(hidden_size=32, num_heads=4, mlp_dim=64, k_norm=False)
    stats = apply_knorm_surgery(src_no_knorm, x)
    assert src_no_knorm.k_norm is True
    assert bool(src_no_knorm.k_norm_flag.item()) is True
    assert len(stats["wq_scale"]) == 2

    # Round-trip save_grown_checkpoint
    bpe = BPE.load(str(DEFAULT_BPE))
    out_p = save_grown_checkpoint(dst, bpe, tmp_path / "grown.pt", fp32=False)
    ck = torch.load(out_p, map_location="cpu", weights_only=False)
    for k, v in ck["state_dict"].items():
        if k.endswith(".inv_freq"):
            assert v.dtype == torch.float32


def test_swa_state_dict_and_task_vector_soup_preserve_inv_freq(tmp_path: Path):
    bpe = BPE.load(str(DEFAULT_BPE))
    m0 = make_transformer("santa-mini", vocab_size=bpe.vocab_size(), context_len=64, rope_base=20000.0)
    m1 = make_transformer("santa-mini", vocab_size=bpe.vocab_size(), context_len=64, rope_base=20000.0)
    m2 = make_transformer("santa-mini", vocab_size=bpe.vocab_size(), context_len=64, rope_base=20000.0)
    with torch.no_grad():
        m1.load_state_dict(m0.state_dict())
        m2.load_state_dict(m0.state_dict())
        m1.token_embedding.unembed.bias.add_(2.0)
        m2.token_embedding.unembed.bias.add_(4.0)

    p0 = tmp_path / "b0.pt"
    p1 = tmp_path / "b1.pt"
    p2 = tmp_path / "b2.pt"
    save_bf16_snapshot(m0, "santa-mini", bpe, p0)
    save_bf16_snapshot(m1, "santa-mini", bpe, p1)
    save_bf16_snapshot(m2, "santa-mini", bpe, p2)

    # SWA on state_dict BF16 checkpoints
    swa_out = tmp_path / "swa.pt"
    average_checkpoints([p1, p2], swa_out, mode="weights_only")
    swa_ck = torch.load(swa_out, map_location="cpu", weights_only=False)
    assert torch.allclose(
        swa_ck["state_dict"]["token_embedding.unembed.bias"].float(),
        m0.token_embedding.unembed.bias.float() + 3.0,
        atol=1e-2,
    )
    for k, v in swa_ck["state_dict"].items():
        if k.endswith(".inv_freq"):
            assert v.dtype == torch.float32

    # Task-vector soup: M0 + 0.5*(M1 - M0) + 0.25*(M2 - M0) = M0 + 2.0
    soup_out = tmp_path / "soup.pt"
    merge_task_vector_soup(p0, [(p1, 0.5), (p2, 0.25)], soup_out, bf16=True)
    soup_ck = torch.load(soup_out, map_location="cpu", weights_only=False)
    assert torch.allclose(
        soup_ck["state_dict"]["token_embedding.unembed.bias"].float(),
        m0.token_embedding.unembed.bias.float() + 2.0,
        atol=1e-2,
    )
    for k, v in soup_ck["state_dict"].items():
        if k.endswith(".inv_freq"):
            assert v.dtype == torch.float32


def test_canonical_pipeline_plan_generation():
    cfg = PipelineConfig(
        spec="santa-l-wide",
        gen=3,
        ws_tokens="2.5B",
        wsd_tokens="2.6B",
        data="generated/santa_m/data/train_fr_dedup_2049.u16",
        grow_from_ws="generated/models/santa-L8-d768-v2-1.56Btoks-WS.pt",
        grow_init_tokens="1.56B",
    )
    stages = build_pipeline_plan(cfg)
    assert [s.stage for s in stages] == ["grow", "ws", "swa", "wsd", "eval", "probe", "post"]
    assert stages[1].canonical_name == "santa-L8-d1024-v3-2.5Btoks-WS"
    assert stages[2].canonical_name == "santa-L8-d1024-v3-2.5Btoks-SWA"
    assert stages[3].canonical_name == "santa-L8-d1024-v3-2.6Btoks-WSD"
    assert stages[6].canonical_name == "santa-L8-d1024-v3-2.6Btoks-post"
    assert "--z-loss" in stages[3].command
    # ctx=2048, bs=2, gbs=16384 -> accum=4 -> 6000 opt steps == 24000 decay microbatches
    di_idx = stages[3].command.index("--decay-iters")
    assert stages[3].command[di_idx + 1] == "24000"
    rendered = format_plan(stages)
    assert "CANONICAL PAPOTE PIPELINE PLAN" in rendered
    assert "santa-L8-d1024-v3-2.6Btoks-WSD" in rendered


def test_posttrain_chatml_sft_and_dpo_smoke(tmp_path: Path):
    import json
    from papote.posttrain import train_chatml_dpo, train_chatml_sft

    bpe = BPE.load(str(DEFAULT_BPE))
    m = make_transformer("santa-mini", vocab_size=bpe.vocab_size(), context_len=64, rope_base=20000.0)
    base_p = tmp_path / "base_wsd.pt"
    save_bf16_snapshot(m, "santa-mini", bpe, base_p)

    sft_jsonl = tmp_path / "sft.jsonl"
    sft_rows = [
        {
            "messages": [
                ("system", "Un café sous la pluie."),
                ("user", "Tu viens ?"),
                ("thought", "Elle semble hésiter."),
                ("assistant", "Oui, j'arrive tout de suite."),
            ]
        }
    ]
    sft_jsonl.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")

    sft_out = tmp_path / "sft.pt"
    res_sft = train_chatml_sft(
        base_p, [sft_jsonl], sft_out, steps=2, batch_size=2, max_len=64, device="cpu"
    )
    assert Path(res_sft["output"]).is_file()
    sft_ck = torch.load(sft_out, map_location="cpu", weights_only=False)
    for k, v in sft_ck["state_dict"].items():
        if k.endswith(".inv_freq"):
            assert v.dtype == torch.float32

    dpo_jsonl = tmp_path / "dpo.jsonl"
    dpo_rows = [
        {
            "prompt_messages": [("system", "Un café."), ("user", "Salut !")],
            "chosen": "Salut, comment ça va ?",
            "rejected": "Salut Salut Salut Salut.",
        }
    ]
    dpo_jsonl.write_text("\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8")
    dpo_out = tmp_path / "post.pt"
    res_dpo = train_chatml_dpo(
        sft_out, dpo_jsonl, dpo_out, steps=2, max_len=64, device="cpu"
    )
    assert Path(res_dpo["output"]).is_file()
    dpo_ck = torch.load(dpo_out, map_location="cpu", weights_only=False)
    assert dpo_ck["post_stage"] == "chat_think_dpo"
