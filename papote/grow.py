"""Canonical Papote model growth and architecture surgery utilities.

Implements the two experimentally validated zero/near-zero-shock transitions:

1. **Orthogonal-Dual Width Growth** (``grow_width_orthogonal_dual``):
   Widens ``(D0, H0, M0) -> (D1, H1, M1)`` from a single un-averaged FP32 ``WS``
   checkpoint (never from ``SWA`` or decayed ``WSD``):
   - Generates a random orthonormal projection ``Q: (D0, D1 - D0)`` (``Q^T Q = I``).
   - Projects residual writers (``token_embedding``, ``sa.fc``, ``feed_forward[2]``)
     into ``[D0:D1]`` via ``Q`` / ``Q^T`` so new residual channels start at full
     variance parity (``newD_ratio ~ 1.00``) without single-channel clone symmetry.
   - Zeros all incoming reader columns on ``[D0:D1]`` (``qkv[:, D0:]``,
     ``feed_forward[0][:, D0:]``, ``unembed[:, D0:]``) so step-0 interference is
     near-zero (``~1.4 mBPB``) while step-1 gradients on new reader slices start
     at full strength.
   - Initializes added attention heads with ``zero_q_init`` + diverse K/V/G slices
     and zero outgoing columns into ``[:D0]``, and added SwiGLU neurons with
     RMS-matched random input weights and zero outgoing columns.

2. **Exact Per-Head W_q-Rescaled ``k_norm=True`` Surgery** (``apply_knorm_surgery``):
   Measures per-head key norm ``mu_{l,h} = E[||k_{l,h}||_2]`` on a calibration batch
   and rescales ``W_{q,l,h} <- W_{q,l,h} * (mu_{l,h} / sqrt(d_h))`` before enabling
   K-only L2 normalization (``k_norm=True``, ``scale=1.0``), cutting step-0 shock
   ~17x compared to a naive flip.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

from model_specs.fim import list_models
from papote.bpe import BPE
from papote.model import Transformer, extract_model_config, load_checkpoint
from papote.train import atomic_torch_save


def _warn_or_block_non_ws(ckpt_path: str | Path, ckpt_obj: dict, *, allow_non_ws: bool) -> None:
    """Guard against growing from averaged SWA or decayed WSD checkpoints."""
    name_l = Path(ckpt_path).name.lower()
    is_swa = "swa_sources" in ckpt_obj or "swa_mode" in ckpt_obj or "swa" in name_l
    is_wsd = any(tok in name_l for tok in ("-wsd", "_wsd", "endSWA".lower(), "h2e", "decay"))
    if (is_swa or is_wsd) and not allow_non_ws:
        raise ValueError(
            f"Refusing to grow from {ckpt_path!s}: looks like an SWA or decayed WSD checkpoint. "
            "Always branch architecture growth from the last single un-averaged FP32 WS checkpoint "
            "(pass --allow-non-ws to override)."
        )


def grow_width_orthogonal_dual(
    src: Transformer,
    *,
    new_hidden: int,
    new_heads: int,
    new_mlp_dim: int,
    target_ctx: int | None = None,
    rope_base: float | None = None,
    seed: int = 20261227,
) -> Transformer:
    """Widen a Santa/Papote ``Transformer`` via Orthogonal-Dual residual projection."""
    gen = torch.Generator().manual_seed(int(seed))
    cfg = extract_model_config(src)
    d0 = int(cfg["hidden_size"])
    h0 = int(cfg["num_heads"])
    h_kv0 = int(cfg.get("num_kv_heads") or h0)
    d = int(cfg["head_size"])
    dv = int(cfg.get("v_head_size") or d)
    m0 = int(cfg["mlp_dim"])

    if h_kv0 != h0 or dv != d:
        raise ValueError(
            "grow_width_orthogonal_dual currently requires standard MHA (num_kv_heads==num_heads, v_head_size==head_size)"
        )
    n_add_d = int(new_hidden) - d0
    n_add_h = int(new_heads) - h0
    n_add_m = int(new_mlp_dim) - m0
    if n_add_d <= 0 or n_add_h < 0 or n_add_m < 0:
        raise ValueError(
            f"Target dims ({new_hidden}, {new_heads}, {new_mlp_dim}) must expand source ({d0}, {h0}, {m0})"
        )

    # Random orthonormal projection Q: (d0, n_add_d), Q^T Q = I_{n_add_d}
    raw_a = torch.empty((d0, n_add_d), dtype=torch.float32).normal_(0.0, 1.0, generator=gen)
    q_proj, _ = torch.linalg.qr(raw_a, mode="reduced")

    eff_ctx = int(target_ctx) if target_ctx is not None else int(src.context_size.item())
    eff_rope_base = float(rope_base) if rope_base is not None else float(cfg.get("rope_base", 10000.0))

    new_cfg = {
        **cfg,
        "hidden_size": int(new_hidden),
        "num_heads": int(new_heads),
        "num_kv_heads": None,
        "mlp_dim": int(new_mlp_dim),
        "rope_base": eff_rope_base,
    }
    dst = Transformer(
        src.token_embedding.num_tokens,
        context_size=eff_ctx,
        rotary=bool(src.rotary_flag.item()),
        **new_cfg,
    )

    def _rand_rms(shape: tuple[int, ...], std: float) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.float32).normal_(0.0, std, generator=gen)

    def _copy_rmsnorm(d_ln: nn.Module, s_ln: nn.Module) -> None:
        w_old = s_ln.weight.detach().float()
        d_ln.weight[:d0].copy_(w_old)
        d_ln.weight[d0:].fill_(float(w_old.mean().item()))

    def _copy_canon(d_c: nn.Module, s_c: nn.Module) -> None:
        d_c.weight[:d0].copy_(s_c.weight)
        d_c.weight[d0:].zero_()
        d_c.weight[d0:, :, -1] = 1.0

    n_proj = 4 if cfg.get("gate_mode", "elementwise") == "elementwise" else 3

    with torch.no_grad():
        # 1. Token embeddings: emb_new = emb_old @ Q
        ew = src.token_embedding.token_embedding.weight.detach().float()
        dst.token_embedding.token_embedding.weight[:, :d0].copy_(ew)
        dst.token_embedding.token_embedding.weight[:, d0:].copy_(ew @ q_proj)

        # 2. Unembed: zero on [d0:] -> zero step-0 interference, full step-1 gradient
        dst.token_embedding.unembed.weight[:, :d0].copy_(src.token_embedding.unembed.weight)
        dst.token_embedding.unembed.weight[:, d0:].zero_()
        if dst.token_embedding.unembed.bias is not None and src.token_embedding.unembed.bias is not None:
            dst.token_embedding.unembed.bias.copy_(src.token_embedding.unembed.bias)

        # 3. Input RMSNorm & dense residual alphas
        _copy_rmsnorm(dst.layer_norm_in, src.layer_norm_in)
        if dst.dense_residual:
            for a_d, a_s in zip(dst.dense_alphas, src.dense_alphas):
                a_d.copy_(a_s)

        # 4. Transformer blocks
        for d_blk, s_blk in zip(dst.transformer_blocks, src.transformer_blocks):
            _copy_rmsnorm(d_blk.layer_norm1, s_blk.layer_norm1)
            _copy_rmsnorm(d_blk.layer_norm2, s_blk.layer_norm2)
            _copy_canon(d_blk.canon_a, s_blk.canon_a)
            _copy_canon(d_blk.canon_c, s_blk.canon_c)

            sw = s_blk.sa.qkv.weight.detach().float().view(n_proj, h0, d, d0)
            sb = s_blk.sa.qkv.bias.detach().float().view(n_proj, h0, d)
            dw = d_blk.sa.qkv.weight.view(n_proj, new_heads, d, new_hidden)
            db = d_blk.sa.qkv.bias.view(n_proj, new_heads, d)

            # Old heads preserve [:d0], zero on [d0:]
            dw[:, :h0, :, :d0].copy_(sw)
            dw[:, :h0, :, d0:].zero_()
            db[:, :h0].copy_(sb)

            # New heads: zero_q_init on Q, diverse K/V/(G) from existing heads on [:d0], zero on [d0:]
            for k in range(n_add_h):
                sh = (k * 3) % h0
                dw[0, h0 + k].zero_()
                db[0, h0 + k].zero_()
                dw[1:, h0 + k, :, :d0].copy_(sw[1:, sh])
                dw[1:, h0 + k, :, d0:].zero_()
                db[1:, h0 + k].copy_(sb[1:, sh])

            if d_blk.sa.w_go is not None and s_blk.sa.w_go is not None:
                d_blk.sa.w_go[:h0].copy_(s_blk.sa.w_go)
                d_blk.sa.w_go[h0:].zero_()
            if d_blk.sa.b_go is not None and s_blk.sa.b_go is not None:
                d_blk.sa.b_go.view(new_heads, d)[:h0].copy_(s_blk.sa.b_go.view(h0, d))
                d_blk.sa.b_go.view(new_heads, d)[h0:].fill_(1.5)

            # sa.fc: project existing rows into [d0:] via Q^T, zero new head columns
            sfc = s_blk.sa.fc.weight.detach().float()
            d_blk.sa.fc.weight.zero_()
            d_blk.sa.fc.weight[:d0, : h0 * d].copy_(sfc)
            d_blk.sa.fc.weight[d0:, : h0 * d].copy_(q_proj.T @ sfc)

            # MLP ff[0]: RMS-matched fresh neurons on [:d0], zero on [d0:] for all neurons
            sf0_w = s_blk.feed_forward[0].weight.detach().float()
            sf0_b = s_blk.feed_forward[0].bias.detach().float()
            ff0_std = float(sf0_w.std().item())
            df0_w = d_blk.feed_forward[0].weight
            df0_b = d_blk.feed_forward[0].bias

            df0_w[:, :d0].copy_(_rand_rms((2 * new_mlp_dim, d0), ff0_std))
            df0_w[:, d0:].zero_()
            df0_b.zero_()
            df0_w[:m0, :d0].copy_(sf0_w[:m0])
            df0_b[:m0].copy_(sf0_b[:m0])
            df0_w[new_mlp_dim : new_mlp_dim + m0, :d0].copy_(sf0_w[m0 : 2 * m0])
            df0_b[new_mlp_dim : new_mlp_dim + m0].copy_(sf0_b[m0 : 2 * m0])

            # MLP ff[2]: project existing rows into [d0:] via Q^T, zero new neuron columns
            sf2 = s_blk.feed_forward[2].weight.detach().float()
            d_blk.feed_forward[2].weight.zero_()
            d_blk.feed_forward[2].weight[:d0, :m0].copy_(sf2)
            d_blk.feed_forward[2].weight[d0:, :m0].copy_(q_proj.T @ sf2)

    return dst


@torch.no_grad()
def apply_knorm_surgery(
    model: Transformer,
    calib_ids: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> dict[str, list[list[float]]]:
    """Convert a ``k_norm=False`` model to ``k_norm=True`` with exact per-head ``W_q`` rescaling.

    Measures ``mu_{l,h} = E[||k_{l,h}||_2]`` over ``calib_ids`` and rescales each head's
    query rows by ``mu_{l,h} / sqrt(head_size)`` so attention logits remain closely
    matched when switching to L2-normalized keys with ``sdpa_scale=1.0``.
    """
    dev = device or next(model.parameters()).device
    was_training = model.training
    model.eval()

    x_cal = calib_ids.long().to(dev)
    k_norms: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(model.transformer_blocks))}
    hooks = []

    def _make_hook(layer_idx: int, sa):
        def _hook(_mod, inp, _out):
            x_in = inp[0]
            b, l = x_in.shape[0], x_in.shape[1]
            h, h_kv, d = sa.num_heads, sa.num_kv_heads, sa.head_size
            qkv_out = sa.qkv(x_in)
            k_flat = qkv_out[..., h * d : h * d + h_kv * d]
            k = k_flat.reshape(b, l, h_kv, d).float()
            k_norms[layer_idx].append(k.norm(dim=-1).mean(dim=(0, 1)).cpu())

        return _hook

    for i, blk in enumerate(model.transformer_blocks):
        hooks.append(blk.sa.register_forward_hook(_make_hook(i, blk.sa)))

    try:
        model(x_cal)
    finally:
        for h_ref in hooks:
            h_ref.remove()

    per_layer_mu: list[list[float]] = []
    per_layer_scale: list[list[float]] = []
    for i, blk in enumerate(model.transformer_blocks):
        sa = blk.sa
        mu_kv = torch.stack(k_norms[i], dim=0).mean(dim=0)  # (h_kv,)
        repeat = sa.num_heads // sa.num_kv_heads
        mu_h = mu_kv.repeat_interleave(repeat)  # (h,)
        scale_h = (mu_h / math.sqrt(float(sa.head_size))).to(sa.qkv.weight.device, sa.qkv.weight.dtype)

        h, d = sa.num_heads, sa.head_size
        q_w = sa.qkv.weight[: h * d].view(h, d, -1)
        q_w.mul_(scale_h.view(h, 1, 1))
        if sa.qkv.bias is not None:
            q_b = sa.qkv.bias[: h * d].view(h, d)
            q_b.mul_(scale_h.view(h, 1))

        sa.k_norm = True
        per_layer_mu.append([round(float(v), 4) for v in mu_h.tolist()])
        per_layer_scale.append([round(float(v), 4) for v in scale_h.tolist()])

    model.k_norm = True
    if hasattr(model, "k_norm_flag"):
        model.k_norm_flag.fill_(True)
    else:
        model.register_buffer("k_norm_flag", torch.tensor(True, device=dev))

    if was_training:
        model.train()
    return {"mean_k_norm": per_layer_mu, "wq_scale": per_layer_scale}


def save_grown_checkpoint(
    model: Transformer,
    bpe: BPE,
    out_path: str | Path,
    *,
    model_spec: str | None = None,
    fp32: bool = True,
    extra: dict | None = None,
) -> Path:
    """Save a grown/surgeried checkpoint ready for ``papote.train --pretrained``."""
    cfg = extract_model_config(model)
    sd = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point():
            if fp32 or k.endswith(".inv_freq"):
                sd[k] = t.float()
            else:
                sd[k] = t.to(torch.bfloat16)
        else:
            sd[k] = t
    payload = {
        "model_spec": model_spec,
        "cfg": cfg,
        "k_norm": bool(model.k_norm),
        "vocab_size": bpe.vocab_size(),
        "context_size": int(model.context_size.item()),
        "bpe": bpe.state_dict(),
        "state_dict": sd,
    }
    if extra:
        payload.update(extra)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(payload, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Canonical Papote width growth & k_norm surgery CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("width", help="Orthogonal-Dual width growth from a single FP32 WS checkpoint")
    pw.add_argument("--src", required=True, help="Source single FP32 WS checkpoint")
    pw.add_argument("--target-spec", required=True, help="Target spec in model_specs/fim.py (e.g. santa-l-wide)")
    pw.add_argument("--ctx", type=int, default=None, help="Optional target context length (e.g. 2048)")
    pw.add_argument("--rope-base", type=float, default=None, help="Optional ABF RoPE base (e.g. 20000)")
    pw.add_argument("--seed", type=int, default=20261227)
    pw.add_argument("--allow-non-ws", action="store_true", help="Override safety check for SWA/WSD sources")
    pw.add_argument("--bf16", action="store_true", help="Save weights in BF16 (keeps inv_freq in FP32)")
    pw.add_argument("-o", "--out", required=True, help="Output checkpoint path")

    pk = sub.add_parser("knorm", help="Exact W_q-rescaled k_norm=False -> True surgery")
    pk.add_argument("--src", required=True, help="Source k_norm=False checkpoint")
    pk.add_argument("--calib-pt", required=True, help="Eval .pt dict (e.g. benchmarks/assets/eval512_balanced.pt)")
    pk.add_argument("--calib-chunks", type=int, default=8)
    pk.add_argument("--bf16", action="store_true")
    pk.add_argument("-o", "--out", required=True)

    args = ap.parse_args()
    if args.cmd == "width":
        specs = list_models()
        if args.target_spec not in specs:
            raise KeyError(f"Unknown target spec {args.target_spec!r}; known: {sorted(specs)}")
        tcfg = specs[args.target_spec]
        raw_ck = torch.load(args.src, map_location="cpu", weights_only=False)
        _warn_or_block_non_ws(args.src, raw_ck, allow_non_ws=args.allow_non_ws)
        src_model, bpe = load_checkpoint(args.src, device="cpu")
        if bpe is None:
            raise ValueError(f"Source checkpoint {args.src} has no embedded BPE")
        dst = grow_width_orthogonal_dual(
            src_model,
            new_hidden=int(tcfg["hidden_size"]),
            new_heads=int(tcfg["num_heads"]),
            new_mlp_dim=int(tcfg["mlp_dim"]),
            target_ctx=args.ctx,
            rope_base=args.rope_base,
            seed=args.seed,
        )
        out = save_grown_checkpoint(
            dst,
            bpe,
            args.out,
            model_spec=args.target_spec,
            fp32=not args.bf16,
            extra={"grown_from": str(args.src), "growth_method": "orthogonal_dual"},
        )
        print(
            f"Grown {args.src} -> {out} ({dst.num_parameters()/1e6:.2f}M tot / "
            f"{dst.num_parameters_without_embeddings()/1e6:.2f}M bb, ctx={int(dst.context_size.item())})"
        )
    elif args.cmd == "knorm":
        src_model, bpe = load_checkpoint(args.src, device="cpu")
        if bpe is None:
            raise ValueError(f"Source checkpoint {args.src} has no embedded BPE")
        cal_obj = torch.load(args.calib_pt, map_location="cpu", weights_only=False)
        first_tensor = next(iter(cal_obj.values())) if isinstance(cal_obj, dict) else cal_obj
        calib_ids = first_tensor[: args.calib_chunks, :-1]
        stats = apply_knorm_surgery(src_model, calib_ids)
        out = save_grown_checkpoint(
            src_model,
            bpe,
            args.out,
            fp32=not args.bf16,
            extra={"knorm_surgery_from": str(args.src), "knorm_stats": stats},
        )
        print(f"Applied W_q-rescaled k_norm=True surgery -> {out}")


if __name__ == "__main__":
    main()
