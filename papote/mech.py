"""Canonical Mechanistic Interpretability & Diagnostics Suite for Papote models.

Provides four self-contained, CPU- and GPU-compatible analyses that work on any
Papote :class:`~papote.model.Transformer` (dense or standard residual, with or
without Qwen input gates, with or without Santa ``feat64`` posterior gates, and
with arbitrary GQA or asymmetric ``v_head_size``):

  1. ``gates`` — Weight-space spectral & structural audit of Qwen input gates (``W_g``),
     Santa posterior gates (``w_go``, ``b_go``), Canon depthwise conv taps, and dense
     residual routing weights (``dense_alphas``).
  2. ``rope`` — Phantom-gradient X-ray of RoPE (``∂(-L)/∂φ``, ``∂(-L)/∂r``,
     ``∂(-L)/∂S``): tangential vs radial energy, frequency-octave drift, and
     relative-distance residual bias.
  3. ``norms`` — Residual stream decomposition (``emb``, per-layer ``SA`` and ``MLP``
     RMS + alignment), norm-vs-confidence correlations, and positional BPB / entropy /
     calibration-gap curve.
  4. ``dla`` — Exact Direct Logit Attribution & running Logit Lens (exact to float32
     precision because Papote has no final RMSNorm before ``unembed``), with per-head
     attribution, gate open-rates, and top attended tokens.

Examples:
  # Run all four analyses on a checkpoint (CPU or GPU)
  uv run python -m papote.mech \\
      --ckpt generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt \\
      --analysis all

  # Run Direct Logit Attribution on a custom prompt & target contrast
  uv run python -m papote.mech \\
      --ckpt generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt \\
      --analysis dla \\
      --prompt "Paul pose ses clés sur la table et sort. Marie les range dans le tiroir. Quand Paul revient, il cherche d'abord" \\
      --target-good " sur" --target-bad " dans"
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import types

import numpy as np
import torch
import torch.nn.functional as F

from papote.bpe import BPE
from papote.eval import DEFAULT_EV512, load_eval_sets
from papote.model import Transformer, load_checkpoint

LN2 = math.log(2.0)

DEFAULT_DLA_PROMPT = (
    "<|SOH|>Paul pose ses clés sur la table et sort. "
    "Marie les range dans le tiroir. "
    "Quand Paul revient, il cherche d'abord"
)
DEFAULT_DLA_GOOD = " sur"
DEFAULT_DLA_BAD = " dans"


def _eff_rank(s: torch.Tensor) -> float:
    p = s.float().pow(2)
    p = p / p.sum().clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-12).log()).sum().item()
    return float(math.exp(ent))


def _rank_for_var(s: torch.Tensor, thresh: float) -> int:
    s2 = s.float().pow(2)
    c = s2.cumsum(0) / s2.sum().clamp_min(1e-12)
    idx = (c >= thresh).nonzero(as_tuple=False)
    return int(idx[0].item()) + 1 if len(idx) else int(len(s))


def _subspace_r2(wg_h: torch.Tensor, basis: torch.Tensor) -> float:
    """Fraction of ``||wg_h||_F^2`` lying in the row-space of ``basis`` (k x D)."""
    q_orth, _ = torch.linalg.qr(basis.float().T)
    proj = wg_h.float() @ q_orth @ q_orth.T
    return float(proj.pow(2).sum() / wg_h.float().pow(2).sum().clamp_min(1e-12))


def _balanced_block_energy(wg: torch.Tensor) -> tuple[float, float]:
    """Return ``(unbalanced_max, balanced_greedy)`` block-diagonal energy fractions for ``wg (H, dv, D)``."""
    h_cnt, _, d_model = wg.shape
    col_e = wg.float().pow(2).sum(dim=1)  # (H, D)
    tot = float(col_e.sum().item())
    unbal = float(col_e.max(dim=0).values.sum().item()) / max(tot, 1e-12)

    cap = max(1, d_model // h_cnt)
    counts = [0] * h_cnt
    top2 = torch.topk(col_e, k=min(2, h_cnt), dim=0).values
    margin = top2[0] - (top2[1] if h_cnt > 1 else 0.0)
    order = torch.argsort(margin, descending=True).tolist()
    bal_sum = 0.0
    for j in order:
        for hi in torch.argsort(col_e[:, j], descending=True).tolist():
            if counts[hi] < cap:
                counts[hi] += 1
                bal_sum += float(col_e[hi, j].item())
                break
    return unbal, bal_sum / max(tot, 1e-12)


def _split_qkvg(sa):
    """Split ``sa.qkv`` weights & biases into ``(Wq, Wk, Wv, Wg, bg)`` with per-head shapes."""
    h, h_kv, d, dv = sa.num_heads, sa.num_kv_heads, sa.head_size, sa.v_head_size
    w = sa.qkv.weight.detach().float().cpu()
    b = sa.qkv.bias.detach().float().cpu() if sa.qkv.bias is not None else torch.zeros(w.shape[0])
    if sa.gate_mode == "elementwise":
        wq, wk, wv, wg = w.split([h * d, h_kv * d, h_kv * dv, h * dv], dim=0)
        _, _, _, bg = b.split([h * d, h_kv * d, h_kv * dv, h * dv], dim=0)
        return (
            wq.reshape(h, d, -1),
            wk.reshape(h_kv, d, -1),
            wv.reshape(h_kv, dv, -1),
            wg.reshape(h, dv, -1),
            bg.reshape(h, dv),
        )
    wq, wk, wv = w.split([h * d, h_kv * d, h_kv * dv], dim=0)
    return (
        wq.reshape(h, d, -1),
        wk.reshape(h_kv, d, -1),
        wv.reshape(h_kv, dv, -1),
        None,
        None,
    )


# ---------------------------------------------------------------------------
# 1. Weight-space gate, Canon & dense-residual routing analysis
# ---------------------------------------------------------------------------


@torch.no_grad()
def analyze_gates(model: Transformer) -> dict:
    """Spectral & structural analysis of Qwen gates, Santa ``w_go`` post-gates, Canon taps, and dense routing."""
    d_model = int(model.token_embedding.hidden_size)
    layers = []

    for li, blk in enumerate(model.transformer_blocks):
        sa = blk.sa
        h, h_kv, d, dv = sa.num_heads, sa.num_kv_heads, sa.head_size, sa.v_head_size
        wq, wk, wv, wg, bg = _split_qkvg(sa)
        wo = sa.fc.weight.detach().float().cpu().reshape(d_model, h, dv).permute(1, 2, 0)  # (H, dv, D)

        row: dict = {
            "layer": li,
            "num_heads": h,
            "num_kv_heads": h_kv,
            "head_size": d,
            "v_head_size": dv,
        }

        if wg is not None:
            wg_full = wg.reshape(h * dv, d_model)
            blk_w = d_model // h
            if blk_w * h == d_model:
                diag_e = sum(float(wg[hi, :, hi * blk_w : (hi + 1) * blk_w].pow(2).sum().item()) for hi in range(h))
                diag_frac = diag_e / max(float(wg_full.pow(2).sum().item()), 1e-12)
            else:
                diag_frac = float("nan")
            unbal, bal = _balanced_block_energy(wg)

            s_full = torch.linalg.svdvals(wg_full)
            h_ers, h_r80s, rq_h, rk_h, rv_h, ro_h, top_bases = [], [], [], [], [], [], []
            k_ov = min(16, dv, d_model)
            kv_rep = h // h_kv
            for hi in range(h):
                _, sh, vh = torch.linalg.svd(wg[hi], full_matrices=False)
                h_ers.append(_eff_rank(sh))
                h_r80s.append(_rank_for_var(sh, 0.80))
                top_bases.append(vh[:k_ov])
                rq_h.append(_subspace_r2(wg[hi], wq[hi]))
                rk_h.append(_subspace_r2(wg[hi], wk[hi // kv_rep]))
                rv_h.append(_subspace_r2(wg[hi], wv[hi // kv_rep]))
                ro_h.append(_subspace_r2(wg[hi], wo[hi]))

            ovs = []
            for i in range(h):
                for j in range(i + 1, h):
                    ovs.append(float((top_bases[i] @ top_bases[j].T).pow(2).sum().item() / max(k_ov, 1)))

            row["qwen_gate"] = {
                "diag_block_pct": round(diag_frac * 100.0, 2) if math.isfinite(diag_frac) else None,
                "perm_bal_pct": round(bal * 100.0, 2),
                "perm_max_pct": round(unbal * 100.0, 2),
                "eff_rank": round(_eff_rank(s_full), 2),
                "rank80": _rank_for_var(s_full, 0.80),
                "rank90": _rank_for_var(s_full, 0.90),
                "head_eff_rank": round(float(np.mean(h_ers)), 2),
                "head_rank80": round(float(np.mean(h_r80s)), 2),
                "r2_wq_pct": round(float(np.mean(rq_h)) * 100.0, 2),
                "r2_wk_pct": round(float(np.mean(rk_h)) * 100.0, 2),
                "r2_wv_pct": round(float(np.mean(rv_h)) * 100.0, 2),
                "r2_wo_pct": round(float(np.mean(ro_h)) * 100.0, 2),
                "cross_head_overlap_pct": round(float(np.mean(ovs)) * 100.0, 2) if ovs else 0.0,
                "bias_mean": round(float(bg.mean().item()), 3),
                "bias_open_pct": round(float(torch.sigmoid(bg).mean().item()) * 100.0, 2),
            }

        if sa.w_go is not None:
            wgo = sa.w_go.detach().float().cpu()
            wgo_ers = [_eff_rank(torch.linalg.svdvals(wgo[hi])) for hi in range(h)]
            wgo_r80 = [_rank_for_var(torch.linalg.svdvals(wgo[hi]), 0.80) for hi in range(h)]
            pg_info = {
                "head_eff_rank": round(float(np.mean(wgo_ers)), 2),
                "head_rank80": round(float(np.mean(wgo_r80)), 2),
                "frob_mean": round(float(wgo.flatten(1).norm(dim=1).mean().item()), 3),
            }
            if sa.b_go is not None:
                bgo = sa.b_go.detach().float().cpu()
                pg_info["bias_mean"] = round(float(bgo.mean().item()), 3)
                pg_info["bias_open_pct"] = round(float(torch.sigmoid(bgo).mean().item()) * 100.0, 2)
            row["post_gate"] = pg_info

        # Canon local causal conv tap distribution (last tap = current token t)
        ca = blk.canon_a.weight.detach().float().cpu().squeeze(1).pow(2).mean(dim=0)
        cc = blk.canon_c.weight.detach().float().cpu().squeeze(1).pow(2).mean(dim=0)
        ca_past = float(ca[:-1].sum() / ca.sum().clamp_min(1e-12))
        cc_past = float(cc[:-1].sum() / cc.sum().clamp_min(1e-12))
        row["canon_past_energy_pct"] = {"sa": round(ca_past * 100.0, 2), "mlp": round(cc_past * 100.0, 2)}
        layers.append(row)

    dense_summary = None
    if model.dense_residual and model.dense_alphas is not None:
        af = model.dense_alphas[-1].detach().float().cpu().tolist()
        sa_a = [af[1 + 2 * i] for i in range(len(model.transformer_blocks))]
        mlp_a = [af[2 + 2 * i] for i in range(len(model.transformer_blocks))]
        dense_summary = {
            "alpha_final_emb": round(af[0], 4),
            "alpha_final_sa": [round(v, 4) for v in sa_a],
            "alpha_final_mlp": [round(v, 4) for v in mlp_a],
            "sa_mean": round(float(np.mean(sa_a)), 4),
            "mlp_mean": round(float(np.mean(mlp_a)), 4),
        }

    return {
        "hidden_size": d_model,
        "num_layers": len(model.transformer_blocks),
        "gate_mode": model.gate_mode,
        "post_gate": model.post_gate,
        "dense_residual": model.dense_residual,
        "layers": layers,
        "dense_routing": dense_summary,
    }


# ---------------------------------------------------------------------------
# 2. RoPE Phantom-Gradient X-Ray
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def _sh_corr(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.reshape(-1), b.reshape(-1)
    denom = max(float(np.linalg.norm(af) * np.linalg.norm(bf)), 1e-12)
    return float(np.dot(af, bf) / denom)


def analyze_rope_phantom(
    model: Transformer,
    chunks: torch.Tensor,
    bpe: BPE,
    device: torch.device,
    *,
    max_chunks: int = 16,
    batch_size: int = 4,
) -> dict:
    """Measure exact RoPE phantom gradients (phase rotation, radial amplitude, and score bias)."""
    model.eval()
    pad_id = bpe.token_to_id("<|NUL|>")
    n_l = len(model.transformer_blocks)
    sa0 = model.transformer_blocks[0].sa
    if not hasattr(sa0.rotary, "inv_freq"):
        return {"error": "Model does not use Rotary embeddings."}

    h = sa0.num_heads
    d = sa0.head_size
    d2 = d // 2
    use_chunks = chunks[:max_chunks].long().to(device)
    seq_len = use_chunks.shape[1] - 1
    n_mb = max(1, math.ceil(len(use_chunks) / batch_size))

    orig_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    e_rot = np.zeros(n_l, dtype=np.float64)
    e_rad = np.zeros(n_l, dtype=np.float64)
    g_dlogw = [np.zeros((2, h, d2), dtype=np.float64) for _ in range(n_l)]
    g_relbias = [np.zeros((2, h, seq_len), dtype=np.float64) for _ in range(n_l)]
    band_g2 = np.zeros((n_l, d2), dtype=np.float64)
    band_qk2 = np.zeros((n_l, d2), dtype=np.float64)

    tril_idx = torch.arange(seq_len, device=device)
    delta_mat = (tril_idx[:, None] - tril_idx[None, :]).clamp_min(0)
    lower_mask = (tril_idx[:, None] >= tril_idx[None, :]).float()
    causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
    inv_freq = sa0.rotary.inv_freq.detach().float().to(device)
    t_pos = torch.arange(seq_len, device=device, dtype=torch.float32)

    try:
        for mb in range(n_mb):
            half = 0 if mb < max(1, n_mb // 2) else 1
            ch = use_chunks[mb * batch_size : (mb + 1) * batch_size]
            x_ids, y_ids = ch[:, :-1], ch[:, 1:]
            captured = [None] * n_l
            orig_fwds = []

            for li, blk in enumerate(model.transformer_blocks):
                sa = blk.sa
                orig_fwds.append(sa.forward)

                def make_fwd(layer_idx: int):
                    def sa_fwd(self, x, kv_cache=None, positions=None):
                        b, l = x.shape[0], x.shape[1]
                        nh, nh_kv, hd, hdv = self.num_heads, self.num_kv_heads, self.head_size, self.v_head_size
                        hd2 = hd // 2
                        xf = x.float()
                        qkv_w = self.qkv.weight.float()
                        qkv_b = self.qkv.bias.float() if self.qkv.bias is not None else None
                        qkv_out = F.linear(xf, qkv_w, qkv_b)
                        if self.gate_mode == "elementwise":
                            q, k, v, g = qkv_out.split([nh * hd, nh_kv * hd, nh_kv * hdv, nh * hdv], dim=-1)
                            g = g.reshape(b, l, nh, hdv).permute(0, 2, 1, 3)
                        else:
                            q, k, v = qkv_out.split([nh * hd, nh_kv * hd, nh_kv * hdv], dim=-1)
                            g = None
                        q = q.reshape(b, l, nh, hd).permute(0, 2, 1, 3)
                        k = k.reshape(b, l, nh_kv, hd).permute(0, 2, 1, 3)
                        v = v.reshape(b, l, nh_kv, hdv).permute(0, 2, 1, 3)
                        if nh_kv != nh:
                            rep = nh // nh_kv
                            k = k.repeat_interleave(rep, dim=1)
                            v = v.repeat_interleave(rep, dim=1)

                        base_phi = torch.einsum("t,f->tf", t_pos[:l], self.rotary.inv_freq.float().to(x.device)).view(
                            1, 1, l, hd2
                        )
                        dphi_q = torch.zeros(b, nh, l, hd2, device=x.device, dtype=torch.float32, requires_grad=True)
                        dphi_k = torch.zeros(b, nh, l, hd2, device=x.device, dtype=torch.float32, requires_grad=True)
                        dr_q = torch.zeros(b, nh, l, hd2, device=x.device, dtype=torch.float32, requires_grad=True)
                        dr_k = torch.zeros(b, nh, l, hd2, device=x.device, dtype=torch.float32, requires_grad=True)

                        eq = torch.cat((base_phi + dphi_q, base_phi + dphi_q), dim=-1)
                        ek = torch.cat((base_phi + dphi_k, base_phi + dphi_k), dim=-1)
                        qr = (q * eq.cos() + _rotate_half(q) * eq.sin()) * torch.cat((dr_q, dr_q), dim=-1).exp()
                        kr = (k * ek.cos() + _rotate_half(k) * ek.sin()) * torch.cat((dr_k, dr_k), dim=-1).exp()

                        if getattr(self, "k_norm", False):
                            kr_eff = F.normalize(kr, dim=-1, eps=1e-6)
                            scores = torch.matmul(qr, kr_eff.transpose(-2, -1))
                        else:
                            scores = torch.matmul(qr, kr.transpose(-2, -1)) * (hd ** -0.5)
                        s_hook = torch.zeros_like(scores, requires_grad=True)
                        scores = (scores + s_hook).masked_fill(causal_mask[:l, :l].view(1, 1, l, l), float("-inf"))
                        attn = torch.softmax(scores, dim=-1)
                        att = torch.matmul(attn, v)

                        if self.post_gate == "feat64" and self.w_go is not None:
                            att_in = F.rms_norm(att, (hdv,), eps=1e-6) if self.post_gate_norm else att
                            post = torch.einsum("bhld,hde->bhle", att_in, self.w_go.float())
                            if self.post_gate_mul and self.b_go is not None:
                                p_gate = torch.sigmoid(post + self.b_go.float().view(1, nh, 1, hdv))
                                att = (att * torch.sigmoid(g) * p_gate) if g is not None else (att * p_gate)
                            else:
                                att = att * torch.sigmoid(g + post if g is not None else post)
                        elif g is not None:
                            att = att * torch.sigmoid(g)

                        captured[layer_idx] = {
                            "qr": qr.detach(),
                            "kr": kr.detach(),
                            "dphi_q": dphi_q,
                            "dphi_k": dphi_k,
                            "dr_q": dr_q,
                            "dr_k": dr_k,
                            "s_hook": s_hook,
                        }
                        out = F.linear(att.permute(0, 2, 1, 3).reshape(b, l, nh * hdv), self.fc.weight.float())
                        return out.to(x.dtype)

                    return sa_fwd

                sa.forward = types.MethodType(make_fwd(li), sa)

            try:
                tl = model(x_ids, output_ids=y_ids).float()
                mask = y_ids.ne(pad_id) if pad_id is not None else torch.ones_like(y_ids, dtype=torch.bool)
                loss = (tl * mask).sum() / mask.sum().clamp_min(1)
                loss.backward()
            finally:
                for blk, ofwd in zip(model.transformer_blocks, orig_fwds):
                    blk.sa.forward = ofwd

            with torch.no_grad():
                half_div = max(1, n_mb // 2 if half == 0 else n_mb - n_mb // 2)
                for li, c in enumerate(captured):
                    gq_phi = -c["dphi_q"].grad
                    gk_phi = -c["dphi_k"].grad
                    gq_rad = -c["dr_q"].grad
                    gk_rad = -c["dr_k"].grad
                    gs = -c["s_hook"].grad
                    qr, kr = c["qr"], c["kr"]

                    q_n2 = (qr[..., :d2].pow(2) + qr[..., d2:].pow(2)).clamp_min(1e-8)
                    k_n2 = (kr[..., :d2].pow(2) + kr[..., d2:].pow(2)).clamp_min(1e-8)
                    e_rot[li] += float(((gq_phi.pow(2) / q_n2) + (gk_phi.pow(2) / k_n2)).sum().item())
                    e_rad[li] += float(((gq_rad.pow(2) / q_n2) + (gk_rad.pow(2) / k_n2)).sum().item())

                    band_g2[li] += (gq_phi.pow(2) + gk_phi.pow(2)).mean(dim=(0, 1, 2)).cpu().numpy() / n_mb
                    band_qk2[li] += (q_n2 + k_n2).mean(dim=(0, 1, 2)).cpu().numpy() / n_mb

                    dw = ((gq_phi + gk_phi) * t_pos.view(1, 1, seq_len, 1) * inv_freq.view(1, 1, 1, d2)).sum(dim=(0, 2))
                    g_dlogw[li][half] += dw.cpu().numpy() / half_div

                    flat_d = delta_mat.reshape(-1)
                    for hi in range(h):
                        vals = (gs[:, hi].sum(dim=0) * lower_mask).reshape(-1)
                        acc = torch.zeros(seq_len, device=device).scatter_add_(0, flat_d, vals)
                        g_relbias[li][half, hi] += acc.cpu().numpy() / half_div
    finally:
        for p, rq in zip(model.parameters(), orig_req):
            p.requires_grad_(rq)

    layer_rows = []
    for li in range(n_l):
        rot_pct = float(e_rot[li] / max(e_rot[li] + e_rad[li], 1e-12) * 100.0)
        layer_rows.append(
            {
                "layer": li,
                "rot_pct": round(rot_pct, 2),
                "rad_pct": round(100.0 - rot_pct, 2),
                "dlogw_split_r": round(_sh_corr(g_dlogw[li][0], g_dlogw[li][1]), 3),
                "dlogw_mean": round(float(g_dlogw[li].mean()), 5),
                "relbias_split_r": round(_sh_corr(g_relbias[li][0], g_relbias[li][1]), 3),
            }
        )

    inv_np = inv_freq.cpu().numpy()
    q_step = max(1, d2 // 4)
    octaves = []
    for b0 in range(0, d2, q_step):
        b1 = min(d2, b0 + q_step)
        octaves.append(
            {
                "bands": f"{b0}..{b1 - 1}",
                "wavelength_tok": [round(float(2 * math.pi / inv_np[b0]), 1), round(float(2 * math.pi / inv_np[b1 - 1]), 1)],
                "qk_norm2": round(float(band_qk2[:, b0:b1].mean()), 4),
                "g_phi2": round(float(band_g2[:, b0:b1].mean()), 6),
                "mean_dlogw": round(float(np.mean([g_dlogw[li][:, :, b0:b1].mean() for li in range(n_l)])), 5),
            }
        )

    rb_mean = np.mean([g_relbias[li].mean(axis=(0, 1)) for li in range(n_l)], axis=0)
    dist_buckets = {}
    for label, a, b in [
        ("d=0", 0, 1),
        ("d=1", 1, 2),
        ("d=2", 2, 3),
        ("d=3", 3, 4),
        ("d=4..7", 4, 8),
        ("d=8..15", 8, 16),
        ("d=16..63", 16, 64),
        ("d=64+", 64, seq_len),
    ]:
        if a < seq_len:
            dist_buckets[label] = round(float(rb_mean[a : min(b, seq_len)].mean()), 5)

    return {
        "n_chunks": int(len(use_chunks)),
        "seq_len": int(seq_len),
        "rope_base": float(sa0.rotary.base),
        "layers": layer_rows,
        "octaves": octaves,
        "rel_distance_bias": dist_buckets,
    }


# ---------------------------------------------------------------------------
# 3. Residual Stream Decomposition, Norm Calibration & Positional BPB Curve
# ---------------------------------------------------------------------------


@torch.no_grad()
def forward_decomposed(model: Transformer, input_ids: torch.Tensor):
    """Exact decomposition of ``Transformer`` into ``emb``, per-layer ``SA_l``, ``MLP_l``, and final ``logits``.

    Works identically for both ``dense_residual=True`` and ``dense_residual=False`` models.
    Returns ``(slots, h_final, logits)`` where ``slots`` is a list of ``(name, alpha, vec)`` tuples
    whose weighted sum ``sum(alpha * vec)`` equals ``h_final`` identically.
    """
    emb = model.token_embedding(input_ids, latents=None, embed=True)
    if torch.is_autocast_enabled(emb.device.type):
        emb = emb.to(torch.get_autocast_dtype(emb.device.type))
    emb = model.layer_norm_in(emb)

    n_l = len(model.transformer_blocks)
    if model.dense_residual and model.dense_alphas is not None:
        feats = [emb]

        def mix_vec(alpha):
            a = alpha.to(emb.dtype)
            h_mix = a[0] * feats[0]
            for j in range(1, len(feats)):
                h_mix = h_mix + a[j] * feats[j]
            return h_mix

        step = 0
        for blk in model.transformer_blocks:
            h_sa = blk.layer_norm1(mix_vec(model.dense_alphas[step]))
            feats.append(blk.sa(blk.canon_a(h_sa)))
            step += 1
            h_mlp = blk.layer_norm2(mix_vec(model.dense_alphas[step]))
            feats.append(blk.feed_forward(blk.canon_c(h_mlp)))
            step += 1
        af = model.dense_alphas[-1].detach().float().tolist()
    else:
        feats = [emb]
        x = emb
        for blk in model.transformer_blocks:
            sa_out = blk.sa(blk.canon_a(blk.layer_norm1(x)))
            feats.append(sa_out)
            x = x + sa_out
            mlp_out = blk.feed_forward(blk.canon_c(blk.layer_norm2(x)))
            feats.append(mlp_out)
            x = x + mlp_out
        af = [1.0] * (1 + 2 * n_l)

    names = ["emb"] + [item for i in range(n_l) for item in (f"L{i}.SA", f"L{i}.MLP")]
    slots = [(nm, float(a), f.float()) for nm, a, f in zip(names, af, feats)]
    h_final = sum(a * f for _, a, f in slots)
    w_u = model.token_embedding.unembed.weight.detach().float()
    b_u = model.token_embedding.unembed.bias.detach().float() if model.token_embedding.unembed.bias is not None else None
    logits = F.linear(h_final, w_u, b_u)
    return slots, h_final, logits


@torch.no_grad()
def analyze_norms_and_positions(
    model: Transformer,
    chunks: torch.Tensor,
    bpe: BPE,
    device: torch.device,
    *,
    max_chunks: int = 24,
    batch_size: int = 8,
) -> dict:
    """Measure per-layer SA/MLP norms, norm-confidence correlations, and positional BPB/entropy curves."""
    model.eval()
    pad_id = bpe.token_to_id("<|NUL|>")
    bl = torch.tensor(bpe.token_byte_lengths(), dtype=torch.float32, device=device)
    use_chunks = chunks[:max_chunks].long().to(device)
    n_l = len(model.transformer_blocks)
    seq_len = use_chunks.shape[1] - 1

    sa_rms_acc = np.zeros(n_l, dtype=np.float64)
    mlp_rms_acc = np.zeros(n_l, dtype=np.float64)
    cos_sm_acc = np.zeros(n_l, dtype=np.float64)
    pos_nats = np.zeros(seq_len, dtype=np.float64)
    pos_ent = np.zeros(seq_len, dtype=np.float64)
    pos_bytes = np.zeros(seq_len, dtype=np.float64)

    all_h_norm, all_sa_norm, all_mlp_norm, all_ent, all_ce, all_p1 = [], [], [], [], [], []
    n_batches = 0
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    for s0 in range(0, len(use_chunks), batch_size):
        bt = use_chunks[s0 : s0 + batch_size]
        x, y = bt[:, :-1], bt[:, 1:]
        mask = y.ne(pad_id) if pad_id is not None else torch.ones_like(y, dtype=torch.bool)
        with amp_ctx:
            slots, h_fin, logits = forward_decomposed(model, x)

        h_sa_tot = torch.zeros_like(h_fin)
        h_mlp_tot = torch.zeros_like(h_fin)
        for li in range(n_l):
            _, a_sa, v_sa = slots[1 + 2 * li]
            _, a_mlp, v_mlp = slots[2 + 2 * li]
            w_sa = a_sa * v_sa
            w_mlp = a_mlp * v_mlp
            sa_rms_acc[li] += float(w_sa.pow(2).mean(dim=-1).sqrt().mean().item())
            mlp_rms_acc[li] += float(w_mlp.pow(2).mean(dim=-1).sqrt().mean().item())
            cos_sm_acc[li] += float(F.cosine_similarity(w_sa, w_mlp, dim=-1).mean().item())
            h_sa_tot = h_sa_tot + w_sa
            h_mlp_tot = h_mlp_tot + w_mlp
        n_batches += 1

        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        ent = -(p * log_p).sum(dim=-1)
        ce = F.nll_loss(log_p.reshape(-1, log_p.size(-1)), y.reshape(-1), reduction="none").view_as(y)
        p1 = p.max(dim=-1).values
        m_f = mask.float()
        yb = bl[y]

        pos_nats += (ce * m_f).sum(dim=0).cpu().numpy()
        pos_ent += (ent * m_f).sum(dim=0).cpu().numpy()
        pos_bytes += (yb * m_f).sum(dim=0).cpu().numpy()

        sl = slice(min(32, seq_len // 4), seq_len)
        m_sl = mask[:, sl]
        all_h_norm.append(h_fin[:, sl].norm(dim=-1)[m_sl].cpu())
        all_sa_norm.append(h_sa_tot[:, sl].norm(dim=-1)[m_sl].cpu())
        all_mlp_norm.append(h_mlp_tot[:, sl].norm(dim=-1)[m_sl].cpu())
        all_ent.append(ent[:, sl][m_sl].cpu())
        all_ce.append(ce[:, sl][m_sl].cpu())
        all_p1.append(p1[:, sl][m_sl].cpu())

    h_cat = torch.cat(all_h_norm)
    sa_cat = torch.cat(all_sa_norm)
    mlp_cat = torch.cat(all_mlp_norm)
    ent_cat = torch.cat(all_ent)
    ce_cat = torch.cat(all_ce)
    p1_cat = torch.cat(all_p1)

    def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
        if len(a) < 2 or a.std() < 1e-12 or b.std() < 1e-12:
            return 0.0
        return round(float(torch.corrcoef(torch.stack([a, b]))[0, 1].item()), 3)

    layer_norms = []
    for li in range(n_l):
        sr = float(sa_rms_acc[li] / max(1, n_batches))
        mr = float(mlp_rms_acc[li] / max(1, n_batches))
        layer_norms.append(
            {
                "layer": li,
                "sa_rms": round(sr, 4),
                "mlp_rms": round(mr, 4),
                "sa_to_mlp": round(sr / max(mr, 1e-8), 3),
                "cos_sa_mlp": round(float(cos_sm_acc[li] / max(1, n_batches)), 3),
            }
        )

    pos_buckets = []
    for label, a, b in [
        ("0..15", 0, 16),
        ("16..63", 16, 64),
        ("64..127", 64, 128),
        ("128..255", 128, 256),
        ("256..511", 256, 512),
    ]:
        if a >= seq_len:
            continue
        b_cl = min(b, seq_len)
        nb = float(pos_bytes[a:b_cl].sum())
        if nb <= 0:
            continue
        bpb = float(pos_nats[a:b_cl].sum() / nb / LN2)
        ebpb = float(pos_ent[a:b_cl].sum() / nb / LN2)
        pos_buckets.append(
            {
                "positions": label,
                "bpb": round(bpb, 5),
                "ent_bpb": round(ebpb, 5),
                "gap_m": round((bpb - ebpb) * 1000.0, 2),
            }
        )

    return {
        "n_chunks": int(len(use_chunks)),
        "mean_h_norm": round(float(h_cat.mean().item()), 3),
        "mean_sa_norm": round(float(sa_cat.mean().item()), 3),
        "mean_mlp_norm": round(float(mlp_cat.mean().item()), 3),
        "correlations": {
            "r_h_entropy": _corr(h_cat, ent_cat),
            "r_h_top1_p": _corr(h_cat, p1_cat),
            "r_h_ce": _corr(h_cat, ce_cat),
            "r_sa_entropy": _corr(sa_cat, ent_cat),
            "r_mlp_entropy": _corr(mlp_cat, ent_cat),
        },
        "layers": layer_norms,
        "positional_bpb": pos_buckets,
    }


# ---------------------------------------------------------------------------
# 4. Exact Direct Logit Attribution (DLA) & Head-Level Circuit Readout
# ---------------------------------------------------------------------------


@torch.no_grad()
def analyze_dla(
    model: Transformer,
    bpe: BPE,
    prompt: str = DEFAULT_DLA_PROMPT,
    target_good: str = DEFAULT_DLA_GOOD,
    target_bad: str | None = DEFAULT_DLA_BAD,
    device: torch.device | None = None,
) -> dict:
    """Exact sublayer & per-head Direct Logit Attribution at the final position of ``prompt``."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    ids_list = bpe.encode_text(prompt)
    ids = torch.tensor([ids_list], dtype=torch.long, device=device)
    tok_strs = [bpe.decode_text([i]) for i in ids_list]

    good_ids = bpe.encode_text(target_good)
    if not good_ids:
        raise ValueError(f"target_good {target_good!r} encoded to empty token list.")
    tok_good = int(good_ids[0])

    tok_bad = None
    if target_bad is not None:
        bad_ids = bpe.encode_text(target_bad)
        if not bad_ids:
            raise ValueError(f"target_bad {target_bad!r} encoded to empty token list.")
        tok_bad = int(bad_ids[0])

    d_model = int(model.token_embedding.hidden_size)
    n_l = len(model.transformer_blocks)

    # Capture per-head outputs, attention weights, and gate open-rates via exact SA wrappers
    head_vecs: dict[int, torch.Tensor] = {}
    attn_last: dict[int, torch.Tensor] = {}
    sg_last: dict[int, torch.Tensor] = {}
    sp_last: dict[int, torch.Tensor] = {}
    orig_fwds = []

    for li, blk in enumerate(model.transformer_blocks):
        sa = blk.sa
        orig_fwds.append((sa, sa.forward))

        def make_sa(layer_idx: int, mod):
            def wrapped(x, kv_cache=None, positions=None):
                b, l = x.shape[0], x.shape[1]
                nh, nh_kv, hd, hdv = mod.num_heads, mod.num_kv_heads, mod.head_size, mod.v_head_size
                qkv_out = mod.qkv(x)
                if mod.gate_mode == "elementwise":
                    q, k, v, g = qkv_out.split([nh * hd, nh_kv * hd, nh_kv * hdv, nh * hdv], dim=-1)
                    g = g.reshape(b, l, nh, hdv).permute(0, 2, 1, 3)
                else:
                    q, k, v = qkv_out.split([nh * hd, nh_kv * hd, nh_kv * hdv], dim=-1)
                    g = None
                q = q.reshape(b, l, nh, hd).permute(0, 2, 1, 3)
                k = k.reshape(b, l, nh_kv, hd).permute(0, 2, 1, 3)
                v = v.reshape(b, l, nh_kv, hdv).permute(0, 2, 1, 3)
                q, k, v = mod.rotary(q, k, v, positions=positions)
                if nh_kv != nh:
                    rep = nh // nh_kv
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)

                if getattr(mod, "k_norm", False):
                    k = F.normalize(k.float(), dim=-1, eps=1e-6).to(q.dtype)
                    scores = torch.matmul(q.float(), k.float().transpose(-2, -1))
                else:
                    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (hd ** -0.5)
                cmask = torch.triu(torch.ones(l, l, device=x.device, dtype=torch.bool), diagonal=1)
                aw = F.softmax(scores.masked_fill(cmask, float("-inf")), dim=-1)
                att = torch.matmul(aw, v.float()).to(x.dtype)

                sg = torch.sigmoid(g) if g is not None else None
                sp = None
                if mod.post_gate == "feat64" and mod.w_go is not None:
                    att_in = F.rms_norm(att.float(), (hdv,), eps=1e-6).to(att.dtype) if mod.post_gate_norm else att
                    post = torch.einsum("bhld,hde->bhle", att_in, mod.w_go.to(att.dtype))
                    if mod.post_gate_mul and mod.b_go is not None:
                        sp = torch.sigmoid(post + mod.b_go.view(1, nh, 1, hdv).to(att.dtype))
                        gated = (att * sg * sp) if sg is not None else (att * sp)
                    else:
                        gated = att * torch.sigmoid(g + post if g is not None else post)
                elif sg is not None:
                    gated = att * sg
                else:
                    gated = att

                wo = mod.fc.weight.detach().float().view(d_model, nh, hdv)
                hvs = [torch.matmul(wo[:, hi, :], gated[0, hi, -1, :].float()) for hi in range(nh)]
                head_vecs[layer_idx] = torch.stack(hvs, dim=0)  # (nh, d_model)
                attn_last[layer_idx] = aw[0, :, -1, :].detach().cpu()  # (nh, l)
                if sg is not None:
                    sg_last[layer_idx] = sg[0, :, -1, :].float().mean(-1).detach().cpu()
                if sp is not None:
                    sp_last[layer_idx] = sp[0, :, -1, :].float().mean(-1).detach().cpu()

                return mod.fc(gated.permute(0, 2, 1, 3).contiguous().reshape(b, l, nh * hdv))

            return wrapped

        sa.forward = make_sa(li, sa)

    try:
        slots, h_final, logits_recon = forward_decomposed(model, ids)
        logits_true = model(ids)[0, -1].float()
    finally:
        for sa, f in orig_fwds:
            sa.forward = f

    lg_r = logits_recon[0, -1].float()
    recon_err = float((lg_r - logits_true).abs().max().item())

    w_u = model.token_embedding.unembed.weight.detach().float()
    b_u = model.token_embedding.unembed.bias.detach().float() if model.token_embedding.unembed.bias is not None else None
    if tok_bad is not None:
        w_dir = w_u[tok_good] - w_u[tok_bad]
        b_dir = float((b_u[tok_good] - b_u[tok_bad]).item()) if b_u is not None else 0.0
        metric_name = f"logit({bpe.decode_text([tok_good])!r}) - logit({bpe.decode_text([tok_bad])!r})"
    else:
        w_dir = w_u[tok_good] - w_u.mean(dim=0)
        b_dir = float((b_u[tok_good] - b_u.mean()).item()) if b_u is not None else 0.0
        metric_name = f"centered_logit({bpe.decode_text([tok_good])!r})"

    sublayers = []
    cum_h = torch.zeros(d_model, device=device, dtype=torch.float32)
    sum_sa, sum_mlp = 0.0, 0.0
    for sname, alpha, vec in slots:
        contrib = alpha * vec[0, -1]
        dla_val = float((w_dir @ contrib).item())
        if sname.endswith(".SA"):
            sum_sa += dla_val
        elif sname.endswith(".MLP"):
            sum_mlp += dla_val
        cum_h = cum_h + contrib
        lg_c = w_u @ cum_h + (b_u if b_u is not None else 0.0)
        p_c = F.softmax(lg_c, dim=-1)
        top3 = torch.topk(p_c, k=min(3, p_c.numel()))
        sublayers.append(
            {
                "sublayer": sname,
                "alpha": round(alpha, 4),
                "dla": round(dla_val, 4),
                "p_good_pct": round(float(p_c[tok_good].item()) * 100.0, 2),
                "p_bad_pct": round(float(p_c[tok_bad].item()) * 100.0, 2) if tok_bad is not None else None,
                "top3": [(bpe.decode_text([int(i)]), round(float(p) * 100.0, 1)) for p, i in zip(top3.values, top3.indices)],
            }
        )

    heads = []
    for li in range(n_l):
        alpha_sa = slots[1 + 2 * li][1]
        nh = model.transformer_blocks[li].sa.num_heads
        for hi in range(nh):
            val = float((w_dir @ (alpha_sa * head_vecs[li][hi])).item())
            k_top = min(3, attn_last[li].shape[-1])
            tv, ti = torch.topk(attn_last[li][hi], k=k_top)
            heads.append(
                {
                    "head": f"L{li}.H{hi}",
                    "dla": round(val, 4),
                    "sg": round(float(sg_last[li][hi].item()), 3) if li in sg_last else None,
                    "sp": round(float(sp_last[li][hi].item()), 3) if li in sp_last else None,
                    "top_attn": [(int(i), tok_strs[int(i)], round(float(w), 3)) for w, i in zip(tv, ti)],
                }
            )
    heads_sorted = sorted(heads, key=lambda x: x["dla"])

    probs_final = F.softmax(logits_true, dim=-1)
    return {
        "prompt": prompt,
        "metric": metric_name,
        "tok_good": [tok_good, bpe.decode_text([tok_good])],
        "tok_bad": [tok_bad, bpe.decode_text([tok_bad])] if tok_bad is not None else None,
        "p_good_pct": round(float(probs_final[tok_good].item()) * 100.0, 2),
        "p_bad_pct": round(float(probs_final[tok_bad].item()) * 100.0, 2) if tok_bad is not None else None,
        "total_logit_metric": round(float((w_dir @ h_final[0, -1]).item() + b_dir), 4),
        "bias_contrib": round(b_dir, 4),
        "sum_sa_dla": round(sum_sa, 4),
        "sum_mlp_dla": round(sum_mlp, 4),
        "recon_err": round(recon_err, 6),
        "sublayers": sublayers,
        "top_boosters": list(reversed(heads_sorted[-5:])),
        "top_inhibitors": heads_sorted[:5],
    }


# ---------------------------------------------------------------------------
# CLI Printers & Entry Point
# ---------------------------------------------------------------------------


def _print_gates(res: dict):
    print(f"\n=== 1. GATE, CANON & DENSE ROUTING ANALYSIS (L={res['num_layers']}, D={res['hidden_size']}, gate={res['gate_mode']}, post={res['post_gate']}) ===")
    print(
        f"  {'L':>2s} | {'Wg Diag%':>8s} {'PermBal%':>8s} {'Wg eRk':>6s} {'r80':>4s} {'h-eRk':>5s} "
        f"{'R2(Q/K/V/O)%':>18s} | {'w_go eRk':>8s} {'b_go open':>9s} | {'Canon past(SA/MLP)%':>19s}"
    )
    print("  " + "-" * 106)
    for row in res["layers"]:
        qg = row.get("qwen_gate")
        pg = row.get("post_gate")
        cp = row["canon_past_energy_pct"]
        if qg:
            diag_s = f"{qg['diag_block_pct']:7.1f}%" if qg["diag_block_pct"] is not None else "    n/a "
            q_str = (
                f"{diag_s} {qg['perm_bal_pct']:7.1f}% {qg['eff_rank']:6.1f} {qg['rank80']:4d} {qg['head_eff_rank']:5.1f} "
                f"{qg['r2_wq_pct']:4.0f}/{qg['r2_wk_pct']:3.0f}/{qg['r2_wv_pct']:3.0f}/{qg['r2_wo_pct']:3.0f}%"
            )
        else:
            q_str = f"{'n/a':>54s}"
        if pg:
            op = f"{pg['bias_open_pct']:8.1f}%" if "bias_open_pct" in pg else "      n/a"
            p_str = f"{pg['head_eff_rank']:8.1f} {op}"
        else:
            p_str = f"{'n/a':>18s}"
        print(f"  L{row['layer']} | {q_str} | {p_str} | {cp['sa']:8.1f}% / {cp['mlp']:7.1f}%")
    if res["dense_routing"]:
        dr = res["dense_routing"]
        print(
            f"  Dense final alphas: emb={dr['alpha_final_emb']:+.3f} | "
            f"SA mean={dr['sa_mean']:+.3f} {dr['alpha_final_sa']} | "
            f"MLP mean={dr['mlp_mean']:+.3f} {dr['alpha_final_mlp']}"
        )


def _print_rope(res: dict):
    print(f"\n=== 2. ROPE PHANTOM-GRADIENT X-RAY (n_chunks={res['n_chunks']}, base={res['rope_base']:.0f}) ===")
    if "error" in res:
        print(f"  {res['error']}")
        return
    print(f"  {'L':>2s} | {'Rot%':>6s} {'Rad%':>6s} | {'dlogw r_sh':>10s} {'mean(dlogw)':>12s} | {'RelBias r_sh':>12s}")
    print("  " + "-" * 62)
    for row in res["layers"]:
        print(
            f"  L{row['layer']} | {row['rot_pct']:5.1f}% {row['rad_pct']:5.1f}% | "
            f"{row['dlogw_split_r']:+10.3f} {row['dlogw_mean']:+12.5f} | {row['relbias_split_r']:+12.3f}"
        )
    print("  Frequency octaves (fast -> slow):")
    for o in res["octaves"]:
        print(
            f"    f[{o['bands']:6s}] wl={o['wavelength_tok'][0]:6.1f}..{o['wavelength_tok'][1]:7.1f} tok | "
            f"||qk||^2={o['qk_norm2']:.4f} | g_phi^2={o['g_phi2']:.6f} | mean_dlogw={o['mean_dlogw']:+.5f}"
        )
    rb_s = "  ".join(f"{k}:{v:+.4f}" for k, v in res["rel_distance_bias"].items())
    print(f"  Rel-distance bias gradient (+ = GD wants MORE attn): {rb_s}")


def _print_norms(res: dict):
    print(f"\n=== 3. RESIDUAL NORMS, CONFIDENCE CALIBRATION & POSITIONAL BPB (n_chunks={res['n_chunks']}) ===")
    c = res["correlations"]
    print(
        f"  Mean norms: ||h_final||={res['mean_h_norm']:.2f} (SA={res['mean_sa_norm']:.2f}, MLP={res['mean_mlp_norm']:.2f}) | "
        f"r(||h||, H)={c['r_h_entropy']:+.3f}  r(||h||, top1_p)={c['r_h_top1_p']:+.3f}  r(||h||, CE)={c['r_h_ce']:+.3f}"
    )
    print("  Per-layer update RMS: " + " | ".join(
        f"L{r['layer']}:SA={r['sa_rms']:.2f}/MLP={r['mlp_rms']:.2f}(cos={r['cos_sa_mlp']:+.2f})" for r in res["layers"]
    ))
    print("  Positional BPB: " + " | ".join(
        f"pos {p['positions']}: bpb={p['bpb']:.4f} (gap={p['gap_m']:+.1f}m)" for p in res["positional_bpb"]
    ))


def _print_dla(res: dict):
    print(f"\n=== 4. DIRECT LOGIT ATTRIBUTION: {res['metric']} ===")
    p_bad_s = f" | P(bad)={res['p_bad_pct']:.2f}%" if res["p_bad_pct"] is not None else ""
    print(
        f"  Final: P(good)={res['p_good_pct']:.2f}%{p_bad_s} | metric={res['total_logit_metric']:+.3f} "
        f"(SUM SA={res['sum_sa_dla']:+.3f}, SUM MLP={res['sum_mlp_dla']:+.3f}, bias={res['bias_contrib']:+.3f}) "
        f"| recon_err={res['recon_err']:.2e}"
    )
    print(f"  {'Sublayer':9s} | {'alpha':>6s} | {'DLA':>8s} | {'P(good)':>7s} | Top-3 Logit Lens")
    print("  " + "-" * 86)
    for row in res["sublayers"]:
        t3 = ", ".join(f"{tok!r}:{pct:.0f}%" for tok, pct in row["top3"])
        print(f"  {row['sublayer']:9s} | {row['alpha']:+6.2f} | {row['dla']:+8.3f} | {row['p_good_pct']:6.1f}% | {t3}")
    print("  Top 5 boosting heads:")
    for h in res["top_boosters"]:
        att_s = ", ".join(f"p{i}({t!r}):{w:.2f}" for i, t, w in h["top_attn"])
        g_s = f"sg={h['sg']:.2f}" if h["sg"] is not None else ""
        if h["sp"] is not None:
            g_s += f" sp={h['sp']:.2f}"
        print(f"    {h['head']:6s}: {h['dla']:+7.3f} ({g_s.strip()}) | attn=[{att_s}]")
    print("  Top 5 inhibiting heads:")
    for h in res["top_inhibitors"]:
        att_s = ", ".join(f"p{i}({t!r}):{w:.2f}" for i, t, w in h["top_attn"])
        g_s = f"sg={h['sg']:.2f}" if h["sg"] is not None else ""
        if h["sp"] is not None:
            g_s += f" sp={h['sp']:.2f}"
        print(f"    {h['head']:6s}: {h['dla']:+7.3f} ({g_s.strip()}) | attn=[{att_s}]")


def main():
    ap = argparse.ArgumentParser(description="Canonical Papote mechanistic interpretability suite.")
    ap.add_argument("--ckpt", required=True, help="Papote checkpoint path (.pth or _bf16.pt)")
    ap.add_argument("--bpe", default=None, help="Optional BPE path override")
    ap.add_argument("--ev512", default=str(DEFAULT_EV512), help="Path to eval512_balanced.pt")
    ap.add_argument(
        "--analysis",
        nargs="+",
        choices=["all", "gates", "rope", "norms", "dla"],
        default=["all"],
    )
    ap.add_argument("--max-chunks", type=int, default=16, help="Chunks used for rope/norms")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--prompt", default=DEFAULT_DLA_PROMPT, help="Prompt for DLA")
    ap.add_argument("--target-good", default=DEFAULT_DLA_GOOD, help="Preferred next token text for DLA")
    ap.add_argument("--target-bad", default=DEFAULT_DLA_BAD, help="Contrasting token text for DLA (or 'none')")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, bpe = load_checkpoint(args.ckpt, bpe_path=args.bpe, device=device)

    wanted = {"gates", "rope", "norms", "dla"} if "all" in args.analysis else set(args.analysis)
    out: dict = {"ckpt": str(args.ckpt), "device": str(device)}

    chunks = None
    if wanted & {"rope", "norms"}:
        ev512, _ = load_eval_sets(ev512_path=Path(args.ev512))
        clean_parts = [ev512[s] for s in sorted(ev512.keys()) if s != "epub_fantasy"]
        chunks = torch.cat(clean_parts, dim=0)

    if "gates" in wanted:
        out["gates"] = analyze_gates(model)
        _print_gates(out["gates"])

    if "rope" in wanted:
        assert chunks is not None
        out["rope"] = analyze_rope_phantom(
            model, chunks, bpe, device, max_chunks=args.max_chunks, batch_size=args.batch_size
        )
        _print_rope(out["rope"])

    if "norms" in wanted:
        assert chunks is not None
        out["norms"] = analyze_norms_and_positions(
            model, chunks, bpe, device, max_chunks=args.max_chunks, batch_size=max(args.batch_size, 8)
        )
        _print_norms(out["norms"])

    if "dla" in wanted:
        bad = None if str(args.target_bad).lower() == "none" else args.target_bad
        out["dla"] = analyze_dla(model, bpe, args.prompt, args.target_good, bad, device=device)
        _print_dla(out["dla"])

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {p}")


if __name__ == "__main__":
    main()
