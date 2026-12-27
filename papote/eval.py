"""Canonical French BPB, calibration, difficulty-band, and bootstrap evaluation CLI.

Evaluates any Papote checkpoint (``.pth`` or compact ``_bf16.pt``) or HuggingFace causal LM
on the locked balanced French evaluation sets (``benchmarks/assets/eval512_balanced.pt`` and
``eval2048_balanced.pt``), reporting:

  - Exact tokenizer-invariant UTF-8 bits-per-byte (``clean3``, ``unique2``, ``all4``, per-source)
  - Calibration audit (``ent_bpb``, ``gap = bpb - ent_bpb``, optimal temperature ``T*``, ``logit_std``)
  - Difficulty-band breakdown (``easy <=0.95``, ``fluency 0.95-1.05``, ``zpd 1.05-1.20``, ``hard >1.20``)
  - 5,000-resample 95% paired bootstrap CIs against ``--ref`` (or the first checkpoint)
  - Side-by-side comparison against canonical Papote & Qwen/SmolLM2 reference scores

Examples:
  # Evaluate a single checkpoint against canonical Santa + Qwen references
  uv run python -m papote.eval --ckpt generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt

  # Compare two checkpoints with 95% paired bootstrap CIs
  uv run python -m papote.eval \\
      --ckpt generated/santa_m/ckpts/santa_m_wide_1214m_final_bf16.pt \\
             generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt \\
      --json-out eval_comparison.json

  # Evaluate a local or hub HuggingFace model apples-to-apples in UTF-8 BPB
  uv run python -m papote.eval --hf-model Qwen/Qwen3.5-0.8B-Base
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from papote.bpe import BPE
from papote.model import load_checkpoint
from papote.paths import resolve_asset

ASSETS_DIR = Path("benchmarks/assets")
DEFAULT_BPE = ASSETS_DIR / "general_16k_bpe.json"
DEFAULT_EV512 = ASSETS_DIR / "eval512_balanced.pt"
DEFAULT_EV2048 = ASSETS_DIR / "eval2048_balanced.pt"
DEFAULT_REFS = Path("benchmarks/reference_scores.json")

DEFAULT_TEMPS = (0.85, 0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10, 1.15, 1.20, 1.25)


def load_reference_scores(path: Path = DEFAULT_REFS) -> list[dict]:
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("models", [])


def load_eval_split(split: str = "ev512", path: Path | None = None) -> dict[str, torch.Tensor]:
    """Load a single balanced eval split (``ev512`` or ``ev2048``) safely."""
    key = "ev2048" if split == "ev2048" else "ev512"
    target = Path(path) if path is not None else resolve_asset(key)
    if target is None or not target.is_file():
        fname = "eval2048_balanced.pt" if key == "ev2048" else "eval512_balanced.pt"
        raise FileNotFoundError(
            f"Eval asset '{fname}' is not installed. Upload it in the Weights & Assets Manager "
            f"or place it under benchmarks/assets/{fname}."
        )
    try:
        return torch.load(target, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(target, map_location="cpu", weights_only=False)


def load_eval_sets(
    ev512_path: Path | None = None,
    ev2048_path: Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    ev512 = load_eval_split("ev512", ev512_path)
    ev2048 = load_eval_split("ev2048", ev2048_path)
    return ev512, ev2048


def _flatten_eval_dict(ev_data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, list[str]]:
    chunks_list, srcs = [], []
    for src in sorted(ev_data.keys()):
        t = ev_data[src]
        chunks_list.append(t)
        srcs.extend([src] * len(t))
    return torch.cat(chunks_list, dim=0), srcs


def _aggregate_metrics(
    chunk_nats: np.ndarray,
    chunk_ent: np.ndarray,
    chunk_bytes: np.ndarray,
    srcs: list[str],
) -> dict:
    ln2 = math.log(2.0)

    def agg(indices: np.ndarray) -> dict:
        nb = float(chunk_bytes[indices].sum())
        bpb = float(chunk_nats[indices].sum() / max(nb, 1.0) / ln2)
        ebpb = float(chunk_ent[indices].sum() / max(nb, 1.0) / ln2)
        return {"bpb": round(bpb, 5), "ent_bpb": round(ebpb, 5), "gap_m": round((bpb - ebpb) * 1000.0, 2)}

    idx_all = np.arange(len(srcs))
    idx_c3 = np.array([i for i, s in enumerate(srcs) if s != "epub_fantasy"])
    idx_u2 = np.array([i for i, s in enumerate(srcs) if s in ("epub_classics", "raw_x")])
    per_src = {s: agg(np.array([i for i, x in enumerate(srcs) if x == s])) for s in sorted(set(srcs))}
    return {
        "all4": agg(idx_all),
        "clean3": agg(idx_c3),
        "unique2": agg(idx_u2),
        "per_src": per_src,
    }


def paired_bootstrap_mbpb(
    nats_a: list[float] | np.ndarray,
    nats_b: list[float] | np.ndarray,
    bytes_arr: list[float] | np.ndarray,
    indices: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(delta_mbpb, ci_lo, ci_hi)`` for ``A - B`` (negative = A better than B)."""
    rng = np.random.default_rng(seed)
    na = np.asarray(nats_a, dtype=np.float64)[indices]
    nb = np.asarray(nats_b, dtype=np.float64)[indices]
    by = np.asarray(bytes_arr, dtype=np.float64)[indices]
    ln2 = math.log(2.0)
    pt = float((na.sum() - nb.sum()) / max(by.sum(), 1.0) / ln2 * 1000.0)
    idx = rng.integers(0, len(na), size=(n_boot, len(na)))
    diffs = (na[idx].sum(axis=1) - nb[idx].sum(axis=1)) / by[idx].sum(axis=1) / ln2 * 1000.0
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return pt, float(lo), float(hi)


@torch.no_grad()
def eval_papote_calibration(
    model: torch.nn.Module,
    ev_data: dict[str, torch.Tensor],
    bpe: BPE,
    device: torch.device,
    *,
    batch_size: int = 8,
    temps: tuple[float, ...] = DEFAULT_TEMPS,
) -> dict:
    """Evaluate exact UTF-8 BPB, predictive entropy, logit stats, and optimal temperature ``T*``."""
    model.eval()
    pad_id = bpe.token_to_id("<|NUL|>")
    bl = torch.tensor(bpe.token_byte_lengths(), dtype=torch.float32, device=device)
    chunks, srcs = _flatten_eval_dict(ev_data)
    n = len(chunks)

    chunk_nats = np.zeros(n, dtype=np.float64)
    chunk_ent = np.zeros(n, dtype=np.float64)
    chunk_bytes = np.zeros(n, dtype=np.float64)
    temp_nats_c3 = {t: 0.0 for t in temps}
    clean3_bytes = 0.0
    logit_std_sum = 0.0
    max_logit_sum = 0.0
    tok_count = 0

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        bt = chunks[s0:s1].long().to(device)
        x, y = bt[:, :-1], bt[:, 1:]
        mask = y.ne(pad_id) if pad_id is not None else torch.ones_like(y, dtype=torch.bool)
        with amp_ctx:
            logits = model(x).float()

        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        ent = -(p * log_p).sum(dim=-1)
        nll = F.nll_loss(log_p.reshape(-1, log_p.size(-1)), y.reshape(-1), reduction="none").view_as(y)
        yb = bl[y]
        m_f = mask.float()

        chunk_nats[s0:s1] = (nll * m_f).sum(dim=1).cpu().numpy()
        chunk_ent[s0:s1] = (ent * m_f).sum(dim=1).cpu().numpy()
        chunk_bytes[s0:s1] = (yb * m_f).sum(dim=1).cpu().numpy()

        logit_std_sum += float((logits.std(dim=-1) * m_f).sum().item())
        max_logit_sum += float(((logits.max(dim=-1).values - logits.mean(dim=-1)) * m_f).sum().item())
        tok_count += int(mask.sum().item())

        is_c3 = torch.tensor([srcs[i] != "epub_fantasy" for i in range(s0, s1)], device=device)
        if is_c3.any():
            lg_c3, y_c3, m_c3 = logits[is_c3], y[is_c3], m_f[is_c3]
            clean3_bytes += float((yb[is_c3] * m_c3).sum().item())
            for t in temps:
                lp_t = F.log_softmax(lg_c3 / t, dim=-1)
                nll_t = F.nll_loss(lp_t.reshape(-1, lp_t.size(-1)), y_c3.reshape(-1), reduction="none").view_as(y_c3)
                temp_nats_c3[t] += float((nll_t * m_c3).sum().item())

    agg = _aggregate_metrics(chunk_nats, chunk_ent, chunk_bytes, srcs)
    ln2 = math.log(2.0)
    t_curve = {str(t): round(float(temp_nats_c3[t] / max(clean3_bytes, 1.0) / ln2), 5) for t in temps}
    best_t_str, best_bpb = min(t_curve.items(), key=lambda kv: kv[1])
    return {
        **agg,
        "bytes_per_tok": round(float(chunk_bytes.sum() / max(1, tok_count)), 3),
        "logit_std": round(logit_std_sum / max(1, tok_count), 3),
        "logit_max_centered": round(max_logit_sum / max(1, tok_count), 3),
        "best_T_clean3": float(best_t_str),
        "best_bpb_at_T": best_bpb,
        "T_gain_mbpb": round((agg["clean3"]["bpb"] - best_bpb) * 1000.0, 2),
        "chunk_nats": chunk_nats.tolist(),
        "chunk_ent": chunk_ent.tolist(),
        "chunk_bytes": chunk_bytes.tolist(),
        "srcs": srcs,
    }


def decode_eval_chunks(ev_data: dict[str, torch.Tensor], bpe: BPE) -> tuple[list[str], list[str]]:
    special_ids = {
        bpe.token_to_id(s) for s in ("<|NUL|>", "<|SOH|>", "<|EOT|>") if bpe.token_to_id(s) is not None
    }
    texts, srcs = [], []
    for src in sorted(ev_data.keys()):
        for row in ev_data[src].tolist():
            clean_ids = [int(x) for x in row if int(x) not in special_ids]
            texts.append(bpe.decode_text(clean_ids))
            srcs.append(src)
    return texts, srcs


@torch.no_grad()
def eval_hf_bpb(
    model: torch.nn.Module,
    tok,
    ev_data: dict[str, torch.Tensor],
    bpe: BPE,
    device: torch.device,
) -> dict:
    """Evaluate any HuggingFace causal LM in exact tokenizer-invariant UTF-8 BPB."""
    texts, srcs = decode_eval_chunks(ev_data, bpe)
    n = len(texts)
    chunk_nats = np.zeros(n, dtype=np.float64)
    chunk_ent = np.zeros(n, dtype=np.float64)
    chunk_bytes = np.zeros(n, dtype=np.float64)
    chunk_toks = np.zeros(n, dtype=np.float64)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    for i, text in enumerate(texts):
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            continue
        first_bytes = len(tok.decode([ids[0]], skip_special_tokens=False).encode("utf-8"))
        scored_bytes = max(1, len(text.encode("utf-8")) - first_bytes)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with amp_ctx:
            logits = model(input_ids=inp).logits[0, :-1, :].float()
        targets = inp[0, 1:]
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        chunk_nats[i] = float(F.nll_loss(log_p, targets, reduction="none").sum().item())
        chunk_ent[i] = float((-(p * log_p).sum(dim=-1)).sum().item())
        chunk_bytes[i] = float(scored_bytes)
        chunk_toks[i] = float(len(ids) - 1)

    agg = _aggregate_metrics(chunk_nats, chunk_ent, chunk_bytes, srcs)
    return {
        **agg,
        "bytes_per_tok": round(float(chunk_bytes.sum() / max(1.0, chunk_toks.sum())), 3),
        "chunk_nats": chunk_nats.tolist(),
        "chunk_ent": chunk_ent.tolist(),
        "chunk_bytes": chunk_bytes.tolist(),
        "srcs": srcs,
    }


def difficulty_band_breakdown(res_map: dict[str, dict], ref_name: str) -> dict:
    """Partition clean3 chunks by ``ref_name``'s per-chunk BPB into 4 fixed difficulty bands."""
    ref = res_map[ref_name]
    ln2 = math.log(2.0)
    ref_bpb = np.asarray(ref["chunk_nats"]) / np.asarray(ref["chunk_bytes"]) / ln2
    c3 = np.array([s != "epub_fantasy" for s in ref["srcs"]])
    bands = {
        "easy_le_0.95": np.where(c3 & (ref_bpb <= 0.95))[0],
        "fluency_0.95_1.05": np.where(c3 & (ref_bpb > 0.95) & (ref_bpb <= 1.05))[0],
        "zpd_1.05_1.20": np.where(c3 & (ref_bpb > 1.05) & (ref_bpb <= 1.20))[0],
        "hard_gt_1.20": np.where(c3 & (ref_bpb > 1.20))[0],
    }
    out = {}
    for bname, idx in bands.items():
        if len(idx) == 0:
            continue
        out[bname] = {"n": int(len(idx)), "models": {}}
        for mname, r in res_map.items():
            na = np.asarray(r["chunk_nats"])[idx]
            ea = np.asarray(r["chunk_ent"])[idx]
            by = np.asarray(r["chunk_bytes"])[idx]
            bpb = float(na.sum() / by.sum() / ln2)
            ebpb = float(ea.sum() / by.sum() / ln2)
            pt, lo, hi = paired_bootstrap_mbpb(r["chunk_nats"], ref["chunk_nats"], ref["chunk_bytes"], idx)
            out[bname]["models"][mname] = {
                "bpb": round(bpb, 5),
                "ent_bpb": round(ebpb, 5),
                "gap_m": round((bpb - ebpb) * 1000.0, 2),
                "delta_vs_ref_m": round(pt, 2),
                "ci95": [round(lo, 2), round(hi, 2)],
            }
    return out


def _load_hf_model(repo_or_path: str, device: torch.device):
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(repo_or_path)
    archs = getattr(cfg, "architectures", None) or []
    cls = getattr(transformers, archs[0], AutoModelForCausalLM) if archs else AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(repo_or_path)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = cls.from_pretrained(repo_or_path, dtype=dtype).to(device).eval()
    return model, tok


def print_reference_table(refs: list[dict]):
    if not refs:
        return
    print("\n=== CANONICAL REFERENCE LEADERBOARD (benchmarks/reference_scores.json) ===")
    print(f"{'Model':34s} | {'Params':>7s} | {'ev512 c3':>8s} | {'EV2048 c3':>9s} | {'EV2048 u2':>9s} | {'gap':>6s} | {'Pairs':>6s} | {'Soul':>6s}")
    print("-" * 105)
    for r in refs:
        pm = f"{r['params_tot_m']:.0f}M"
        print(
            f"{r['name']:34s} | {pm:>7s} | {r['ev512_clean3']:8.5f} | {r['ev2048_clean3']:9.5f} | "
            f"{r['ev2048_unique2']:9.5f} | {r['ev2048_gap_m']:+5.1f}m | {r.get('pairs_all', '-'):>6s} | {r.get('pairs_soul', '-'):>6s}"
        )


def main():
    ap = argparse.ArgumentParser(description="Canonical Papote French BPB, calibration & bootstrap evaluator.")
    ap.add_argument("--ckpt", nargs="*", default=[], help="Papote checkpoint path(s) (.pth or _bf16.pt)")
    ap.add_argument("--hf-model", nargs="*", default=[], help="Optional HuggingFace model repo/path(s)")
    ap.add_argument("--bpe", default=str(DEFAULT_BPE), help="Canonical 16k BPE path for decoding eval sets")
    ap.add_argument("--ev512", default=str(DEFAULT_EV512), help="Path to eval512_balanced.pt")
    ap.add_argument("--ev2048", default=str(DEFAULT_EV2048), help="Path to eval2048_balanced.pt")
    ap.add_argument("--eval-set", choices=["ev2048", "ev512", "both"], default="both")
    ap.add_argument("--ref", default=None, help="Reference model label for paired bootstrap CIs (defaults to first)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-refs", action="store_true", help="Do not print canonical reference leaderboard")
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    if not args.ckpt and not args.hf_model:
        print_reference_table(load_reference_scores())
        return

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bpe = BPE.load(args.bpe)
    ev512, ev2048 = load_eval_sets(Path(args.ev512), Path(args.ev2048))
    splits = [("ev512", ev512), ("ev2048", ev2048)] if args.eval_set == "both" else (
        [("ev512", ev512)] if args.eval_set == "ev512" else [("ev2048", ev2048)]
    )

    all_out: dict[str, dict] = {k: {} for k, _ in splits}

    for cpath in args.ckpt:
        name = Path(cpath).stem
        model, ckpt_bpe = load_checkpoint(cpath, bpe_path=None, device=device)
        for sname, sdata in splits:
            res = eval_papote_calibration(model, sdata, ckpt_bpe, device, batch_size=args.batch_size)
            all_out[sname][name] = res
            ps = " ".join(f"{k[:6]}={v['bpb']:.4f}" for k, v in res["per_src"].items())
            print(
                f"[{sname:6s}] {name:34s} | c3={res['clean3']['bpb']:.5f} u2={res['unique2']['bpb']:.5f} "
                f"all4={res['all4']['bpb']:.5f} | gap={res['clean3']['gap_m']:+5.1f}m T*={res['best_T_clean3']:.2f} "
                f"l_std={res['logit_std']:.2f} | {ps}",
                flush=True,
            )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for repo in args.hf_model:
        name = Path(repo).name
        model, tok = _load_hf_model(repo, device)
        for sname, sdata in splits:
            res = eval_hf_bpb(model, tok, sdata, bpe, device)
            all_out[sname][name] = res
            ps = " ".join(f"{k[:6]}={v['bpb']:.4f}" for k, v in res["per_src"].items())
            print(
                f"[{sname:6s}] {name:34s} | c3={res['clean3']['bpb']:.5f} u2={res['unique2']['bpb']:.5f} "
                f"all4={res['all4']['bpb']:.5f} | gap={res['clean3']['gap_m']:+5.1f}m b/tok={res['bytes_per_tok']:.2f} | {ps}",
                flush=True,
            )
        del model, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Paired bootstrap summary when 2+ models evaluated on EV2048 (or ev512)
    primary = "ev2048" if "ev2048" in all_out else "ev512"
    names = list(all_out[primary].keys())
    if len(names) >= 2:
        ref_name = args.ref if args.ref in all_out[primary] else names[0]
        ref = all_out[primary][ref_name]
        srcs = np.array(ref["srcs"])
        print(f"\n=== {primary.upper()} 95% PAIRED BOOTSTRAP CIs vs {ref_name} ===")
        for nm in names:
            if nm == ref_name:
                continue
            r = all_out[primary][nm]
            parts = []
            for lbl, idx in [
                ("clean3", np.where(srcs != "epub_fantasy")[0]),
                ("unique2", np.where(np.isin(srcs, ["epub_classics", "raw_x"]))[0]),
                ("all4", np.arange(len(srcs))),
            ]:
                pt, lo, hi = paired_bootstrap_mbpb(r["chunk_nats"], ref["chunk_nats"], ref["chunk_bytes"], idx)
                sig = "*" if (hi < 0 or lo > 0) else "n.s."
                parts.append(f"{lbl}: {pt:+.2f}m [{lo:+.2f}, {hi:+.2f}] ({sig})")
            print(f"  {nm}: " + " | ".join(parts))
        all_out["bands"] = difficulty_band_breakdown(all_out[primary], ref_name)

    if not args.no_refs:
        print_reference_table(load_reference_scores())

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
        print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
