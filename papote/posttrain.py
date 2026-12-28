"""Canonical Papote ChatML + ``--think`` SFT and ``<|ETX|>``-safe DPO post-training.

Implements the corpus-agnostic post-training primitives of the canonical pipeline:
    ``WSD -> (realchat + bind) -> soup -> ChatML + --think SFT -> <|ETX|>-safe DPO -> post``

Every JSONL record for SFT has ``{"messages": [...]}`` (supporting either
``{"role": ..., "content": ...}`` dicts or ``[role, content]`` pairs).
Every JSONL record for DPO has ``{"prompt_messages": [...], "chosen": "...", "rejected": "..."}``
(or ``{"chosen_messages": [...], "rejected_messages": [...]}``).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from papote.bpe import BPE
from papote.chatml import (
    encode_chatml_for_training,
    get_chatml_token_ids,
    init_chatml_special_tokens,
)
from papote.model import extract_model_config, load_checkpoint
from papote.train import atomic_torch_save


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _maybe_init_virgin_chatml_tokens(model: torch.nn.Module, bpe: BPE) -> bool:
    """Warm-initialize ``<|STX|>``/``<|ETX|>`` if their embedding rows are still near-zero."""
    tids = get_chatml_token_ids(bpe)
    emb = model.token_embedding.token_embedding.weight
    eot_norm = float(emb[tids["eot"]].detach().float().norm().item())
    stx_norm = float(emb[tids["stx"]].detach().float().norm().item())
    etx_norm = float(emb[tids["etx"]].detach().float().norm().item())
    if eot_norm > 1e-4 and (stx_norm < 0.25 * eot_norm or etx_norm < 0.25 * eot_norm):
        init_chatml_special_tokens(model, bpe)
        return True
    return False


def _save_post_checkpoint(
    model: torch.nn.Module,
    bpe: BPE,
    out_path: str | Path,
    *,
    model_spec: str | None = None,
    bf16: bool = True,
    extra: dict[str, Any] | None = None,
) -> Path:
    cfg = extract_model_config(model)
    sd = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point():
            sd[k] = t.float() if (not bf16 or k.endswith(".inv_freq")) else t.to(torch.bfloat16)
        else:
            sd[k] = t
    payload: dict[str, Any] = {
        "model_spec": model_spec,
        "cfg": cfg,
        "k_norm": bool(getattr(model, "k_norm", False)),
        "vocab_size": bpe.vocab_size(),
        "context_size": int(model.context_size.item()) if hasattr(model, "context_size") else 512,
        "bpe": bpe.state_dict(),
        "state_dict": sd,
    }
    if extra:
        payload.update(extra)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(payload, out)
    return out


def _pad_and_collate(
    encoded: list[tuple[list[int], list[float]]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(ids) - 1 for ids, _ in encoded)
    bsz = len(encoded)
    x = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    y = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    w = torch.zeros((bsz, max_t), dtype=torch.float32)
    for i, (ids, wts) in enumerate(encoded):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1], dtype=torch.long)
        y[i, :n] = torch.tensor(ids[1:], dtype=torch.long)
        w[i, :n] = torch.tensor(wts[:n], dtype=torch.float32)
    return x, y, w


def train_chatml_sft(
    base_ckpt: str | Path,
    jsonl_paths: list[str | Path],
    output_path: str | Path,
    *,
    steps: int = 800,
    batch_size: int = 8,
    max_len: int | None = None,
    lr: float = 1.5e-4,
    min_lr_ratio: float = 0.1,
    weight_decay: float = 0.05,
    thought_weight: float = 1.0,
    user_weight: float = 0.0,
    z_loss: float = 1e-4,
    clip_grad: float = 1.0,
    seed: int = 2026,
    device: str | torch.device | None = None,
    bf16_save: bool = True,
) -> dict[str, Any]:
    """Canonical ChatML + ``--think`` SFT (trains BOTH ``thought`` and ``assistant`` turns)."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, bpe = load_checkpoint(base_ckpt, device=dev)
    if bpe is None:
        raise ValueError(f"Checkpoint {base_ckpt} has no embedded BPE")
    init_special = _maybe_init_virgin_chatml_tokens(model, bpe)

    eff_max_len = int(max_len or int(model.context_size.item()))
    rows: list[dict[str, Any]] = []
    for p in jsonl_paths:
        rows.extend(load_jsonl(p))

    encoded: list[tuple[list[int], list[float]]] = []
    for r in rows:
        msgs = r.get("messages")
        if not msgs:
            continue
        ids, wts = encode_chatml_for_training(
            bpe,
            msgs,
            max_len=eff_max_len,
            user_weight=user_weight,
            thought_weight=thought_weight,
        )
        if ids and sum(wts) > 0.0:
            encoded.append((ids, wts))
    if not encoded:
        raise ValueError("No valid training examples with non-zero loss weight found in jsonl_paths")

    pad_id = get_chatml_token_ids(bpe)["eot"]
    rng = random.Random(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)

    losses: list[float] = []
    use_amp = dev.type == "cuda"
    for step in range(1, int(steps) + 1):
        frac = (step - 1) / max(1, int(steps) - 1) if steps > 1 else 1.0
        lr_mul = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_mul

        batch = [encoded[rng.randrange(len(encoded))] for _ in range(batch_size)]
        x, y, w = _pad_and_collate(batch, pad_id)
        x, y, w = x.to(dev), y.to(dev), w.to(dev)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            tok_loss = model(x, output_ids=y, z_loss=z_loss).float()
            loss = (tok_loss * w).sum() / w.sum().clamp_min(1.0)
        loss.backward()
        if clip_grad > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        opt.step()
        losses.append(float(loss.item()))

    out = _save_post_checkpoint(
        model,
        bpe,
        output_path,
        bf16=bf16_save,
        extra={
            "post_stage": "chat_think_sft",
            "parent_ckpt": str(base_ckpt),
            "thought_weight": float(thought_weight),
            "init_chatml_special": init_special,
        },
    )
    return {
        "output": str(out),
        "n_examples": len(encoded),
        "steps": int(steps),
        "start_loss": round(losses[0], 4),
        "end_loss": round(losses[-1], 4),
        "init_chatml_special": init_special,
    }


def _sequence_mean_logprob(
    model: torch.nn.Module,
    ids: list[int],
    wts: list[float],
    device: torch.device,
    *,
    use_amp: bool,
) -> torch.Tensor:
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    w = torch.tensor([wts[: len(ids) - 1]], dtype=torch.float32, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        nll = model(x, output_ids=y).float()
    return -(nll * w).sum() / w.sum().clamp_min(1.0)


def train_chatml_dpo(
    sft_ckpt: str | Path,
    pairs_jsonl: str | Path,
    output_path: str | Path,
    *,
    steps: int = 200,
    lr: float = 2e-5,
    beta: float = 0.1,
    sft_anchor: float = 0.1,
    soup_alpha: float = 0.5,
    thought_weight: float = 1.0,
    max_len: int | None = None,
    clip_grad: float = 1.0,
    seed: int = 2026,
    device: str | torch.device | None = None,
    bf16_save: bool = True,
) -> dict[str, Any]:
    """Canonical ``<|ETX|>``-safe length-normalized DPO with optional ``soup_alpha`` merge."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, bpe = load_checkpoint(sft_ckpt, device=dev)
    ref, _ = load_checkpoint(sft_ckpt, device=dev)
    if bpe is None:
        raise ValueError(f"Checkpoint {sft_ckpt} has no embedded BPE")
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    eff_max_len = int(max_len or int(policy.context_size.item()))
    raw_pairs = load_jsonl(pairs_jsonl)
    encoded_pairs: list[tuple[tuple[list[int], list[float]], tuple[list[int], list[float]]]] = []
    for row in raw_pairs:
        if "chosen_messages" in row and "rejected_messages" in row:
            c_msgs = row["chosen_messages"]
            r_msgs = row["rejected_messages"]
        else:
            prompt = list(row["prompt_messages"])
            c_msgs = prompt + [("assistant", row["chosen"])]
            r_msgs = prompt + [("assistant", row["rejected"])]
        c_enc = encode_chatml_for_training(bpe, c_msgs, max_len=eff_max_len, thought_weight=thought_weight)
        r_enc = encode_chatml_for_training(bpe, r_msgs, max_len=eff_max_len, thought_weight=thought_weight)
        if c_enc[0] and r_enc[0] and sum(c_enc[1]) > 0 and sum(r_enc[1]) > 0:
            encoded_pairs.append((c_enc, r_enc))
    if not encoded_pairs:
        raise ValueError(f"No valid DPO pairs found in {pairs_jsonl}")

    rng = random.Random(seed)
    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    use_amp = dev.type == "cuda"

    losses: list[float] = []
    for _step in range(1, int(steps) + 1):
        (c_ids, c_w), (r_ids, r_w) = encoded_pairs[rng.randrange(len(encoded_pairs))]
        opt.zero_grad(set_to_none=True)
        pi_c = _sequence_mean_logprob(policy, c_ids, c_w, dev, use_amp=use_amp)
        pi_r = _sequence_mean_logprob(policy, r_ids, r_w, dev, use_amp=use_amp)
        with torch.no_grad():
            ref_c = _sequence_mean_logprob(ref, c_ids, c_w, dev, use_amp=use_amp)
            ref_r = _sequence_mean_logprob(ref, r_ids, r_w, dev, use_amp=use_amp)
        margin = (pi_c - ref_c) - (pi_r - ref_r)
        loss = -F.logsigmoid(float(beta) * margin) + float(sft_anchor) * (-pi_c)
        loss.backward()
        if clip_grad > 0.0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), clip_grad)
        opt.step()
        losses.append(float(loss.item()))

    if 0.0 < float(soup_alpha) < 1.0:
        with torch.no_grad():
            for (k, p_pol), (_, p_ref) in zip(policy.named_parameters(), ref.named_parameters()):
                p_pol.lerp_(p_ref, 1.0 - float(soup_alpha))

    out = _save_post_checkpoint(
        policy,
        bpe,
        output_path,
        bf16=bf16_save,
        extra={
            "post_stage": "chat_think_dpo",
            "parent_ckpt": str(sft_ckpt),
            "dpo_beta": float(beta),
            "soup_alpha": float(soup_alpha),
        },
    )
    return {
        "output": str(out),
        "n_pairs": len(encoded_pairs),
        "steps": int(steps),
        "start_loss": round(losses[0], 4),
        "end_loss": round(losses[-1], 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Canonical Papote ChatML + --think SFT and DPO CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("sft", help="ChatML + --think SFT (trains both thought and assistant turns)")
    ps.add_argument("--base", required=True, help="Input WSD or soup checkpoint")
    ps.add_argument("--data", nargs="+", required=True, help="One or more ChatML JSONL files")
    ps.add_argument("-o", "--out", required=True, help="Output SFT checkpoint")
    ps.add_argument("--steps", type=int, default=800)
    ps.add_argument("--batch-size", type=int, default=8)
    ps.add_argument("--max-len", type=int, default=None)
    ps.add_argument("--lr", type=float, default=1.5e-4)
    ps.add_argument("--thought-weight", type=float, default=1.0)
    ps.add_argument("--user-weight", type=float, default=0.0)
    ps.add_argument("--z-loss", type=float, default=1e-4)
    ps.add_argument("--seed", type=int, default=2026)

    pd = sub.add_parser("dpo", help="<|ETX|>-safe length-normalized DPO + optional soup50 merge")
    pd.add_argument("--sft", required=True, help="Input SFT checkpoint")
    pd.add_argument("--pairs", required=True, help="Preference pairs JSONL")
    pd.add_argument("-o", "--out", required=True, help="Output DPO checkpoint")
    pd.add_argument("--steps", type=int, default=200)
    pd.add_argument("--lr", type=float, default=2e-5)
    pd.add_argument("--beta", type=float, default=0.1)
    pd.add_argument("--sft-anchor", type=float, default=0.1)
    pd.add_argument("--soup-alpha", type=float, default=0.5)
    pd.add_argument("--thought-weight", type=float, default=1.0)
    pd.add_argument("--max-len", type=int, default=None)
    pd.add_argument("--seed", type=int, default=2026)

    args = ap.parse_args()
    if args.cmd == "sft":
        res = train_chatml_sft(
            args.base,
            args.data,
            args.out,
            steps=args.steps,
            batch_size=args.batch_size,
            max_len=args.max_len,
            lr=args.lr,
            thought_weight=args.thought_weight,
            user_weight=args.user_weight,
            z_loss=args.z_loss,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "dpo":
        res = train_chatml_dpo(
            args.sft,
            args.pairs,
            args.out,
            steps=args.steps,
            lr=args.lr,
            beta=args.beta,
            sft_anchor=args.sft_anchor,
            soup_alpha=args.soup_alpha,
            thought_weight=args.thought_weight,
            max_len=args.max_len,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
