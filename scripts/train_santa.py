"""Canonical Santa WSD + SWA -> Replay-Safe h2e-bpb v2 Trainer.

Trains any registered Papote spec (default ``santa-m-wide``) on a pre-tokenized
``uint16`` shard (built by ``scripts/build_fr_shard.py``) with Muon+AdamW width-scaled
LRs, ``torch.compile`` + Flash/cuDNN BF16 SDPA, periodic locked ``ev512``/``EV2048``
evaluation, atomic rolling resumption, and the verified two-stage SWA + replay-safe
``h2e-bpb v2`` + ``endSWA4`` decay recipe.

Modes:
  - ``lr_probe``   : 3-point LR sweep on the tail of the shard (leaves offset=0 untouched).
  - ``train``      : Full WSD run (warmup -> stable -> cosine decay) with permanent WS
                     checkpoint + rolling resumable checkpoints (``--resume``).
  - ``swa_h2e_v2`` : Starts from a WS SWA checkpoint + ``v_only`` second moments at a low
                     thermal-equilibrium start LR (default ``0.16x -> 0.05x`` peak),
                     running Phase 1 HARD ``[1.00, 1.35]`` BPB -> Phase 2 ``27/32`` Fluency
                     ``[0.88, 1.08]`` + ``5/32`` ZPD Replay ``(1.08, 1.35]`` + ``endSWA4``.

Examples:
  # 1. Fast LR probe on a new Santa spec
  uv run python scripts/train_santa.py --mode lr_probe --model santa-s-wide

  # 2. Full WSD training (resumable after interruptions)
  uv run python scripts/train_santa.py --mode train --model santa-m-wide --lr-scale 0.85 --resume

  # 3. Replay-safe h2e v2 decay from a saved WS SWA checkpoint
  uv run python scripts/train_santa.py --mode swa_h2e_v2 --model santa-m-wide \\
      --swa-ckpt generated/santa_m/ckpts/santa_m_wide_swa10_ws_bf16.pt \\
      --ws-opt-ckpt generated/santa_m/ckpts/santa_m_wide_ws_971m_full.pt
"""

from __future__ import annotations

import argparse
from collections import deque
import gc
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from papote.bpe import BPE
from papote.eval import DEFAULT_BPE, DEFAULT_EV512, DEFAULT_EV2048, load_eval_sets
from papote.model import Transformer, list_models, make_transformer
from papote.swa import zero_first_moments
from papote.train import (
    WarmupStableDecay,
    build_optimizer,
    default_lr_for_width,
    default_muon_lr_for_width,
)

torch.set_float32_matmul_precision("high")

LN2 = math.log(2.0)

# Replay-safe domain-balanced h2e v2 bands (calibrated on santa-m-wide)
HARD_BPB = (1.00, 1.35)
FLUENCY_BPB = (0.88, 1.08)
REPLAY_BPB = (1.08, 1.35)


def count_params_and_flops(model: Transformer, ctx: int = 512) -> dict:
    """Return exact backbone/total parameter counts and analytic training FLOPs/token (6N + attn)."""
    tot_p = sum(p.numel() for p in model.parameters())
    emb_p = model.token_embedding.token_embedding.weight.numel() + model.token_embedding.unembed.weight.numel()
    if model.token_embedding.unembed.bias is not None:
        emb_p += model.token_embedding.unembed.bias.numel()
    bb_p = tot_p - emb_p
    attn_flops = sum(
        6.0 * blk.sa.num_heads * (blk.sa.head_size + blk.sa.v_head_size) * ctx
        for blk in model.transformer_blocks
    )
    return {
        "bb_params": int(bb_p),
        "tot_params": int(tot_p),
        "flops_per_tok_bb": float(6.0 * bb_p + attn_flops),
        "flops_per_tok_tot": float(6.0 * tot_p + attn_flops),
    }


def build_scaled_optimizer(model: Transformer, lr_scale: float = 1.0, weight_decay: float = 0.1):
    d = model.token_embedding.hidden_size
    eff_lr = default_lr_for_width(d) * lr_scale
    eff_muon_lr = default_muon_lr_for_width(d) * lr_scale
    eff_embed_lr = (0.3 / math.sqrt(d)) * lr_scale
    return build_optimizer(
        model,
        lr=eff_lr,
        muon_lr=eff_muon_lr,
        embed_lr=eff_embed_lr,
        optimizer_name="muon",
        weight_decay=weight_decay,
        use_cuda=torch.cuda.is_available(),
    )


def atomic_torch_save(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def eval_chunks_fast(
    model: Transformer,
    ev_data: dict[str, torch.Tensor],
    bl: torch.Tensor,
    pad_id: int,
    device: torch.device,
    *,
    bs: int = 8,
) -> dict:
    """Fast chunked-CE UTF-8 BPB evaluation for periodic training logs."""
    was_train = model.training
    model.eval()
    chunk_nats, chunk_bytes, chunk_srcs = [], [], []
    per_src = {}
    for src in sorted(ev_data.keys()):
        t = ev_data[src]
        s_nats, s_bytes = 0.0, 0.0
        for i in range(0, len(t), bs):
            bt = t[i : i + bs].long().to(device, non_blocking=True)
            x, y = bt[:, :-1], bt[:, 1:]
            mask = y.ne(pad_id)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tl = model(x, output_ids=y).float()
            cn = (tl * mask).sum(dim=1)
            cb = (bl[y] * mask).sum(dim=1)
            s_nats += float(cn.sum().item())
            s_bytes += float(cb.sum().item())
            chunk_nats.extend(cn.cpu().tolist())
            chunk_bytes.extend(cb.cpu().tolist())
            chunk_srcs.extend([src] * len(bt))
        per_src[src] = round(s_nats / max(s_bytes, 1.0) / LN2, 6)
    if was_train:
        model.train()

    def _bw(allowed: tuple[str, ...] | None) -> float:
        idx = range(len(chunk_srcs)) if allowed is None else [i for i, s in enumerate(chunk_srcs) if s in allowed]
        n = sum(chunk_nats[i] for i in idx)
        b = sum(chunk_bytes[i] for i in idx)
        return round(n / max(b, 1.0) / LN2, 6)

    return {
        "bpb": _bw(None),
        "clean3": _bw(("epub_classics", "raw_fanfic", "raw_x")),
        "unique2": _bw(("epub_classics", "raw_x")),
        "per_src": per_src,
    }


def _run_opt_step(
    basem: Transformer,
    compiled_m,
    opt,
    shard: np.memmap,
    chunk_cursor: int,
    micro_bs: int,
    accum: int,
    pad_id: int,
    device: torch.device,
) -> tuple[int, float, float]:
    opt.zero_grad(set_to_none=True)
    loss_acc = 0.0
    for _ in range(accum):
        b_np = np.array(shard[chunk_cursor : chunk_cursor + micro_bs], dtype=np.int64)
        chunk_cursor += micro_bs
        bt = torch.from_numpy(b_np).to(device, non_blocking=True)
        x, y = bt[:, :-1], bt[:, 1:]
        mask = y.ne(pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tl = compiled_m(x, output_ids=y).float()
        loss = (tl * mask).sum() / mask.sum().clamp_min(1)
        (loss / accum).backward()
        loss_acc += float(loss.detach()) / accum
    gnorm = float(torch.nn.utils.clip_grad_norm_(basem.parameters(), 1.0))
    opt.step()
    return chunk_cursor, loss_acc, gnorm


def run_lr_probe(args, shard, n_chunks, bpe, pad_id, bl, ev512, ev2048, device):
    steps = int(args.probe_steps)
    warmup = min(150, steps // 4)
    decay = min(100, steps // 5)
    ws_mark = steps - decay
    chunks_per_opt = args.micro_bs * args.accum
    tok_per_opt = chunks_per_opt * args.ctx
    tail_offset = max(0, n_chunks - (steps * chunks_per_opt + 512))

    results = {}
    print(f"[LR-Probe] model={args.model} | scales={args.scales} | steps={steps} | tail_offset={tail_offset:,}", flush=True)
    for scale in args.scales:
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        basem = make_transformer(args.model, bpe.vocab_size(), args.ctx).to(device)
        opt = build_scaled_optimizer(basem, lr_scale=scale)
        sched = WarmupStableDecay(
            opt,
            total_iters=steps,
            phase="full",
            warmup_ratio=(warmup + 1e-4) / steps,
            decay_iters=decay,
            decay_shape="cosine",
            min_lr_ratio=0.05,
            mom_warmup_iters=warmup,
            mom_start=0.85,
        )
        compiled_m = torch.compile(basem)
        basem.train()

        cursor = tail_offset
        t_steady = None
        max_gn = 0.0
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
            for st in range(1, steps + 1):
                cursor, _loss_v, gn = _run_opt_step(
                    basem, compiled_m, opt, shard, cursor, args.micro_bs, args.accum, pad_id, device
                )
                sched.step()
                if st == 30:
                    torch.cuda.synchronize()
                    t_steady = time.time()
                if st >= warmup:
                    max_gn = max(max_gn, gn)
            torch.cuda.synchronize()
            tps = ((steps - 30) * tok_per_opt) / max(time.time() - (t_steady or time.time()), 1e-6)
            dec_ev512 = eval_chunks_fast(basem, ev512, bl, pad_id, device)
            dec_ev2048 = eval_chunks_fast(basem, ev2048, bl, pad_id, device)

        results[f"{scale:.2f}x"] = {
            "lr_scale": scale,
            "steady_tok_per_s": round(tps, 1),
            "max_gnorm": round(max_gn, 4),
            "ev512": dec_ev512,
            "ev2048": dec_ev2048,
        }
        print(
            f"  scale={scale:.2f}x | ev512 c3={dec_ev512['clean3']:.5f} | "
            f"EV2048 c3={dec_ev2048['clean3']:.5f} u2={dec_ev2048['unique2']:.5f} | "
            f"max_gn={max_gn:.2f} | {tps/1e3:.1f}k tok/s",
            flush=True,
        )

    out_p = Path(args.out_dir) / "lr_probe_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[LR-Probe DONE] Saved {out_p}")


def run_train(args, shard, n_chunks, bpe, pad_id, bl, ev512, ev2048, device):
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = out_dir / "metrics.jsonl"
    resume_ckpt = ckpt_dir / "latest_resume.pt"

    chunks_per_opt = args.micro_bs * args.accum
    tok_per_opt = chunks_per_opt * args.ctx
    total_steps = int(args.total_steps)
    decay_steps = int(round(args.decay_frac * total_steps))
    ws_end_step = total_steps - decay_steps
    warmup_steps = min(args.warmup_steps, max(10, total_steps // 10))
    assert total_steps * chunks_per_opt <= n_chunks, f"Shard has only {n_chunks:,} chunks."

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    basem = make_transformer(args.model, bpe.vocab_size(), args.ctx).to(device)
    pf = count_params_and_flops(basem, ctx=args.ctx)
    opt = build_scaled_optimizer(basem, lr_scale=args.lr_scale)

    start_step, chunk_cursor, cum_gpu_s = 0, 0, 0.0
    if args.resume and resume_ckpt.exists():
        ck = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        basem.load_state_dict({k: v.to(device) for k, v in ck["model"].items()}, strict=True)
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["opt_step"])
        chunk_cursor = int(ck["chunk_cursor"])
        cum_gpu_s = float(ck["cum_gpu_s"])
        print(f"[RESUME] {resume_ckpt} at step {start_step:,}/{total_steps:,}", flush=True)
    elif metrics_jsonl.exists():
        metrics_jsonl.unlink()

    sched = WarmupStableDecay(
        opt,
        total_iters=total_steps,
        phase="full",
        warmup_ratio=(warmup_steps + 1e-4) / total_steps,
        decay_iters=decay_steps,
        decay_shape="cosine",
        min_lr_ratio=0.05,
        mom_warmup_iters=warmup_steps,
        mom_start=0.85,
    )
    if start_step > 0:
        sched.last_epoch = start_step
        sched._apply_schedule()

    compiled_m = torch.compile(basem)
    basem.train()
    slug = args.model.replace("-", "_")

    def save_bf16(tag: str, step: int, ev2048_res: dict | None = None):
        out_p = ckpt_dir / f"{slug}_{tag}_bf16.pt"
        atomic_torch_save(
            {
                "model_spec": args.model,
                "cfg": dict(list_models()[args.model]),
                "vocab_size": bpe.vocab_size(),
                "context_size": args.ctx,
                "opt_step": step,
                "tokens": step * tok_per_opt,
                "lr_scale": args.lr_scale,
                "state_dict": {k: v.detach().cpu().to(torch.bfloat16) for k, v in basem.state_dict().items()},
                "eval2048": ev2048_res,
            },
            out_p,
        )

    def save_full(path: Path, step: int, cursor: int, gpu_s: float):
        atomic_torch_save(
            {
                "model_spec": args.model,
                "opt_step": step,
                "chunk_cursor": cursor,
                "cum_gpu_s": gpu_s,
                "lr_scale": args.lr_scale,
                "model": {k: v.detach().cpu().clone() for k, v in basem.state_dict().items()},
                "opt": opt.state_dict(),
            },
            path,
        )

    print(
        f"[TRAIN {args.model}] bb={pf['bb_params']/1e6:.2f}M tot={pf['tot_params']/1e6:.2f}M | "
        f"{total_steps:,} steps ({total_steps*tok_per_opt/1e9:.3f}B tok) | ws_end={ws_end_step:,}",
        flush=True,
    )
    win_losses, win_gns = [], []
    torch.cuda.synchronize()
    t_seg = time.time()
    seg_step = start_step

    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
        for step in range(start_step + 1, total_steps + 1):
            chunk_cursor, lv, gn = _run_opt_step(
                basem, compiled_m, opt, shard, chunk_cursor, args.micro_bs, args.accum, pad_id, device
            )
            sched.step()
            win_losses.append(lv)
            win_gns.append(gn)

            do_ev512 = (step % args.eval512_every == 0) or (step == ws_end_step) or (step == total_steps)
            do_ev2048 = (step % args.eval2048_every == 0) or (step == ws_end_step) or (step == total_steps)
            do_resume = (step % args.save_every == 0) or (step == total_steps)
            if not (do_ev512 or do_ev2048 or do_resume):
                continue

            torch.cuda.synchronize()
            dt = max(time.time() - t_seg, 1e-6)
            cum_gpu_s += dt
            tps = max(1, step - seg_step) * tok_per_opt / dt
            rec = {
                "opt_step": step,
                "tokens": step * tok_per_opt,
                "tokens_m": round(step * tok_per_opt / 1e6, 3),
                "phase": "decay" if step > ws_end_step else ("warmup" if step <= warmup_steps else "ws"),
                "muon_lr": round(float(opt.optimizers[1].param_groups[0]["lr"]), 6),
                "train_loss": round(float(np.mean(win_losses)), 5),
                "mean_gnorm": round(float(np.mean(win_gns)), 4),
                "max_gnorm": round(float(np.max(win_gns)), 4),
                "tok_per_s": round(tps, 1),
                "tflops_tot": round(tps * pf["flops_per_tok_tot"] / 1e12, 2),
                "cum_gpu_h": round(cum_gpu_s / 3600.0, 4),
            }
            win_losses.clear()
            win_gns.clear()

            ev2048_res = None
            if do_ev512:
                rec["ev512"] = eval_chunks_fast(basem, ev512, bl, pad_id, device)
            if do_ev2048:
                ev2048_res = eval_chunks_fast(basem, ev2048, bl, pad_id, device)
                rec["ev2048"] = ev2048_res

            with open(metrics_jsonl, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec) + "\n")
            ev_s = f" | ev512 c3={rec['ev512']['clean3']:.5f}" if "ev512" in rec else ""
            if ev2048_res:
                ev_s += f" || EV2048 c3={ev2048_res['clean3']:.5f} u2={ev2048_res['unique2']:.5f}"
            print(f"[step {step:5d}/{total_steps} | {rec['tokens_m']:7.2f}M] loss={rec['train_loss']:.4f} gn={rec['mean_gnorm']:.2f} | {tps/1e3:.1f}k/s{ev_s}", flush=True)

            if step == ws_end_step:
                save_bf16("ws", step, ev2048_res)
                save_full(ckpt_dir / f"{slug}_ws_full.pt", step, chunk_cursor, cum_gpu_s)
            if step == total_steps:
                save_bf16("final", step, ev2048_res)
            if do_resume:
                save_full(resume_ckpt, step, chunk_cursor, cum_gpu_s)

            torch.cuda.synchronize()
            t_seg = time.time()
            seg_step = step


@torch.no_grad()
def _score_chunks_bpb(model: Transformer, chunks_np: np.ndarray, bl: torch.Tensor, pad_id: int, device: torch.device, bs: int = 16) -> np.ndarray:
    was_train = model.training
    model.eval()
    bpbs = []
    for s0 in range(0, len(chunks_np), bs):
        bt = torch.from_numpy(np.array(chunks_np[s0 : s0 + bs], dtype=np.int64)).to(device, non_blocking=True)
        x, y = bt[:, :-1], bt[:, 1:]
        mask = y.ne(pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tl = model(x, output_ids=y).float()
        nats = (tl * mask).sum(dim=1)
        nbytes = (bl[y] * mask).sum(dim=1).clamp_min(1.0)
        bpbs.append((nats / nbytes / LN2).cpu().numpy())
    if was_train:
        model.train()
    return np.concatenate(bpbs)


def run_swa_h2e_v2(args, shard, n_chunks, bpe, pad_id, bl, ev512, ev2048, device):
    """Canonical SWA -> low-LR replay-safe h2e-bpb v2 + endSWA4 decay."""
    assert args.swa_ckpt and Path(args.swa_ckpt).is_file(), "Pass --swa-ckpt for swa_h2e_v2 mode."
    assert args.ws_opt_ckpt and Path(args.ws_opt_ckpt).is_file(), "Pass --ws-opt-ckpt for v_only second moments."

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "swa_h2e_v2_metrics.jsonl"
    if out_jsonl.exists():
        out_jsonl.unlink()

    swa_ck = torch.load(args.swa_ckpt, map_location="cpu", weights_only=False)
    ws_ck = torch.load(args.ws_opt_ckpt, map_location="cpu", weights_only=False)
    base_lr_scale = float(ws_ck.get("lr_scale", args.lr_scale))
    v_only_state, n_z, n_k = zero_first_moments(ws_ck["opt"])
    del ws_ck
    gc.collect()

    basem = make_transformer(args.model, bpe.vocab_size(), args.ctx).to(device)
    raw_sd = swa_ck["state_dict"] if "state_dict" in swa_ck else swa_ck["model"]
    basem.load_state_dict({k.replace("_orig_mod.", ""): v.to(device=device, dtype=torch.float32) for k, v in raw_sd.items()}, strict=True)
    del swa_ck

    opt = build_scaled_optimizer(basem, lr_scale=base_lr_scale)
    opt.load_state_dict(v_only_state)
    peak_lrs = [float(g.get("initial_lr", g["lr"])) for g in opt.param_groups]
    del v_only_state

    chunks_per_opt = args.micro_bs * args.accum
    tok_per_opt = chunks_per_opt * args.ctx
    n_rpl = max(1, int(round(chunks_per_opt * args.replay_frac)))
    n_flu = chunks_per_opt - n_rpl
    total_steps = int(args.decay_steps)
    half_step = total_steps // 2
    swa_stride = max(200, total_steps // 16)
    endswa4_steps = {total_steps - 3 * swa_stride, total_steps - 2 * swa_stride, total_steps - swa_stride, total_steps}

    start_cur = int(args.start_cursor)
    end_cur = int(args.end_cursor) if args.end_cursor is not None else n_chunks
    cand_cursor = start_cur
    hard_q: deque[np.ndarray] = deque()
    flu_q: deque[np.ndarray] = deque()
    rpl_q: deque[np.ndarray] = deque()
    dedup_ring: deque[bytes] = deque()
    dedup_set: set[bytes] = set()
    active_phase = None
    cands_seen = 0
    cands_acc = 0

    def dedup_ok(chunk_np: np.ndarray) -> bool:
        key = chunk_np[:16].tobytes()
        if key in dedup_set:
            return False
        if len(dedup_ring) >= 65536:
            dedup_set.discard(dedup_ring.popleft())
        dedup_ring.append(key)
        dedup_set.add(key)
        return True

    def scan_batch():
        nonlocal cand_cursor
        if cand_cursor + 16 > end_cur:
            cand_cursor = start_cur
        b_np = np.array(shard[cand_cursor : cand_cursor + 16], dtype=np.uint16)
        cand_cursor += 16
        return b_np, _score_chunks_bpb(basem, b_np, bl, pad_id, device)

    def next_batch(step_idx: int):
        nonlocal active_phase, cands_seen, cands_acc
        phase = "hard" if step_idx <= half_step else "fluency_replay"
        if phase != active_phase:
            hard_q.clear(); flu_q.clear(); rpl_q.clear()
            active_phase = phase
        if phase == "hard":
            lo, hi = HARD_BPB
            while len(hard_q) < chunks_per_opt:
                b_np, bpbs = scan_batch()
                for i, sc in enumerate(bpbs):
                    cands_seen += 1
                    if math.isfinite(float(sc)) and lo <= float(sc) <= hi and dedup_ok(b_np[i]):
                        hard_q.append(b_np[i]); cands_acc += 1
            return np.stack([hard_q.popleft() for _ in range(chunks_per_opt)], axis=0), phase

        flo, fhi = FLUENCY_BPB
        rlo, rhi = REPLAY_BPB
        while len(flu_q) < n_flu or len(rpl_q) < n_rpl:
            b_np, bpbs = scan_batch()
            for i, sc in enumerate(bpbs):
                cands_seen += 1
                fsc = float(sc)
                if not math.isfinite(fsc):
                    continue
                if flo <= fsc <= fhi and len(flu_q) < 256 and dedup_ok(b_np[i]):
                    flu_q.append(b_np[i]); cands_acc += 1
                elif rlo < fsc <= rhi and len(rpl_q) < 128 and dedup_ok(b_np[i]):
                    rpl_q.append(b_np[i]); cands_acc += 1
        picked = [flu_q.popleft() for _ in range(n_flu)] + [rpl_q.popleft() for _ in range(n_rpl)]
        return np.stack(picked, axis=0), phase

    print(
        f"[SWA_H2E_V2] v_only ({n_z} zeroed, {n_k} kept) | {args.start_frac:.3f}x -> {args.floor_frac:.3f}x "
        f"| steps={total_steps:,} | flu/rpl={n_flu}/{n_rpl}",
        flush=True,
    )
    compiled_m = torch.compile(basem)
    endswa_acc = None
    endswa_n = 0
    win_losses, win_gns = [], []
    t0 = time.time()
    basem.train()

    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
        for dstep in range(1, total_steps + 1):
            if args.warmup_steps > 0 and dstep <= args.warmup_steps:
                frac = args.start_frac * (0.05 + 0.95 * (dstep / args.warmup_steps))
            else:
                prog = min(1.0, (dstep - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
                frac = args.floor_frac + (args.start_frac - args.floor_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g, plr in zip(opt.param_groups, peak_lrs):
                g["lr"] = plr * frac

            acc_chunks, phase = next_batch(dstep)
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for ga in range(args.accum):
                sub = acc_chunks[ga * args.micro_bs : (ga + 1) * args.micro_bs]
                bt = torch.from_numpy(sub.astype(np.int64)).to(device, non_blocking=True)
                x, y = bt[:, :-1], bt[:, 1:]
                mask = y.ne(pad_id)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    tl = compiled_m(x, output_ids=y).float()
                loss = (tl * mask).sum() / mask.sum().clamp_min(1)
                (loss / args.accum).backward()
                loss_acc += float(loss.detach()) / args.accum
            gn = float(torch.nn.utils.clip_grad_norm_(basem.parameters(), 1.0).item())
            opt.step()
            win_losses.append(loss_acc)
            win_gns.append(gn)

            if dstep in endswa4_steps:
                if endswa_acc is None:
                    endswa_acc = {
                        k: (v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone())
                        for k, v in basem.state_dict().items()
                    }
                else:
                    for k, v in basem.state_dict().items():
                        if v.is_floating_point():
                            endswa_acc[k].add_(v.detach().cpu().float())
                endswa_n += 1

            if dstep in {100, 600, half_step, total_steps} or dstep % 1200 == 0:
                s512 = eval_chunks_fast(basem, ev512, bl, pad_id, device)
                s2048 = eval_chunks_fast(basem, ev2048, bl, pad_id, device) if dstep in {half_step, total_steps} else None
                row = {
                    "decay_step": dstep,
                    "accepted_tokens_m": round(dstep * tok_per_opt / 1e6, 3),
                    "phase": phase,
                    "lr_frac": round(frac, 5),
                    "muon_lr": round(float(opt.optimizers[1].param_groups[0]["lr"]), 6),
                    "train_loss": round(float(np.mean(win_losses)), 5),
                    "mean_gnorm": round(float(np.mean(win_gns)), 4),
                    "pass_rate_pct": round(100.0 * cands_acc / max(1, cands_seen), 2),
                    "ev512": s512,
                }
                if s2048 is not None:
                    row["ev2048"] = s2048
                with open(out_jsonl, "a", encoding="utf-8") as fp:
                    fp.write(json.dumps(row) + "\n")
                print(
                    f"[v2 {dstep:5d}/{total_steps:,} | {phase:14s}] lr={frac:.3f}x loss={row['train_loss']:.4f} "
                    f"gn={row['mean_gnorm']:.3f} | ev512 c3={s512['clean3']:.5f} | pass={row['pass_rate_pct']:.1f}% "
                    f"({(time.time()-t0)/60:.1f}m)",
                    flush=True,
                )
                win_losses.clear(); win_gns.clear()

        slug = args.model.replace("-", "_")
        s2048_end = eval_chunks_fast(basem, ev2048, bl, pad_id, device)
        atomic_torch_save(
            {
                "model_spec": args.model,
                "cfg": dict(list_models()[args.model]),
                "vocab_size": bpe.vocab_size(),
                "context_size": args.ctx,
                "state_dict": {k: v.detach().cpu().to(torch.bfloat16) for k, v in basem.state_dict().items()},
                "eval2048": s2048_end,
            },
            ckpt_dir / f"{slug}_swa10_h2e_v2_bf16.pt",
        )

        assert endswa_acc is not None and endswa_n > 0
        endswa_sd = {
            k: ((v / endswa_n).to(basem.state_dict()[k].dtype) if v.is_floating_point() else v)
            for k, v in endswa_acc.items()
        }
        basem.load_state_dict({k: v.to(device) for k, v in endswa_sd.items()}, strict=True)
        s2048_s4 = eval_chunks_fast(basem, ev2048, bl, pad_id, device)
        out_s4 = ckpt_dir / f"{slug}_swa10_h2e_v2_endSWA4_bf16.pt"
        atomic_torch_save(
            {
                "model_spec": args.model,
                "cfg": dict(list_models()[args.model]),
                "vocab_size": bpe.vocab_size(),
                "context_size": args.ctx,
                "state_dict": {k: v.detach().cpu().to(torch.bfloat16) for k, v in basem.state_dict().items()},
                "eval2048": s2048_s4,
            },
            out_s4,
        )
        print(f"[DONE SWA_H2E_V2] endSWA4 EV2048 c3={s2048_s4['clean3']:.5f} u2={s2048_s4['unique2']:.5f} -> {out_s4}")


def main():
    ap = argparse.ArgumentParser(description="Canonical Papote Santa WSD & SWA+h2e_v2 trainer.")
    ap.add_argument("--mode", choices=["lr_probe", "train", "swa_h2e_v2"], required=True)
    ap.add_argument("--model", default="santa-m-wide", help="Registered model spec name")
    ap.add_argument("--shard", default="generated/santa_m/data/train_fr_dedup_513.u16")
    ap.add_argument("--shard-meta", default=None, help="Shard metadata JSON (defaults to <shard>.json)")
    ap.add_argument("--bpe", default=str(DEFAULT_BPE))
    ap.add_argument("--ev512", default=str(DEFAULT_EV512))
    ap.add_argument("--ev2048", default=str(DEFAULT_EV2048))
    ap.add_argument("--out-dir", default="generated/santa_m")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1337)
    # lr_probe
    ap.add_argument("--scales", type=float, nargs="+", default=[0.7, 0.85, 1.0, 1.2])
    ap.add_argument("--probe-steps", type=int, default=600)
    # train
    ap.add_argument("--lr-scale", type=float, default=0.85)
    ap.add_argument("--total-steps", type=int, default=74080)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--eval512-every", type=int, default=2000)
    ap.add_argument("--eval2048-every", type=int, default=10000)
    ap.add_argument("--save-every", type=int, default=4000)
    ap.add_argument("--resume", action="store_true")
    # swa_h2e_v2
    ap.add_argument("--swa-ckpt", default=None)
    ap.add_argument("--ws-opt-ckpt", default=None)
    ap.add_argument("--start-frac", type=float, default=0.16)
    ap.add_argument("--floor-frac", type=float, default=0.05)
    ap.add_argument("--decay-steps", type=int, default=9600)
    ap.add_argument("--replay-frac", type=float, default=5.0 / 32.0)
    ap.add_argument("--start-cursor", type=int, default=3_530_000)
    ap.add_argument("--end-cursor", type=int, default=None)
    args = ap.parse_args()

    shard_path = Path(args.shard)
    meta_path = Path(args.shard_meta) if args.shard_meta else shard_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n_chunks = int(meta["n_chunks"])
    chunk_len = int(meta["chunk_len"])
    assert chunk_len == args.ctx + 1, f"Shard chunk_len={chunk_len} != ctx+1={args.ctx + 1}"
    shard = np.memmap(shard_path, dtype=np.uint16, mode="r", shape=(n_chunks, chunk_len))

    bpe = BPE.load(args.bpe)
    pad_id = bpe.token_to_id("<|NUL|>")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bl = torch.tensor(bpe.token_byte_lengths(), dtype=torch.float32, device=device)
    ev512, ev2048 = load_eval_sets(Path(args.ev512), Path(args.ev2048))

    if args.mode == "lr_probe":
        run_lr_probe(args, shard, n_chunks, bpe, pad_id, bl, ev512, ev2048, device)
    elif args.mode == "train":
        run_train(args, shard, n_chunks, bpe, pad_id, bl, ev512, ev2048, device)
    else:
        run_swa_h2e_v2(args, shard, n_chunks, bpe, pad_id, bl, ev512, ev2048, device)


if __name__ == "__main__":
    main()
