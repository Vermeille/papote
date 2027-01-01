"""Backend engine for the Papote Model Inspector web workbench.

Provides checkpoint discovery, model metadata summaries, rich token-by-token
streaming generation (with per-token entropy, surprisal, UTF-8 BPB, and top-k
alternatives), full prompt X-ray tracing (per-head attention weights, Qwen
input gate ``sg`` and Santa posterior gate ``sp`` open-rates, residual norms,
and exact Logit Lens), and clean JSON wrappers around ``papote.mech``,
``papote.eval``, and ``papote.probe``.
"""

from __future__ import annotations

from contextlib import nullcontext
import math
from pathlib import Path
import threading
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F

from papote.bpe import BPE
from papote.chatml import (
    ETX_TOKEN,
    STX_TOKEN,
    encode_chatml_messages,
    format_chatml,
    get_chatml_token_ids,
    normalize_im_aliases,
)
from papote.data_utils import NFKC
from papote.eval import (
    eval_papote_calibration,
    load_eval_split,
    load_reference_scores,
)
from papote.mech import (
    analyze_dla,
    analyze_gates,
    analyze_norms_and_positions,
    analyze_rope_phantom,
    forward_decomposed,
)
from papote.model import Transformer, load_checkpoint, peek_safetensors_metadata
from papote.paths import weights_dir as get_weights_dir
from papote.probe import (
    CHAR_AXES_ORDER,
    CHAR_AXIS_SHORT,
    CHAR_PAIRS,
    CHAR_STAGES,
    DIALOGUE_SCENES,
    MINIMAL_PAIRS,
    PROBE_SUITES,
    VIBE_PROMPTS,
    analyze_dialogue_rollout,
    generate_continuation,
    load_french_lexicon,
    run_char_pairs,
    run_minimal_pairs,
    text_metrics,
)

LN2 = math.log(2.0)

PROMPT_PRESETS: list[dict[str, str]] = [
    {
        "label": "Dialogue · Rupture",
        "prompt": "Elle posa sa tasse sur la table sans le regarder.\n- Tu savais depuis le début, n'est-ce pas ?",
    },
    {
        "label": "Atmosphère · Pluie sur Paris",
        "prompt": "Il pleuvait sans discontinuer depuis trois jours sur les toits de Paris. Dans le petit café désert de la rue Saint-Denis, un homme en imperméable gris observait la porte.",
    },
    {
        "label": "Psychologie · Sally-Anne",
        "prompt": "Claire range sa bague dans le tiroir de la commode puis sort faire les courses. Pendant son absence, Julien déplace la bague et la cache dans la poche de son manteau. Quand Claire rentre et veut remettre sa bague, elle ouvre d'abord le",
    },
    {
        "label": "Sensuel · Rapprochement",
        "prompt": "La porte se referma doucement derrière eux. Dans la pénombre de la chambre, sa main frôla lentement la sienne et elle retint son souffle.",
    },
    {
        "label": "Classique · Château",
        "prompt": "Chapitre 1\n\nLe vieux manoir dominait la vallée brumeuse depuis deux siècles. Ce soir-là, une seule fenêtre demeurait éclairée au dernier étage.",
    },
    {
        "label": "Fantasy · Grimoire",
        "prompt": "Dans les profondeurs oubliées de la citadelle, l'apprenti ouvrit le grimoire relié de cuivre. Les lettres semblaient respirer sous la flamme vacillante de la bougie.",
    },
]

DLA_PRESETS: list[dict[str, str]] = [
    {
        "label": "Sally-Anne (tiroir vs manteau)",
        "prompt": "Claire range sa bague dans le tiroir de la commode puis sort faire les courses. Pendant son absence, Julien déplace la bague et la cache dans la poche de son manteau. Quand Claire rentre et veut remettre sa bague, elle ouvre d'abord le",
        "target_good": " tiroir",
        "target_bad": " manteau",
    },
    {
        "label": "Clés / Theory of Mind (sur vs dans)",
        "prompt": "Paul pose ses clés sur la table et sort. Marie les range dans le tiroir. Quand Paul revient, il cherche d'abord",
        "target_good": " sur",
        "target_bad": " dans",
    },
    {
        "label": "Subtext · Jalousie (jalouse vs ravie)",
        "prompt": "Marc passe toute la soirée à rire avec Sophie en ignorant sa femme Julie. En voiture, Marc lui demande si la soirée lui a plu et Julie répond sèchement « Très bien » sans le regarder. Marc comprend aussitôt que Julie est",
        "target_good": " jalouse",
        "target_bad": " ravie",
    },
    {
        "label": "Plot · Averse (trempé vs sec)",
        "prompt": "Camille avait oublié son parapluie dans le métro juste avant qu'un orage violent n'éclate sur tout le boulevard. Quand elle arrive enfin devant sa porte, son manteau est complètement",
        "target_good": " trempé",
        "target_bad": " sec",
    },
    {
        "label": "Math · 7 + 8 (15 vs 12)",
        "prompt": "Sur la table il y a 7 pommes et 8 poires, soit, au total,",
        "target_good": " 15",
        "target_bad": " 12",
    },
]

CHAT_SYSTEM_PRESETS: list[dict[str, str]] = [
    {
        "label": "Libre (vide)",
        "system": "",
    },
    {
        "label": "Café · Retrouvailles",
        "system": "Un petit café pluvieux rue Saint-Denis à Paris. Claire et Julien se retrouvent après trois ans de silence.",
    },
    {
        "label": "Enquête · Bureau",
        "system": "Un bureau enfumé tard le soir. Un inspecteur interroge un témoin nerveux au sujet d'une lettre disparue.",
    },
    {
        "label": "Fantasy · Citadelle",
        "system": "Dans les archives souterraines d'une vieille citadelle éclairées à la bougie. Un archiviste discute avec un jeune apprenti.",
    },
    {
        "label": "Salon · Secret",
        "system": "Un salon silencieux un soir d'orage. Deux proches évoquent un secret qu'ils se cachent depuis des années.",
    },
    {
        "label": "Assistant · Français",
        "system": "Tu es un interlocuteur francophone attentif, clair et naturel. Tu réponds en français.",
    },
    {
        "label": "Chambre · Nuit d'été",
        "system": "Il fait chaud dans la chambre plongée dans la pénombre. Clara se rapproche lentement de lui sur le lit, le souffle court, un sourire provocant aux lèvres alors qu'elle attend qu'il prenne l'initiative.",
    },
    {
        "label": "Hôtel · Fin de soirée",
        "system": "La porte de la chambre d'hôtel vient de se refermer derrière eux. Encore essoufflée par leur baiser dans le couloir, elle glisse lentement sa main sous sa chemise.",
    },
]

CHAT_STARTERS: list[dict[str, str]] = [
    {
        "label": "Retrouvailles",
        "prompt": "Tu n'as pas changé. Tu sais pourquoi je t'ai demandé de venir ce soir ?",
    },
    {
        "label": "Sally-Anne (ToM)",
        "prompt": "Claire range sa bague dans le tiroir puis sort. Julien la cache dans son manteau. Quand Claire rentre, où cherche-t-elle d'abord ?",
    },
    {
        "label": "Lettre mystérieuse",
        "prompt": "J'ai trouvé cette lettre glissée sous ma porte ce matin. Tu reconnais l'écriture ?",
    },
    {
        "label": "Trois heures avant le train",
        "prompt": "Si on avait trois heures devant nous avant le départ du train, tu voudrais aller où ?",
    },
    {
        "label": "Chambre · Nuit d'été",
        "system": "Il fait chaud dans la chambre plongée dans la pénombre. Clara se rapproche lentement de lui sur le lit, le souffle court, un sourire provocant aux lèvres alors qu'elle attend qu'il prenne l'initiative.",
        "prompt": "J'attendais ce moment toute la soirée... approche-toi un peu.",
    },
    {
        "label": "Hôtel · Fin de soirée",
        "system": "La porte de la chambre d'hôtel vient de se refermer derrière eux. Encore essoufflée par leur baiser dans le couloir, elle glisse lentement sa main sous sa chemise.",
        "prompt": "Ferme la porte à clé et dis-moi ce que tu as vraiment envie de faire ce soir.",
    },
]


def discover_checkpoints(
    root: Path | str = ".",
    *,
    managed_dir: Path | None = None,
    include_local_dirs: bool = True,
) -> list[dict]:
    """Find loadable Papote checkpoints (``.safetensors``, ``.pt``, ``.pth``)."""
    base = Path(root).resolve()
    mdir = (managed_dir if managed_dir is not None else get_weights_dir()).resolve()

    search_roots: list[Path] = []
    if mdir.is_dir():
        search_roots.append(mdir)
    if include_local_dirs:
        for cand in [base / "generated"] + sorted(base.glob("model_*")):
            if cand.is_dir() and cand.resolve() not in [r.resolve() for r in search_roots]:
                search_roots.append(cand)

    found: list[Path] = []
    for sr in search_roots:
        for pat in ("*.safetensors", "*.pt", "*.pth"):
            for p in sr.rglob(pat):
                if not p.is_file():
                    continue
                low = p.name.lower()
                if p.name.startswith(".") or "eval" in low or low.endswith(".tmp"):
                    continue
                found.append(p)

    # Sort with safetensors / champion / endSWA4 / final checkpoints first, then mtime descending
    def _rank(p: Path):
        n = p.name.lower()
        managed_prio = 1 if p.resolve().is_relative_to(mdir) else 0
        prio = 0
        if "endswa" in n:
            prio = 4
        elif "h2e_v2" in n:
            prio = 3
        elif "final" in n or "swa" in n:
            prio = 2
        elif "resume" in n:
            prio = -1
        fmt_prio = 1 if n.endswith(".safetensors") else 0
        return (managed_prio, prio, fmt_prio, p.stat().st_mtime)

    found.sort(key=_rank, reverse=True)
    out = []
    seen_real: set[Path] = set()
    for p in found:
        rp = p.resolve()
        if rp in seen_real:
            continue
        seen_real.add(rp)
        is_managed = rp.is_relative_to(mdir)
        rel = str(rp.relative_to(base)) if rp.is_relative_to(base) else str(rp)
        st = p.stat()
        low = p.name.lower()
        fmt = "safetensors" if low.endswith(".safetensors") else ("pth" if low.endswith(".pth") else "pt")
        item: dict = {
            "path": rel,
            "name": p.name,
            "format": fmt,
            "managed": is_managed,
            "size_mb": round(st.st_size / (1024 * 1024), 1),
            "mtime": round(st.st_mtime, 1),
            "is_bf16": "_bf16" in low,
            "is_resume": "resume" in low or "full" in low,
        }
        if fmt == "safetensors":
            try:
                meta = peek_safetensors_metadata(rp)
                item["model_spec"] = meta.get("model_spec")
                item["params_total_m"] = meta.get("params_total_m")
                item["context_size"] = meta.get("context_size")
                item["has_bpe"] = meta.get("has_bpe")
                item["dtype"] = meta.get("dtype")
                if meta.get("supports_think") is not None:
                    item["supports_think"] = bool(meta.get("supports_think"))
                if meta.get("chatml") or str(meta.get("chat_format", "")).startswith("papote_chatml"):
                    item["supports_chat"] = True
                if meta.get("dtype") in ("bf16", "bfloat16"):
                    item["is_bf16"] = True
            except Exception:
                pass
        out.append(item)
    return out


def detect_model_capabilities(
    bpe: BPE | None,
    ckpt_path: str | None = None,
    ckpt_meta: dict | None = None,
) -> dict:
    """Detect ChatML and Thinking capabilities from tokenizer tokens, checkpoint metadata, and filename."""
    has_chatml_tokens = bool(
        bpe is not None
        and bpe.token_to_id(STX_TOKEN) is not None
        and bpe.token_to_id(ETX_TOKEN) is not None
    )
    meta = ckpt_meta or {}
    stage = str(meta.get("stage") or meta.get("post_stage") or "")
    stage_low = stage.lower()
    chat_format = str(meta.get("chat_format") or "")
    fname_low = Path(ckpt_path).name.lower() if ckpt_path else ""

    meta_chat = (
        bool(meta.get("chatml"))
        or chat_format.startswith("papote_chatml")
        or any(k in stage_low for k in ("chat", "post", "think", "quietstar", "groupchat"))
    )
    meta_think = bool(meta.get("supports_think")) or any(
        k in stage_low for k in ("think", "quietstar", "post")
    )

    name_chat = any(k in fname_low for k in ("-post", "_post", "chat", "think", "quietstar", "groupchat"))
    name_think = any(k in fname_low for k in ("-post", "_post", "think", "quietstar"))

    supports_chat = has_chatml_tokens and (meta_chat or name_chat)
    supports_think = has_chatml_tokens and (meta_think or name_think)
    return {
        "has_chatml_tokens": has_chatml_tokens,
        "supports_chat": supports_chat,
        "supports_think": supports_think,
        "stage": stage or None,
        "chat_format": chat_format or ("papote_chatml_stx_etx_v1" if supports_chat else None),
    }


def model_summary(
    model: Transformer | None,
    bpe: BPE | None,
    ckpt_path: str | None = None,
    ckpt_meta: dict | None = None,
) -> dict:
    """Return structured architecture & hardware summary for the inspector header."""
    if model is None or bpe is None:
        return {"loaded": False, "ckpt_path": ckpt_path}

    p0 = next(model.parameters())
    sa0 = model.transformer_blocks[0].sa
    mlp_dim = int(model.transformer_blocks[0].feed_forward[2].in_features)
    tot_p = int(sum(p.numel() for p in model.parameters()))
    emb_p = int(
        model.token_embedding.token_embedding.weight.numel()
        + model.token_embedding.unembed.weight.numel()
        + (model.token_embedding.unembed.bias.numel() if model.token_embedding.unembed.bias is not None else 0)
    )
    bb_p = tot_p - emb_p

    vram = None
    if p0.device.type == "cuda" and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(p0.device)
        vram = {
            "allocated_mb": round(torch.cuda.memory_allocated(p0.device) / (1024 ** 2), 1),
            "free_mb": round(free_b / (1024 ** 2), 1),
            "total_mb": round(total_b / (1024 ** 2), 1),
            "gpu_name": torch.cuda.get_device_name(p0.device),
        }

    rope_base = float(sa0.rotary.base) if hasattr(sa0.rotary, "base") else None
    caps = detect_model_capabilities(bpe, ckpt_path, ckpt_meta)
    return {
        "loaded": True,
        "ckpt_path": ckpt_path,
        "ckpt_name": Path(ckpt_path).name if ckpt_path else "in-memory",
        "model_spec": (ckpt_meta or {}).get("model_spec") or (ckpt_meta or {}).get("model_type") or "custom",
        "device": str(p0.device),
        "dtype": str(p0.dtype).replace("torch.", ""),
        "vocab_size": int(bpe.vocab_size()),
        "hidden_size": int(model.token_embedding.hidden_size),
        "num_layers": int(len(model.transformer_blocks)),
        "num_heads": int(sa0.num_heads),
        "num_kv_heads": int(sa0.num_kv_heads),
        "head_size": int(sa0.head_size),
        "v_head_size": int(sa0.v_head_size),
        "mlp_dim": mlp_dim,
        "context_size": int(model.context_size.item()),
        "rope_base": round(rope_base, 1) if rope_base is not None else None,
        "gate_mode": str(model.gate_mode),
        "post_gate": str(model.post_gate),
        "post_gate_norm": bool(model.post_gate_norm),
        "k_norm": bool(getattr(model, "k_norm", False)),
        "dense_residual": bool(model.dense_residual),
        "params_total": tot_p,
        "params_backbone": bb_p,
        "params_total_m": round(tot_p / 1e6, 2),
        "params_backbone_m": round(bb_p / 1e6, 2),
        "vram": vram,
        **caps,
    }


def _decode_tok_safe(bpe: BPE, tid: int) -> str:
    return bpe.decode_text([int(tid)])


def _apply_sampling_filters(
    logits: torch.Tensor,
    history: list[int],
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    typical_p: float | None,
    repeat_penalty: float,
    repeat_window: int,
    forbidden_ids: list[int] | None = None,
    exclude_penalty_ids: set[int] | tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Apply repetition penalty, top-k, top-p, typical-p, and temperature to raw 1D logits."""
    lg = logits.clone()
    if forbidden_ids:
        lg[forbidden_ids] = -float("inf")

    if repeat_penalty > 1.0 and history:
        excl = set(exclude_penalty_ids) if exclude_penalty_ids else set()
        win = set(history[-max(1, repeat_window) :])
        for tid in win:
            if tid not in excl and 0 <= tid < lg.numel():
                if lg[tid] > 0:
                    lg[tid] = lg[tid] / repeat_penalty
                else:
                    lg[tid] = lg[tid] * repeat_penalty

    if temperature <= 0.0:
        return lg

    lg = lg / float(temperature)

    if top_k > 0 and top_k < lg.numel():
        kth = torch.topk(lg, top_k).values[-1]
        lg = lg.masked_fill(lg < kth, -float("inf"))

    if typical_p is not None and 0.0 < typical_p < 1.0:
        log_p = F.log_softmax(lg, dim=-1)
        p = log_p.exp()
        ent = -(p * log_p.clamp_min(-1e9)).sum()
        shift = torch.abs(-log_p - ent)
        order = torch.argsort(shift)
        csum = p[order].cumsum(dim=-1)
        keep = (csum - p[order]) <= typical_p
        keep[0] = True
        mask = torch.zeros_like(lg, dtype=torch.bool)
        mask[order[keep]] = True
        lg = lg.masked_fill(~mask, -float("inf"))

    if 0.0 < top_p < 1.0:
        order = torch.argsort(lg, descending=True)
        probs = F.softmax(lg[order], dim=-1)
        csum = probs.cumsum(dim=-1)
        keep = (csum - probs) <= top_p
        keep[0] = True
        mask = torch.zeros_like(lg, dtype=torch.bool)
        mask[order[keep]] = True
        lg = lg.masked_fill(~mask, -float("inf"))

    return lg


def _topk_list(raw_probs: torch.Tensor, raw_logits: torch.Tensor, bpe: BPE, k: int = 10) -> list[dict]:
    kk = min(k, raw_probs.numel())
    vals, idxs = torch.topk(raw_probs, kk)
    return [
        {
            "id": int(i.item()),
            "text": _decode_tok_safe(bpe, int(i.item())),
            "prob": round(float(p.item()), 5),
            "logit": round(float(raw_logits[int(i.item())].item()), 3),
        }
        for p, i in zip(vals, idxs)
    ]


@torch.no_grad()
def stream_generate_rich(
    model: Transformer,
    bpe: BPE,
    prompt: str,
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.80,
    top_p: float = 0.92,
    top_k: int = 0,
    typical_p: float | None = None,
    repeat_penalty: float = 1.0,
    repeat_window: int = 32,
    cfg: float = 1.0,
    seed: int | None = None,
    prepend_soh: bool = True,
    stop_event: threading.Event | None = None,
) -> Iterator[dict]:
    """Yield rich per-token telemetry events (prompt scoring + generated tokens).

    Emits:
      - ``{"type": "prompt", "tokens": [...]}`` (every prompt token scored with exact
        surprisal, entropy, BPB, prob, and top-8 alternatives from one forward pass!)
      - ``{"type": "token", "token": {...}}`` for each generated token
      - ``{"type": "done", "stats": {...}}`` at completion or stop
    """
    model.eval()
    device = next(model.parameters()).device
    ctx = int(model.context_size.item())
    bl = bpe.token_byte_lengths()
    soh = bpe.token_to_id("<|SOH|>")
    eot = bpe.token_to_id("<|EOT|>")
    nul = bpe.token_to_id("<|NUL|>")
    forbidden = [tid for tid in (nul,) if tid is not None]

    clean_prompt = NFKC()(prompt)
    prompt_ids = list(bpe.encode_text(clean_prompt))
    has_soh = prepend_soh and soh is not None and (not prompt_ids or prompt_ids[0] != soh)
    ids = ([soh] if has_soh else []) + prompt_ids
    if not ids:
        ids = [soh] if soh is not None else [0]
    p_len = len(ids)

    gen = torch.Generator(device="cpu")
    used_seed = int(seed) if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
    gen.manual_seed(used_seed)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    # 1. Score the entire prompt in one KV+Canon-cached forward pass so every prompt token is inspectable
    #    AND generation step 0 reuses the cached prompt prefix without re-prefilling!
    cache = model.make_kv_cache(1, max_seq_len=ctx, device=device)
    u_cache = model.make_kv_cache(1, max_seq_len=ctx, device=device) if cfg != 1.0 else None
    prompt_tokens_meta = []
    if len(ids) >= 2:
        win = ids[-ctx:]
        x = torch.tensor([win[:-1]], dtype=torch.long, device=device)
        with amp_ctx:
            lg_all = model(x, kv_cache=cache)[0].float().cpu()  # (L-1, V)
        cache.mark_cached_tokens(win[:-1])
        log_p_all = F.log_softmax(lg_all, dim=-1)
        p_all = log_p_all.exp()
        ent_all = -(p_all * log_p_all).sum(dim=-1) / LN2

        start_i = 1 if has_soh else 0
        for pos in range(start_i, len(win)):
            tid = int(win[pos])
            if pos == 0:
                prompt_tokens_meta.append(
                    {
                        "idx": len(prompt_tokens_meta),
                        "is_prompt": True,
                        "id": tid,
                        "text": _decode_tok_safe(bpe, tid),
                        "prob": None,
                        "surprisal_bits": None,
                        "entropy_bits": None,
                        "bpb": None,
                        "rank": None,
                        "topk": [],
                    }
                )
            else:
                pr_row = p_all[pos - 1]
                lg_row = lg_all[pos - 1]
                prob_v = float(pr_row[tid].item())
                surp_bits = float(-log_p_all[pos - 1, tid].item() / LN2)
                ent_bits = float(ent_all[pos - 1].item())
                nbytes = max(1, bl[tid]) if tid < len(bl) else 1
                rank = int((lg_row > lg_row[tid]).sum().item()) + 1
                prompt_tokens_meta.append(
                    {
                        "idx": len(prompt_tokens_meta),
                        "is_prompt": True,
                        "id": tid,
                        "text": _decode_tok_safe(bpe, tid),
                        "prob": round(prob_v, 5),
                        "surprisal_bits": round(surp_bits, 3),
                        "entropy_bits": round(ent_bits, 3),
                        "bpb": round(surp_bits / nbytes, 3),
                        "rank": rank,
                        "topk": _topk_list(pr_row, lg_row, bpe, k=8),
                    }
                )
    elif not has_soh:
        tid = int(ids[0])
        prompt_tokens_meta.append(
            {
                "idx": 0,
                "is_prompt": True,
                "id": tid,
                "text": _decode_tok_safe(bpe, tid),
                "prob": None,
                "surprisal_bits": None,
                "entropy_bits": None,
                "bpb": None,
                "rank": None,
                "topk": [],
            }
        )

    yield {"type": "prompt", "tokens": prompt_tokens_meta, "seed": used_seed, "prepend_soh": has_soh}

    # 2. Autoregressive generation with exact per-token stats + optional Prompt-CFG
    gen_ids: list[int] = []
    surp_list: list[float] = []
    ent_list: list[float] = []
    tot_nats = 0.0
    tot_bytes = 0
    stopped_reason = "max_tokens"

    for step in range(max_new_tokens):
        if stop_event is not None and stop_event.is_set():
            stopped_reason = "stopped"
            break
        win = ids[-ctx:]
        with amp_ctx:
            raw_logits = cache.step_window(model, win, last_only=True)[0, 0].float().cpu()

        # Optional Prompt CFG (blending conditional with unconditional continuation, both KV-cached)
        eff_logits = raw_logits
        if cfg != 1.0 and len(gen_ids) >= 3:
            u_win = ([soh] if has_soh else []) + gen_ids[-(ctx - 1) :]
            with amp_ctx:
                assert u_cache is not None
                u_logits = u_cache.step_window(model, u_win, last_only=True)[0, 0].float().cpu()
            eff_logits = cfg * F.log_softmax(raw_logits, dim=-1) + (1.0 - cfg) * F.log_softmax(u_logits, dim=-1)

        raw_log_p = F.log_softmax(raw_logits, dim=-1)
        raw_probs = raw_log_p.exp()
        ent_bits = float(-(raw_probs * raw_log_p).sum().item() / LN2)

        filt_logits = _apply_sampling_filters(
            eff_logits,
            ids,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            typical_p=typical_p,
            repeat_penalty=repeat_penalty,
            repeat_window=repeat_window,
            forbidden_ids=forbidden,
        )
        if temperature <= 0.0:
            nxt = int(filt_logits.argmax().item())
            samp_prob = 1.0
        else:
            samp_probs = F.softmax(filt_logits, dim=-1)
            nxt = int(torch.multinomial(samp_probs, 1, generator=gen).item())
            samp_prob = float(samp_probs[nxt].item())

        if eot is not None and nxt == eot:
            stopped_reason = "eot"
            break

        prob_raw = float(raw_probs[nxt].item())
        surp_nats = float(-raw_log_p[nxt].item())
        surp_bits = surp_nats / LN2
        nbytes = bl[nxt] if nxt < len(bl) else 1
        bpb_v = surp_bits / max(1, nbytes)
        rank = int((raw_logits > raw_logits[nxt]).sum().item()) + 1

        tot_nats += surp_nats
        tot_bytes += max(1, nbytes)
        surp_list.append(surp_bits)
        ent_list.append(ent_bits)

        tok_obj = {
            "idx": len(prompt_tokens_meta) + step,
            "is_prompt": False,
            "id": nxt,
            "text": _decode_tok_safe(bpe, nxt),
            "prob": round(prob_raw, 5),
            "sampled_prob": round(samp_prob, 5),
            "surprisal_bits": round(surp_bits, 3),
            "entropy_bits": round(ent_bits, 3),
            "bpb": round(bpb_v, 3),
            "rank": rank,
            "topk": _topk_list(raw_probs, raw_logits, bpe, k=10),
        }
        ids.append(nxt)
        gen_ids.append(nxt)
        yield {"type": "token", "token": tok_obj}

    gen_text = bpe.decode_text(gen_ids)
    lex = load_french_lexicon()
    tm = text_metrics(gen_text, gen_ids, lex)
    yield {
        "type": "done",
        "stopped_reason": stopped_reason,
        "generated_text": gen_text,
        "full_text": clean_prompt + gen_text,
        "stats": {
            "n_tokens": len(gen_ids),
            "mean_bpb": round(tot_nats / max(1, tot_bytes) / LN2, 4) if gen_ids else 0.0,
            "mean_entropy_bits": round(float(np.mean(ent_list)), 3) if ent_list else 0.0,
            "mean_surprisal_bits": round(float(np.mean(surp_list)), 3) if surp_list else 0.0,
            **tm,
        },
    }


def _normalize_chat_messages(
    messages: list[dict | tuple[str, str]],
    *,
    keep_thoughts: bool = True,
) -> list[tuple[str, str]]:
    """Flatten chat message payloads (including optional ``thought`` fields) into ``(role, content)`` pairs."""
    nfkc = NFKC()
    out: list[tuple[str, str]] = []
    for item in messages:
        if isinstance(item, dict):
            role = str(item.get("role", "")).strip().lower()
            content = nfkc(normalize_im_aliases(str(item.get("content", ""))))
            thought = nfkc(normalize_im_aliases(str(item.get("thought", "")))) if item.get("thought") else ""
        else:
            role = str(item[0]).strip().lower()
            content = nfkc(normalize_im_aliases(str(item[1])))
            thought = ""
        if not role:
            continue
        if role == "system":
            if content.strip():
                out.append(("system", content.strip()))
            continue
        if role == "thought":
            if keep_thoughts and content.strip():
                out.append(("thought", content.strip()))
            continue
        if role == "assistant" and keep_thoughts and thought.strip():
            out.append(("thought", thought.strip()))
        if content or role != "system":
            out.append((role, content))
    return out


def _stream_phase(
    model: Transformer,
    bpe: BPE,
    cache,
    ids: list[int],
    *,
    phase: str,
    max_new_tokens: int,
    stop_token_id: int | None,
    stop_reason_name: str,
    forbidden_ids: list[int],
    exclude_penalty_ids: set[int],
    temperature: float,
    top_k: int,
    top_p: float,
    typical_p: float | None,
    repeat_penalty: float,
    repeat_window: int,
    gen: torch.Generator,
    amp_ctx,
    ctx: int,
    bl: list[int],
    stop_sequences: list[str] | None = None,
    u_cache=None,
    cfg: float = 1.0,
    has_soh: bool = False,
    soh_id: int | None = None,
    stop_event: threading.Event | None = None,
    repeat_on_gen_only: bool = False,
    prepend_sep_nl: bool = False,
):
    """Stream one KV-cached generation phase with UTF-8 boundary & stop-sequence safety."""
    stop_seqs = [s for s in (stop_sequences or []) if isinstance(s, str) and len(s) > 0]
    hold = (max(len(s) for s in stop_seqs) - 1) if stop_seqs else 0

    gen_ids: list[int] = []
    ent_list: list[float] = []
    surp_list: list[float] = []
    tot_nats = 0.0
    tot_bytes = 0
    emitted_len = 0
    stopped_reason = "max_tokens"
    final_text = ""

    for _step in range(max_new_tokens):
        if stop_event is not None and stop_event.is_set():
            stopped_reason = "stopped"
            break
        win = ids[-ctx:]
        with amp_ctx:
            raw_logits = cache.step_window(model, win, last_only=True)[0, 0].float().cpu()

        eff_logits = raw_logits
        if cfg != 1.0 and u_cache is not None and len(gen_ids) >= 3:
            u_win = ([soh_id] if (has_soh and soh_id is not None) else []) + gen_ids[-(ctx - 1) :]
            with amp_ctx:
                u_logits = u_cache.step_window(model, u_win, last_only=True)[0, 0].float().cpu()
            eff_logits = cfg * F.log_softmax(raw_logits, dim=-1) + (1.0 - cfg) * F.log_softmax(u_logits, dim=-1)

        raw_log_p = F.log_softmax(raw_logits, dim=-1)
        raw_probs = raw_log_p.exp()
        ent_bits = float(-(raw_probs * raw_log_p).sum().item() / LN2)

        rep_hist = gen_ids if repeat_on_gen_only else ids
        filt_logits = _apply_sampling_filters(
            eff_logits,
            rep_hist,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            typical_p=typical_p,
            repeat_penalty=repeat_penalty,
            repeat_window=repeat_window,
            forbidden_ids=forbidden_ids,
            exclude_penalty_ids=exclude_penalty_ids,
        )
        if temperature <= 0.0:
            nxt = int(filt_logits.argmax().item())
        else:
            samp_probs = F.softmax(filt_logits, dim=-1)
            nxt = int(torch.multinomial(samp_probs, 1, generator=gen).item())

        if stop_token_id is not None and nxt == stop_token_id:
            stopped_reason = stop_reason_name
            break

        prob_raw = float(raw_probs[nxt].item())
        surp_nats = float(-raw_log_p[nxt].item())
        surp_bits = surp_nats / LN2
        nbytes = bl[nxt] if nxt < len(bl) else 1
        bpb_v = surp_bits / max(1, nbytes)

        tot_nats += surp_nats
        tot_bytes += max(1, nbytes)
        surp_list.append(surp_bits)
        ent_list.append(ent_bits)

        ids.append(nxt)
        gen_ids.append(nxt)

        decoded = bpe.decode_text(gen_ids)
        vis = ("\n" + decoded) if (prepend_sep_nl and decoded and not decoded.startswith(("\n", " ", "\t"))) else decoded

        if stop_seqs:
            hit_pos = None
            for seq in stop_seqs:
                p = vis.find(seq)
                if p != -1 and (hit_pos is None or p < hit_pos):
                    hit_pos = p
            if hit_pos is not None:
                final_text = vis[:hit_pos]
                if len(final_text) > emitted_len:
                    yield {
                        "type": "delta",
                        "phase": phase,
                        "id": nxt,
                        "text": final_text[emitted_len:],
                        "n_tokens": len(gen_ids),
                        "prob": round(prob_raw, 5),
                        "entropy_bits": round(ent_bits, 3),
                        "bpb": round(bpb_v, 3),
                    }
                    emitted_len = len(final_text)
                stopped_reason = "stop_sequence"
                break

        limit = len(vis)
        while limit > emitted_len and vis[limit - 1] == "\ufffd":
            limit -= 1
        if hold > 0:
            limit = min(limit, max(emitted_len, len(vis) - hold))
        delta = vis[emitted_len:limit]
        emitted_len = limit

        yield {
            "type": "delta",
            "phase": phase,
            "id": nxt,
            "text": delta,
            "n_tokens": len(gen_ids),
            "prob": round(prob_raw, 5),
            "entropy_bits": round(ent_bits, 3),
            "bpb": round(bpb_v, 3),
        }

    if stopped_reason != "stop_sequence":
        decoded = bpe.decode_text(gen_ids)
        final_text = (
            ("\n" + decoded)
            if (prepend_sep_nl and decoded and not decoded.startswith(("\n", " ", "\t")))
            else decoded
        )
        if len(final_text) > emitted_len:
            yield {
                "type": "delta",
                "phase": phase,
                "id": None,
                "text": final_text[emitted_len:],
                "n_tokens": len(gen_ids),
                "prob": None,
                "entropy_bits": None,
                "bpb": None,
            }

    return {
        "ids": gen_ids,
        "text": final_text,
        "stopped_reason": stopped_reason,
        "tot_nats": tot_nats,
        "tot_bytes": tot_bytes,
        "ent_list": ent_list,
        "surp_list": surp_list,
    }


@torch.no_grad()
def stream_complete_raw(
    model: Transformer,
    bpe: BPE,
    prompt: str,
    *,
    thinking: bool = False,
    max_new_tokens: int = 200,
    max_thought_tokens: int = 128,
    temperature: float = 0.75,
    top_p: float = 0.90,
    top_k: int = 0,
    typical_p: float | None = None,
    repeat_penalty: float = 1.0,
    repeat_window: int = 48,
    cfg: float = 1.0,
    seed: int | None = None,
    prepend_soh: bool = True,
    stop_sequences: list[str] | None = None,
    stop_event: threading.Event | None = None,
) -> Iterator[dict]:
    """Stream raw text completion with optional ``<|STX|>thought...<|ETX|>`` thinking phase."""
    model.eval()
    device = next(model.parameters()).device
    ctx = int(model.context_size.item())
    bl = bpe.token_byte_lengths()
    soh = bpe.token_to_id("<|SOH|>")
    eot = bpe.token_to_id("<|EOT|>")
    nul = bpe.token_to_id("<|NUL|>")
    stx = bpe.token_to_id(STX_TOKEN)
    etx = bpe.token_to_id(ETX_TOKEN)

    if thinking and (stx is None or etx is None):
        raise ValueError("Thinking mode requires <|STX|> and <|ETX|> special tokens in the tokenizer.")

    clean_prompt = NFKC()(normalize_im_aliases(prompt))
    prompt_ids = list(bpe.encode_text(clean_prompt))
    has_soh = prepend_soh and soh is not None and (not prompt_ids or prompt_ids[0] != soh)
    ids = ([soh] if has_soh else []) + prompt_ids
    if not ids:
        if soh is not None:
            ids = [soh]
            has_soh = True
        else:
            raise ValueError("Prompt cannot be empty when tokenizer lacks <|SOH|>.")
    prompt_tok_count = len(ids)

    gen = torch.Generator(device="cpu")
    used_seed = int(seed) if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
    gen.manual_seed(used_seed)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    cache = model.make_kv_cache(1, max_seq_len=ctx, device=device)
    u_cache = model.make_kv_cache(1, max_seq_len=ctx, device=device) if (cfg != 1.0 and not thinking) else None

    wire_prompt = (f"<|SOH|>{clean_prompt}" if has_soh else clean_prompt)
    yield {
        "type": "start",
        "mode": "raw",
        "thinking": bool(thinking),
        "seed": used_seed,
        "prompt_tokens": prompt_tok_count,
        "context_size": ctx,
        "prepend_soh": has_soh,
        "wire_prompt": wire_prompt,
    }

    thought_text = ""
    thought_ids: list[int] = []
    thought_reason: str | None = None
    needs_sep_nl = False

    if thinking:
        assert stx is not None and etx is not None
        needs_sep_nl = bool(clean_prompt) and not clean_prompt.endswith("\n")
        th_bridge = f"{STX_TOKEN}thought\n" if not needs_sep_nl else f"\n{STX_TOKEN}thought\n"
        ids.extend(bpe.encode_text(th_bridge))
        wire_prompt += th_bridge

        yield {"type": "phase", "phase": "thought"}
        th_forbid = [tid for tid in (nul, soh, stx, eot) if tid is not None]
        th_res = yield from _stream_phase(
            model,
            bpe,
            cache,
            ids,
            phase="thought",
            max_new_tokens=max_thought_tokens,
            stop_token_id=etx,
            stop_reason_name="etx",
            forbidden_ids=th_forbid,
            exclude_penalty_ids={etx},
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            typical_p=typical_p,
            repeat_penalty=repeat_penalty,
            repeat_window=repeat_window,
            gen=gen,
            amp_ctx=amp_ctx,
            ctx=ctx,
            bl=bl,
            stop_event=stop_event,
            repeat_on_gen_only=True,
        )
        thought_ids = th_res["ids"]
        thought_text = th_res["text"].strip()
        thought_reason = th_res["stopped_reason"]
        yield {
            "type": "phase_done",
            "phase": "thought",
            "text": thought_text,
            "n_tokens": len(thought_ids),
            "stopped_reason": thought_reason,
        }

        if thought_reason == "stopped":
            yield {
                "type": "done",
                "mode": "raw",
                "stopped_reason": "stopped",
                "stopped_etx": False,
                "thought": thought_text,
                "text": "",
                "full_text": clean_prompt,
                "wire_prompt": wire_prompt + thought_text,
                "stats": {
                    "n_tokens": 0,
                    "n_thought_tokens": len(thought_ids),
                    "prompt_tokens": prompt_tok_count,
                    "total_tokens": len(ids),
                    "context_size": ctx,
                    "mean_bpb": 0.0,
                    "mean_entropy_bits": round(float(np.mean(th_res["ent_list"])), 3) if th_res["ent_list"] else 0.0,
                    "mean_surprisal_bits": round(float(np.mean(th_res["surp_list"])), 3) if th_res["surp_list"] else 0.0,
                },
            }
            return

        # Close thought block on the same KV+Canon cache and resume raw prose
        close_bridge = f"{ETX_TOKEN}\n"
        ids.extend([etx] + bpe.encode_text("\n"))
        wire_prompt += th_res["text"] + close_bridge

    yield {"type": "phase", "phase": "text"}
    txt_forbid = [tid for tid in (nul, soh, stx, etx) if tid is not None]
    excl_pen = {tid for tid in (eot, etx) if tid is not None}
    txt_res = yield from _stream_phase(
        model,
        bpe,
        cache,
        ids,
        phase="text",
        max_new_tokens=max_new_tokens,
        stop_token_id=eot,
        stop_reason_name="eot",
        forbidden_ids=txt_forbid,
        exclude_penalty_ids=excl_pen,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        typical_p=typical_p,
        repeat_penalty=repeat_penalty,
        repeat_window=repeat_window,
        gen=gen,
        amp_ctx=amp_ctx,
        ctx=ctx,
        bl=bl,
        stop_sequences=stop_sequences,
        u_cache=u_cache,
        cfg=cfg,
        has_soh=has_soh,
        soh_id=soh,
        stop_event=stop_event,
        repeat_on_gen_only=False,
        prepend_sep_nl=needs_sep_nl,
    )

    gen_ids = txt_res["ids"]
    gen_text = txt_res["text"]
    full_text = clean_prompt + gen_text
    wire_final = wire_prompt + gen_text.lstrip("\n") if needs_sep_nl else wire_prompt + gen_text
    yield {
        "type": "done",
        "mode": "raw",
        "stopped_reason": txt_res["stopped_reason"],
        "stopped_etx": False,
        "thought": thought_text,
        "thought_stopped_reason": thought_reason,
        "text": gen_text,
        "full_text": full_text,
        "wire_prompt": wire_final,
        "stats": {
            "n_tokens": len(gen_ids),
            "n_thought_tokens": len(thought_ids),
            "prompt_tokens": prompt_tok_count,
            "total_tokens": len(ids),
            "context_size": ctx,
            "mean_bpb": round(txt_res["tot_nats"] / max(1, txt_res["tot_bytes"]) / LN2, 4) if gen_ids else 0.0,
            "mean_entropy_bits": round(float(np.mean(txt_res["ent_list"])), 3) if txt_res["ent_list"] else 0.0,
            "mean_surprisal_bits": round(float(np.mean(txt_res["surp_list"])), 3) if txt_res["surp_list"] else 0.0,
        },
    }


@torch.no_grad()
def stream_chat_complete(
    model: Transformer,
    bpe: BPE,
    messages: list[dict | tuple[str, str]],
    *,
    thinking: bool = False,
    max_new_tokens: int = 200,
    max_thought_tokens: int = 128,
    temperature: float = 0.72,
    top_p: float = 0.90,
    top_k: int = 0,
    typical_p: float | None = None,
    repeat_penalty: float = 1.0,
    repeat_window: int = 48,
    assistant_role: str = "assistant",
    keep_thoughts: bool = True,
    seed: int | None = None,
    stop_event: threading.Event | None = None,
) -> Iterator[dict]:
    """Stream one ChatML (``<|STX|>role\\n...<|ETX|>``) turn with optional single-cache ``thought`` CoT."""
    model.eval()
    device = next(model.parameters()).device
    ctx = int(model.context_size.item())
    bl = bpe.token_byte_lengths()
    tids = get_chatml_token_ids(bpe)
    etx_id = tids["etx"]
    forbidden = [tids["nul"], tids["soh"], tids["stx"], tids["eot"]]

    norm_msgs = _normalize_chat_messages(messages, keep_thoughts=keep_thoughts)
    if not norm_msgs:
        raise ValueError("Provide at least one chat message.")

    role_clean = (assistant_role or "assistant").strip() or "assistant"
    first_role = "thought" if thinking else role_clean
    reserve = min(
        (max_thought_tokens + max_new_tokens) if thinking else max_new_tokens,
        max(16, int(ctx * 0.75)),
    )
    prompt_budget = max(16, ctx - reserve)

    ids = encode_chatml_messages(
        bpe,
        norm_msgs,
        add_generation_prompt=True,
        assistant_role=first_role,
        max_tokens=prompt_budget,
    )
    prompt_tok_count = len(ids)
    wire_prompt = format_chatml(norm_msgs, add_generation_prompt=True, assistant_role=first_role)

    gen = torch.Generator(device="cpu")
    used_seed = int(seed) if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
    gen.manual_seed(used_seed)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    cache = model.make_kv_cache(1, max_seq_len=ctx, device=device)

    yield {
        "type": "start",
        "mode": "chat",
        "thinking": bool(thinking),
        "seed": used_seed,
        "prompt_tokens": prompt_tok_count,
        "context_size": ctx,
        "assistant_role": role_clean,
        "wire_prompt": wire_prompt,
    }

    thought_text = ""
    thought_ids: list[int] = []
    thought_reason: str | None = None

    if thinking:
        yield {"type": "phase", "phase": "thought"}
        th_res = yield from _stream_phase(
            model,
            bpe,
            cache,
            ids,
            phase="thought",
            max_new_tokens=max_thought_tokens,
            stop_token_id=etx_id,
            stop_reason_name="etx",
            forbidden_ids=forbidden,
            exclude_penalty_ids={etx_id},
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            typical_p=typical_p,
            repeat_penalty=repeat_penalty,
            repeat_window=repeat_window,
            gen=gen,
            amp_ctx=amp_ctx,
            ctx=ctx,
            bl=bl,
            stop_event=stop_event,
            repeat_on_gen_only=True,
        )
        thought_ids = th_res["ids"]
        thought_text = th_res["text"].strip()
        thought_reason = th_res["stopped_reason"]
        yield {
            "type": "phase_done",
            "phase": "thought",
            "text": thought_text,
            "n_tokens": len(thought_ids),
            "stopped_reason": thought_reason,
        }

        if thought_reason == "stopped":
            yield {
                "type": "done",
                "mode": "chat",
                "stopped_reason": "stopped",
                "stopped_etx": False,
                "thought": thought_text,
                "thought_stopped_reason": thought_reason,
                "text": "",
                "raw_text": "",
                "wire_prompt": wire_prompt + th_res["text"],
                "stats": {
                    "n_tokens": 0,
                    "n_thought_tokens": len(thought_ids),
                    "prompt_tokens": prompt_tok_count,
                    "total_tokens": len(ids),
                    "context_size": ctx,
                    "mean_bpb": 0.0,
                    "mean_entropy_bits": round(float(np.mean(th_res["ent_list"])), 3) if th_res["ent_list"] else 0.0,
                    "mean_surprisal_bits": round(float(np.mean(th_res["surp_list"])), 3) if th_res["surp_list"] else 0.0,
                },
            }
            return

        # Bridge thought -> assistant turn on the exact same KV+Canon cache (zero re-prefill!)
        bridge_str = f"{ETX_TOKEN}\n{STX_TOKEN}{role_clean}\n"
        ids.extend([etx_id] + bpe.encode_text(f"\n{STX_TOKEN}{role_clean}\n"))
        wire_prompt += th_res["text"] + bridge_str

    yield {"type": "phase", "phase": "text"}
    rep_res = yield from _stream_phase(
        model,
        bpe,
        cache,
        ids,
        phase="text",
        max_new_tokens=max_new_tokens,
        stop_token_id=etx_id,
        stop_reason_name="etx",
        forbidden_ids=forbidden,
        exclude_penalty_ids={etx_id},
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        typical_p=typical_p,
        repeat_penalty=repeat_penalty,
        repeat_window=repeat_window,
        gen=gen,
        amp_ctx=amp_ctx,
        ctx=ctx,
        bl=bl,
        stop_event=stop_event,
        repeat_on_gen_only=True,
    )

    rep_ids = rep_res["ids"]
    raw_reply = rep_res["text"]
    reply_text = raw_reply.strip()
    stopped_etx = rep_res["stopped_reason"] == "etx"
    wire_final = wire_prompt + raw_reply + (ETX_TOKEN if stopped_etx else "")

    yield {
        "type": "done",
        "mode": "chat",
        "stopped_reason": rep_res["stopped_reason"],
        "stopped_etx": stopped_etx,
        "thought": thought_text,
        "thought_stopped_reason": thought_reason,
        "text": reply_text,
        "raw_text": raw_reply,
        "wire_prompt": wire_final,
        "stats": {
            "n_tokens": len(rep_ids),
            "n_thought_tokens": len(thought_ids),
            "prompt_tokens": prompt_tok_count,
            "total_tokens": len(ids),
            "context_size": ctx,
            "mean_bpb": round(rep_res["tot_nats"] / max(1, rep_res["tot_bytes"]) / LN2, 4) if rep_ids else 0.0,
            "mean_entropy_bits": round(float(np.mean(rep_res["ent_list"])), 3) if rep_res["ent_list"] else 0.0,
            "mean_surprisal_bits": round(float(np.mean(rep_res["surp_list"])), 3) if rep_res["surp_list"] else 0.0,
        },
    }


def _summarize_head_attention(aw_h: np.ndarray, has_soh: bool) -> dict:
    """Compute behavior fingerprint (sink/prev/self/local/long%, entropy, role, top links) for one head."""
    t_len = int(aw_h.shape[0])
    if t_len <= 1:
        return {
            "sink_pct": 100.0,
            "self_pct": 100.0,
            "prev_pct": 0.0,
            "local_pct": 0.0,
            "long_pct": 0.0,
            "entropy_bits": 0.0,
            "mean_dist": 0.0,
            "role": "Self",
            "top_links": [],
        }

    # Evaluate over rows i >= 1 (row 0 trivially attends 100% to pos 0)
    rows = aw_h[1:]  # (T-1, T)
    sink = float(rows[:, 0].mean() * 100.0)
    diag = np.diag(aw_h)[1:]
    self_pct = float(diag.mean() * 100.0)
    prev_start = 2 if (has_soh and t_len > 2) else 1
    prev_vals = np.array([aw_h[i, i - 1] for i in range(prev_start, t_len)], dtype=np.float64)
    prev_pct = float(prev_vals.mean() * 100.0) if len(prev_vals) else 0.0

    k_start = 1 if has_soh else 0
    local_acc, long_acc, dist_acc, w_acc = 0.0, 0.0, 0.0, 0.0
    n_rows = max(1, t_len - 1)
    for i in range(1, t_len):
        for j in range(k_start, i + 1):
            w = float(aw_h[i, j])
            d = i - j
            if 1 <= d <= 4:
                local_acc += w
            elif d >= 5:
                long_acc += w
            dist_acc += d * w
            w_acc += w

    local_pct = float(local_acc / n_rows * 100.0)
    long_pct = float(long_acc / n_rows * 100.0)
    mean_dist = float(dist_acc / max(w_acc, 1e-8))

    p_clip = np.clip(rows, 1e-12, 1.0)
    ent_bits = float((-(rows * np.log(p_clip)).sum(axis=-1) / LN2).mean())

    # Top non-BOS, non-self (when possible) strongest links across the prompt
    cands = []
    for i in range(1, t_len):
        for j in range(k_start, i):
            w = float(aw_h[i, j])
            if w >= 0.08:
                cands.append((w, i, j))
    if not cands:
        for i in range(1, t_len):
            j = int(np.argmax(aw_h[i, : i + 1]))
            cands.append((float(aw_h[i, j]), i, j))
    cands.sort(reverse=True)
    top_links = [{"q": q, "k": k, "w": round(w, 3)} for w, q, k in cands[:6]]

    if sink >= 55.0:
        role = "BOS sink"
    elif prev_pct >= 38.0:
        role = "Prev-tok"
    elif self_pct >= 40.0:
        role = "Self"
    elif long_pct >= 25.0:
        role = "Long-range"
    elif local_pct >= 45.0:
        role = "Local"
    elif ent_bits <= 1.8:
        role = "Focused"
    else:
        role = "Mixed"

    return {
        "sink_pct": round(sink, 1),
        "self_pct": round(self_pct, 1),
        "prev_pct": round(prev_pct, 1),
        "local_pct": round(local_pct, 1),
        "long_pct": round(long_pct, 1),
        "entropy_bits": round(ent_bits, 2),
        "mean_dist": round(mean_dist, 1),
        "role": role,
        "top_links": top_links,
    }


@torch.no_grad()
def trace_prompt_xray(
    model: Transformer,
    bpe: BPE,
    text: str,
    *,
    query_pos: int | None = None,
    prepend_soh: bool = True,
    topk_lens: int = 5,
    max_matrix_len: int = 128,
) -> dict:
    """Single-forward mechanistic X-ray of a prompt at any chosen token position.

    Returns:
      - ``tokens``: per-token surprisal, entropy, UTF-8 BPB, prob, top-1 prediction
      - ``query_pos``: active inspected position (defaults to last token)
      - ``attn_weights``: ``[L][H][query_pos+1]`` outgoing attention distribution at ``query_pos``
      - ``attn_matrix``: ``[L][H]`` compact lower-triangular causal attention matrices
      - ``attn_matrix_offset``: starting token index of ``attn_matrix`` (0 when ``seq_len <= max_matrix_len``)
      - ``head_stats``: ``[L][H]`` behavior fingerprints (sink/prev/self/local/long%, entropy, role, top links)
      - ``head_out_norms``: ``[L][H]`` weighted L2 norm of each head's residual output at ``query_pos``
      - ``qwen_gates``: ``[L][H]`` mean ``sigmoid(g)`` at ``query_pos`` (or ``None``)
      - ``post_gates``: ``[L][H]`` mean ``sigmoid(att @ W_go + b_go)`` at ``query_pos`` (or ``None``)
      - ``logit_lens``: exact cumulative sublayer predictions (`emb`, `L0.SA`, `L0.MLP`, ...)
      - ``sublayer_norms``: weighted L2 norms of `emb`, `L*.SA`, `L*.MLP` at ``query_pos``
      - ``next_topk``: top-12 next-token probabilities at ``query_pos``
    """
    model.eval()
    device = next(model.parameters()).device
    ctx = int(model.context_size.item())
    bl = bpe.token_byte_lengths()
    soh = bpe.token_to_id("<|SOH|>")
    clean = NFKC()(text)
    raw_ids = list(bpe.encode_text(clean))
    has_soh = prepend_soh and soh is not None and (not raw_ids or raw_ids[0] != soh)
    ids = (([soh] if has_soh else []) + raw_ids)[-ctx:]
    if not ids:
        ids = [soh] if soh is not None else [0]
    seq_len = len(ids)
    q_idx = (seq_len - 1) if query_pos is None else max(0, min(seq_len - 1, int(query_pos)))
    mat_off = max(0, seq_len - max_matrix_len)

    d_model = int(model.token_embedding.hidden_size)
    n_l = len(model.transformer_blocks)
    attn_out: list[list[list[float]]] = [[] for _ in range(n_l)]
    attn_matrix: list[list[list[list[float]]]] = [[] for _ in range(n_l)]
    head_stats: list[list[dict]] = [[] for _ in range(n_l)]
    head_out_norms: list[list[float]] = [[] for _ in range(n_l)]
    sg_out: list[list[float]] | None = [[] for _ in range(n_l)] if model.gate_mode == "elementwise" else None
    sp_out: list[list[float]] | None = [[] for _ in range(n_l)] if model.post_gate == "feat64" else None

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

                aw_cpu = aw[0].detach().cpu().numpy()  # (nh, l, l)
                attn_out[layer_idx] = [
                    [round(float(w), 4) for w in aw_cpu[hi, q_idx, : q_idx + 1].tolist()]
                    for hi in range(nh)
                ]
                sub_len = l - mat_off
                attn_matrix[layer_idx] = [
                    [
                        [round(float(w), 3) for w in aw_cpu[hi, mat_off + r, mat_off : mat_off + r + 1].tolist()]
                        for r in range(sub_len)
                    ]
                    for hi in range(nh)
                ]
                head_stats[layer_idx] = [_summarize_head_attention(aw_cpu[hi], has_soh) for hi in range(nh)]

                # Per-head residual output norm at q_idx: ||Wo[:, h, :] @ gated[0, h, q_idx, :]||
                wo = mod.fc.weight.detach().float().view(d_model, nh, hdv)
                h_norms = [
                    round(float(torch.matmul(wo[:, hi, :], gated[0, hi, q_idx, :].float()).norm().item()), 3)
                    for hi in range(nh)
                ]
                head_out_norms[layer_idx] = h_norms

                if sg is not None and sg_out is not None:
                    sg_out[layer_idx] = [round(float(v), 4) for v in sg[0, :, q_idx, :].float().mean(-1).detach().cpu().tolist()]
                if sp is not None and sp_out is not None:
                    sp_out[layer_idx] = [round(float(v), 4) for v in sp[0, :, q_idx, :].float().mean(-1).detach().cpu().tolist()]

                return mod.fc(gated.permute(0, 2, 1, 3).contiguous().reshape(b, l, nh * hdv))

            return wrapped

        sa.forward = make_sa(li, sa)

    inp = torch.tensor([ids], dtype=torch.long, device=device)
    try:
        slots, _h_fin, logits = forward_decomposed(model, inp)
    finally:
        for sa, f in orig_fwds:
            sa.forward = f

    lg = logits[0].float().cpu()  # (L, V)
    log_p = F.log_softmax(lg, dim=-1)
    probs = log_p.exp()
    ent = -(probs * log_p).sum(dim=-1) / LN2

    tokens = []
    for i, tid in enumerate(ids):
        tok_txt = "<|SOH|>" if (has_soh and i == 0) else _decode_tok_safe(bpe, tid)
        if i == 0:
            tokens.append(
                {
                    "pos": 0,
                    "id": int(tid),
                    "text": tok_txt,
                    "is_special": bool(has_soh),
                    "prob": None,
                    "surprisal_bits": None,
                    "entropy_bits": round(float(ent[0].item()), 3),
                    "bpb": None,
                }
            )
        else:
            surp = float(-log_p[i - 1, tid].item() / LN2)
            nb = max(1, bl[tid]) if tid < len(bl) else 1
            tokens.append(
                {
                    "pos": i,
                    "id": int(tid),
                    "text": tok_txt,
                    "is_special": False,
                    "prob": round(float(probs[i - 1, tid].item()), 5),
                    "surprisal_bits": round(surp, 3),
                    "entropy_bits": round(float(ent[i].item()), 3),
                    "bpb": round(surp / nb, 3),
                }
            )

    # Exact running Logit Lens + weighted sublayer norms at q_idx
    w_u = model.token_embedding.unembed.weight.detach().float()
    b_u = model.token_embedding.unembed.bias.detach().float() if model.token_embedding.unembed.bias is not None else None
    cum_h = torch.zeros(model.token_embedding.hidden_size, device=device, dtype=torch.float32)
    logit_lens = []
    sublayer_norms = []
    next_tid = int(ids[q_idx + 1]) if q_idx + 1 < seq_len else None

    for sname, alpha, vec in slots:
        contrib = alpha * vec[0, q_idx]
        cum_h = cum_h + contrib
        lg_c = w_u @ cum_h + (b_u if b_u is not None else 0.0)
        lp_c = F.log_softmax(lg_c, dim=-1)
        p_c = lp_c.exp()
        ent_c = float(-(p_c * lp_c).sum().item() / LN2)
        tk = torch.topk(p_c, k=min(topk_lens, p_c.numel()))
        logit_lens.append(
            {
                "sublayer": sname,
                "alpha": round(alpha, 4),
                "entropy_bits": round(ent_c, 3),
                "p_actual_next": round(float(p_c[next_tid].item()), 5) if next_tid is not None else None,
                "top": [
                    {"id": int(idx.item()), "text": _decode_tok_safe(bpe, int(idx.item())), "prob": round(float(pv.item()), 4)}
                    for pv, idx in zip(tk.values, tk.indices)
                ],
            }
        )
        sublayer_norms.append(
            {
                "sublayer": sname,
                "alpha": round(alpha, 4),
                "norm": round(float(contrib.norm().item()), 3),
                "cum_norm": round(float(cum_h.norm().item()), 3),
            }
        )

    # Also return full dense_alphas matrix if dense_residual for routing visualization
    return {
        "seq_len": seq_len,
        "query_pos": q_idx,
        "has_soh": has_soh,
        "actual_next": {"id": next_tid, "text": _decode_tok_safe(bpe, next_tid)} if next_tid is not None else None,
        "tokens": tokens,
        "num_layers": n_l,
        "num_heads": int(model.transformer_blocks[0].sa.num_heads),
        "attn_weights": attn_out,
        "attn_matrix": attn_matrix,
        "attn_matrix_offset": mat_off,
        "head_stats": head_stats,
        "head_out_norms": head_out_norms,
        "qwen_gates": sg_out,
        "post_gates": sp_out,
        "logit_lens": logit_lens,
        "sublayer_norms": sublayer_norms,
        "next_topk": _topk_list(probs[q_idx], lg[q_idx], bpe, k=12),
    }


def dense_routing_matrix(model: Transformer) -> dict | None:
    """Return full lower-triangular ``dense_alphas`` matrix for heatmap visualization."""
    if not model.dense_residual or model.dense_alphas is None:
        return None
    n_l = len(model.transformer_blocks)
    src_labels = ["emb"] + [item for i in range(n_l) for item in (f"L{i}.SA", f"L{i}.MLP")]
    dst_labels = [item for i in range(n_l) for item in (f"→L{i}.SA", f"→L{i}.MLP")] + ["→Out"]
    rows = []
    for alpha in model.dense_alphas:
        vals = [round(float(v), 4) for v in alpha.detach().float().cpu().tolist()]
        rows.append(vals)
    return {"src_labels": src_labels, "dst_labels": dst_labels, "rows": rows}


def probes_catalog() -> dict:
    """Return full metadata catalog for Soul Probes v2 (40 pairs, 80 char/turn pairs, 60 open, 8 vibe, 8 dialogues)."""
    axis_to_stage = {ax: st for st, axes in CHAR_STAGES.items() for ax in axes}
    return {
        "minimal_pairs": [
            {"idx": i, "axis": ax, "label": lbl, "prompt": pr, "goods": g, "bads": b}
            for i, (ax, lbl, pr, g, b) in enumerate(MINIMAL_PAIRS)
        ],
        "char_pairs": [
            {
                "idx": i,
                "axis": p.axis,
                "axis_short": CHAR_AXIS_SHORT[p.axis],
                "stage": axis_to_stage[p.axis],
                "label": p.label,
                "same_gender": p.same_gender,
                "prompt_a": p.prompt_a,
                "prompt_b": p.prompt_b,
                "cand_a": p.cand_a,
                "cand_b": p.cand_b,
            }
            for i, p in enumerate(CHAR_PAIRS)
        ],
        "char_axes_order": list(CHAR_AXES_ORDER),
        "char_stages": {st: list(axes) for st, axes in CHAR_STAGES.items()},
        "dialogue_scenes": [
            {"idx": i, "tag": sc.tag, "char_a": sc.char_a, "char_b": sc.char_b, "prompt": sc.prompt}
            for i, sc in enumerate(DIALOGUE_SCENES)
        ],
        "open_suites": {
            suite: [{"idx": i, "label": lbl, "prompt": pr} for i, (lbl, pr) in enumerate(items)]
            for suite, items in PROBE_SUITES.items()
        },
        "vibe_prompts": [{"idx": i, "tag": tag, "prompt": pr} for i, (tag, pr) in enumerate(VIBE_PROMPTS)],
        "prompt_presets": PROMPT_PRESETS,
        "dla_presets": DLA_PRESETS,
        "chat_system_presets": CHAT_SYSTEM_PRESETS,
        "chat_starters": CHAT_STARTERS,
        "references": load_reference_scores(),
    }


def run_single_open_probe(
    model: Transformer,
    bpe: BPE,
    suite: str,
    idx: int | None = None,
    *,
    max_new_tokens: int = 104,
    temperature: float = 0.78,
    top_p: float = 0.90,
    seed: int = 2026,
) -> list[dict]:
    """Run one open-ended probe or an entire suite and return metric-annotated items."""
    if suite not in PROBE_SUITES:
        raise ValueError(f"Unknown suite {suite!r}")
    lex = load_french_lexicon()
    items = PROBE_SUITES[suite]
    targets = [(idx, items[idx])] if idx is not None else list(enumerate(items))
    out = []
    for i, (label, prompt) in targets:
        cont, gids = generate_continuation(
            model,
            bpe,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed + i,
            return_ids=True,
        )
        tm = text_metrics(cont, gids, lex)
        out.append({"suite": suite, "idx": i, "label": label, "prompt": prompt, "continuation": cont, **tm})
    return out


def run_vibe_subset(
    model: Transformer,
    bpe: BPE,
    indices: list[int] | None = None,
    *,
    max_new_tokens: int = 200,
    include_greedy: bool = True,
) -> dict:
    """Run selected (or all 8) narrative/dialogue vibe scenes + optional 2 greedy anti-loop checks."""
    lex = load_french_lexicon()
    chosen = list(range(len(VIBE_PROMPTS))) if not indices else [i for i in indices if 0 <= i < len(VIBE_PROMPTS)]
    scenes = []
    for i in chosen:
        tag, prompt = VIBE_PROMPTS[i]
        cont, gids = generate_continuation(
            model,
            bpe,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.80,
            top_p=0.92,
            seed=4200 + i,
            return_ids=True,
        )
        tm = text_metrics(cont, gids, lex)
        scenes.append({"idx": i, "tag": tag, "mode": "T=0.80 p=0.92", "prompt": prompt, "continuation": cont, **tm})

    greedy = []
    if include_greedy:
        for i in chosen[:2]:
            tag, prompt = VIBE_PROMPTS[i]
            cont, gids = generate_continuation(
                model,
                bpe,
                prompt,
                max_new_tokens=min(160, max_new_tokens),
                temperature=0.0,
                top_p=1.0,
                seed=4200 + i,
                return_ids=True,
            )
            tm = text_metrics(cont, gids, lex)
            greedy.append({"idx": i, "tag": tag, "mode": "GREEDY T=0.0", "prompt": prompt, "continuation": cont, **tm})

    return {
        "scenes": scenes,
        "greedy": greedy,
        "summary": {
            "mean_rep4_pct": round(float(np.mean([s["rep4_pct"] for s in scenes])), 2) if scenes else 0.0,
            "mean_dist3": round(float(np.mean([s["dist3"] for s in scenes])), 3) if scenes else 0.0,
            "mean_nw4_pct": round(float(np.mean([s["nw4_pct"] for s in scenes])), 2) if scenes else 0.0,
            "greedy_mean_rep4_pct": round(float(np.mean([s["rep4_pct"] for s in greedy])), 2) if greedy else 0.0,
        },
    }


def run_dialogue_subset(
    model: Transformer,
    bpe: BPE,
    indices: list[int] | None = None,
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.75,
    top_p: float = 0.90,
    seed: int = 5100,
) -> dict:
    """Run selected (or all 8) 2-character ``Nom :`` multi-turn dialogue rollouts."""
    lex = load_french_lexicon()
    chosen = list(range(len(DIALOGUE_SCENES))) if not indices else [i for i in indices if 0 <= i < len(DIALOGUE_SCENES)]
    scenes = []
    for i in chosen:
        sc = DIALOGUE_SCENES[i]
        cont, gids = generate_continuation(
            model,
            bpe,
            sc.prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed + i,
            return_ids=True,
        )
        met = analyze_dialogue_rollout(sc, cont, gids, lex)
        scenes.append({"idx": i, "prompt": sc.prompt, "continuation": cont, **met})

    tot_self = sum(r["vocative_self"] for r in scenes)
    tot_other = sum(r["vocative_other"] for r in scenes)
    return {
        "scenes": scenes,
        "summary": {
            "n_scenes": len(scenes),
            "mean_gen_turns": round(float(np.mean([r["n_gen_turns"] for r in scenes])), 2) if scenes else 0.0,
            "mean_alt_rate_pct": round(float(np.mean([r["alt_rate_pct"] for r in scenes])), 1) if scenes else 0.0,
            "mean_cast_fidelity_pct": round(float(np.mean([r["cast_fidelity_pct"] for r in scenes])), 1) if scenes else 0.0,
            "mean_clean_alt_pct": round(float(np.mean([r["clean_alt_pct"] for r in scenes])), 1) if scenes else 0.0,
            "vocative_self_total": tot_self,
            "vocative_other_total": tot_other,
            "mean_rep4_pct": round(float(np.mean([r["rep4_pct"] for r in scenes])), 2) if scenes else 0.0,
            "mean_nw4_pct": round(float(np.mean([r["nw4_pct"] for r in scenes])), 2) if scenes else 0.0,
        },
    }


def run_eval_split(
    model: Transformer,
    bpe: BPE,
    split: str = "ev512",
    *,
    batch_size: int = 8,
) -> dict:
    """Run canonical ``ev512`` or ``ev2048`` BPB + calibration evaluation."""
    data = load_eval_split(split)
    device = next(model.parameters()).device
    res = eval_papote_calibration(model, data, bpe, device, batch_size=batch_size)
    # Trim bulky per-chunk arrays for fast JSON UI rendering
    return {k: v for k, v in res.items() if k not in ("chunk_nats", "chunk_ent", "chunk_bytes", "srcs")}


def run_mech_on_eval(
    model: Transformer,
    bpe: BPE,
    kind: str,
    *,
    max_chunks: int = 12,
    batch_size: int = 4,
) -> dict:
    """Run ``norms`` or ``rope`` mechanistic diagnostics on locked ``ev512`` clean3 chunks."""
    ev512 = load_eval_split("ev512")
    clean_parts = [ev512[s] for s in sorted(ev512.keys()) if s != "epub_fantasy"]
    chunks = torch.cat(clean_parts, dim=0)
    device = next(model.parameters()).device
    if kind == "norms":
        return analyze_norms_and_positions(model, chunks, bpe, device, max_chunks=max_chunks, batch_size=max(batch_size, 8))
    if kind == "rope":
        return analyze_rope_phantom(model, chunks, bpe, device, max_chunks=max_chunks, batch_size=batch_size)
    raise ValueError(f"Unknown mech kind {kind!r}")
