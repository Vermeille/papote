"""Papote ChatML formatting, token-exact loss masking, and generation helpers.

Uses Papote's built-in atomic single-token ASCII control specials already present
in ``benchmarks/assets/general_16k_bpe.json`` (keeping ``vocab_size = 16384``):

  - ``<|STX|>`` (id 2): start of message (ChatML ``<|im_start|>``)
  - ``<|ETX|>`` (id 3): end of message / atomic stop token (ChatML ``<|im_end|>``)

Canonical wire format::

  <|STX|>system
  <Scene / persona instructions><|ETX|>
  <|STX|>user
  <User message><|ETX|>
  <|STX|>assistant
  <Assistant reply><|ETX|>
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Mapping

import torch
import torch.nn.functional as F

from papote.bpe import BPE

CHATML_FORMAT_ID = "papote_chatml_stx_etx_v1"
STX_TOKEN = "<|STX|>"
ETX_TOKEN = "<|ETX|>"
SOH_TOKEN = "<|SOH|>"
EOT_TOKEN = "<|EOT|>"
NUL_TOKEN = "<|NUL|>"

Message = tuple[str, str] | Mapping[str, str]


def _unpack_message(msg: Message) -> tuple[str, str]:
    if isinstance(msg, Mapping):
        return str(msg["role"]), str(msg["content"])
    role, content = msg
    return str(role), str(content)


def get_chatml_token_ids(bpe: BPE) -> dict[str, int]:
    """Return token IDs for ``stx``, ``etx``, ``soh``, ``eot``, and ``nul``."""
    out = {}
    for key, tok in (
        ("nul", NUL_TOKEN),
        ("soh", SOH_TOKEN),
        ("stx", STX_TOKEN),
        ("etx", ETX_TOKEN),
        ("eot", EOT_TOKEN),
    ):
        tid = bpe.token_to_id(tok)
        if tid is None:
            raise ValueError(f"Tokenizer is missing required special token {tok!r}")
        out[key] = int(tid)
    return out


def normalize_im_aliases(text: str) -> str:
    """Map standard ``<|im_start|>`` / ``<|im_end|>`` aliases to ``<|STX|>`` / ``<|ETX|>``."""
    return text.replace("<|im_start|>", STX_TOKEN).replace("<|im_end|>", ETX_TOKEN)


def format_chatml(
    messages: Sequence[Message],
    *,
    add_generation_prompt: bool = False,
    assistant_role: str = "assistant",
) -> str:
    """Render a list of ``(role, content)`` or ``{'role', 'content'}`` messages to ChatML."""
    parts = []
    for msg in messages:
        role, content = _unpack_message(msg)
        parts.append(f"{STX_TOKEN}{role}\n{content}{ETX_TOKEN}\n")
    if add_generation_prompt:
        parts.append(f"{STX_TOKEN}{assistant_role}\n")
    return "".join(parts)


def encode_chatml_messages(
    bpe: BPE,
    messages: Sequence[Message],
    *,
    add_generation_prompt: bool = False,
    assistant_role: str = "assistant",
    max_tokens: int | None = None,
) -> list[int]:
    """Encode ChatML messages, keeping the leading ``system`` message pinned if trimming."""
    ids_per_msg: list[tuple[str, list[int]]] = []
    for msg in messages:
        role, content = _unpack_message(msg)
        toks = bpe.encode_text(f"{STX_TOKEN}{role}\n{content}{ETX_TOKEN}\n")
        ids_per_msg.append((role, toks))

    gen_prompt = (
        bpe.encode_text(f"{STX_TOKEN}{assistant_role}\n")
        if add_generation_prompt
        else []
    )
    all_ids = [tid for _, chunk in ids_per_msg for tid in chunk] + gen_prompt
    if max_tokens is None or len(all_ids) <= max_tokens:
        return all_ids

    # Pin the first message when it is a system prompt and drop oldest middle turns first.
    if ids_per_msg and ids_per_msg[0][0] == "system":
        sys_ids = ids_per_msg[0][1]
        budget = max_tokens - len(sys_ids) - len(gen_prompt)
        if budget > 0:
            kept_tail: list[list[int]] = []
            used = 0
            for _role, chunk in reversed(ids_per_msg[1:]):
                if used + len(chunk) <= budget:
                    kept_tail.append(chunk)
                    used += len(chunk)
                else:
                    break
            kept_tail.reverse()
            if kept_tail:
                return sys_ids + [tid for ch in kept_tail for tid in ch] + gen_prompt
            # Single turn exceeds budget: keep system + most recent tail tokens.
            tail_raw = [tid for _, ch in ids_per_msg[1:] for tid in ch]
            return sys_ids + tail_raw[-budget:] + gen_prompt

    return all_ids[-max_tokens:]


def encode_chatml_for_training(
    bpe: BPE,
    messages: Sequence[Message],
    *,
    max_len: int = 512,
    user_weight: float = 0.0,
    thought_weight: float = 1.0,
) -> tuple[list[int], list[float]]:
    """Token-exact ChatML encoding with loss weights aligned to next-token targets ``ids[1:]``.

    Trains on both ``assistant`` (weight 1.0) and ``thought`` (weight ``thought_weight``,
    default 1.0) turn bodies including their closing ``<|ETX|>`` sentinel.
    """
    tids = get_chatml_token_ids(bpe)
    stx_id, etx_id = tids["stx"], tids["etx"]
    nl_ids = bpe.encode_text("\n")

    ids: list[int] = []
    weights: list[float] = []
    for ti, msg in enumerate(messages):
        role, content = _unpack_message(msg)
        hdr = [stx_id] + bpe.encode_text(f"{role}\n")
        body = bpe.encode_text(content) + [etx_id]
        if len(ids) + len(hdr) + len(body) + len(nl_ids) > max_len:
            break
        ids.extend(hdr)
        weights.extend([0.0] * len(hdr))
        if role == "assistant":
            w = 1.0
        elif role == "thought":
            w = float(thought_weight)
        elif role == "user" and ti >= 3:
            w = user_weight
        else:
            w = 0.0
        ids.extend(body)
        weights.extend([w] * len(body))
        ids.extend(nl_ids)
        weights.extend([0.0] * len(nl_ids))

    if len(ids) < 2:
        return [], []
    return ids, weights[1:]


def init_chatml_special_tokens(model: torch.nn.Module, bpe: BPE, seed: int = 2026) -> None:
    """Warm-initialize virgin ``<|STX|>`` and ``<|ETX|>`` rows to trained embedding norms."""
    tids = get_chatml_token_ids(bpe)
    emb = model.token_embedding.token_embedding.weight
    unemb = model.token_embedding.unembed.weight
    bias = model.token_embedding.unembed.bias
    nl_id = bpe.encode_text("\n")[0]

    with torch.no_grad():
        g = torch.Generator(device=emb.device).manual_seed(seed)
        eot_id, soh_id, stx_id, etx_id = tids["eot"], tids["soh"], tids["stx"], tids["etx"]

        e_etx = emb[eot_id].clone() + 1.5 * torch.randn(
            emb.size(1), device=emb.device, generator=g, dtype=emb.dtype
        )
        e_etx = e_etx * (emb[eot_id].norm() / e_etx.norm().clamp_min(1e-6))
        emb[etx_id].copy_(e_etx)
        unemb[etx_id].copy_(unemb[eot_id])
        if bias is not None:
            bias[etx_id].fill_(-2.5)

        e_stx = (
            0.65 * emb[soh_id]
            + 0.35 * emb[nl_id]
            + 1.5 * torch.randn(emb.size(1), device=emb.device, generator=g, dtype=emb.dtype)
        )
        target_norm = emb[soh_id].norm() * 0.90
        emb[stx_id].copy_(e_stx * (target_norm / e_stx.norm().clamp_min(1e-6)))
        unemb[stx_id].copy_(0.5 * unemb[soh_id] + 0.5 * unemb[nl_id])
        if bias is not None:
            bias[stx_id].fill_(-3.5)


def is_chatml_checkpoint(ckpt_path: str) -> bool:
    """Return True when a checkpoint carries Papote ChatML metadata."""
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(raw, dict) and str(raw.get("chat_format", "")).startswith("papote_chatml")


def is_think_checkpoint(ckpt_path: str) -> bool:
    """Return True when a checkpoint carries Papote ChatML-Think metadata."""
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(raw, dict) and bool(raw.get("supports_think", False))


def _forward_last_logits(
    model: torch.nn.Module, input_ids: torch.Tensor, *, kv_cache=None
) -> torch.Tensor:
    """Run Canon-exact forward pass and unembed ONLY the final token position."""
    if hasattr(model, "make_kv_cache"):
        return model(input_ids, kv_cache=kv_cache, last_only=True)[0, -1, :].float()
    return model(input_ids)[0, -1, :].float()


@torch.no_grad()
def generate_chatml_reply(
    model: torch.nn.Module,
    bpe: BPE,
    messages: Sequence[Message],
    *,
    temperature: float = 0.72,
    top_p: float = 0.90,
    repetition_penalty: float = 1.08,
    repetition_window: int = 48,
    max_new_tokens: int = 128,
    assistant_role: str = "assistant",
    seed: int | None = None,
    on_token: Callable[[str, int, float], None] | None = None,
    kv_cache=None,
) -> tuple[str, bool]:
    """Generate one Canon-exact ChatML assistant turn using centralized ``KVCache``."""
    model.eval()
    dev = next(model.parameters()).device
    tids = get_chatml_token_ids(bpe)
    etx_id = tids["etx"]
    forbidden = (tids["nul"], tids["soh"], tids["stx"], tids["eot"])

    ctx_size = int(model.context_size.item()) if hasattr(model, "context_size") else 512
    prompt_ids = encode_chatml_messages(
        bpe,
        messages,
        add_generation_prompt=True,
        assistant_role=assistant_role,
        max_tokens=max(16, ctx_size - max_new_tokens),
    )

    cache = kv_cache
    if cache is None and hasattr(model, "make_kv_cache"):
        cache = model.make_kv_cache(1, max_seq_len=ctx_size, device=dev)

    cur_ids = list(prompt_ids)
    gen = torch.Generator(device=dev)
    if seed is not None:
        gen.manual_seed(seed)

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()

    gen_ids: list[int] = []
    stopped_etx = False
    for _ in range(max_new_tokens):
        with amp_ctx:
            if cache is not None:
                lg = cache.step_window(model, cur_ids[-ctx_size:], last_only=True)[0, 0].float()
            else:
                cur_t = torch.tensor([cur_ids[-ctx_size:]], dtype=torch.long, device=dev)
                lg = _forward_last_logits(model, cur_t)

        for f_id in forbidden:
            if f_id < lg.numel():
                lg[f_id] = -1e9

        if repetition_penalty > 1.0 and gen_ids:
            for tid in set(gen_ids[-repetition_window:]):
                if tid != etx_id:
                    lg[tid] = lg[tid] / repetition_penalty if lg[tid] > 0 else lg[tid] * repetition_penalty

        if temperature <= 0.0:
            probs = F.softmax(lg, dim=-1)
            nxt = lg.argmax(dim=-1)
            prob = float(probs[nxt].item())
        else:
            probs = F.softmax(lg / temperature, dim=-1)
            if top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                keep = (torch.cumsum(sp, dim=-1) - sp) <= top_p
                keep[0] = True
                sp = sp * keep
                sp = sp / sp.sum().clamp_min(1e-8)
                idx_s = torch.multinomial(sp, 1, generator=gen)[0]
                nxt = si[idx_s]
                prob = float(probs[nxt].item())
            else:
                nxt = torch.multinomial(probs, 1, generator=gen)[0]
                prob = float(probs[nxt].item())

        tid = int(nxt.item())
        if tid == etx_id:
            stopped_etx = True
            break
        gen_ids.append(tid)
        if on_token is not None:
            on_token(bpe.decode_text([tid]), tid, prob)
        cur_ids.append(tid)
        if len(cur_ids) >= ctx_size:
            break

    return bpe.decode_text(gen_ids).strip(), stopped_etx


@torch.no_grad()
def generate_chatml_think_reply(
    model: torch.nn.Module,
    bpe: BPE,
    messages: Sequence[Message],
    *,
    temperature: float = 0.68,
    top_p: float = 0.90,
    repetition_penalty: float = 1.08,
    repetition_window: int = 48,
    max_thought_tokens: int = 96,
    max_reply_tokens: int = 128,
    assistant_role: str = "assistant",
    seed: int | None = None,
    on_thought_token: Callable[[str, int, float], None] | None = None,
    on_reply_token: Callable[[str, int, float], None] | None = None,
) -> tuple[str, str, bool]:
    """Generate ``<|STX|>thought\\n...<|ETX|>\\n<|STX|>assistant\\n...<|ETX|>`` in two clean phases.

    Reuses a single ``KVCache`` across both phases so the reply phase only forwards
    the short ``<|ETX|>\\n<|STX|>assistant\\n`` bridge instead of re-prefilling the conversation.
    Returns ``(thought, reply, stopped_etx)``.
    """
    dev = next(model.parameters()).device
    ctx_size = int(model.context_size.item()) if hasattr(model, "context_size") else 512
    shared_cache = (
        model.make_kv_cache(1, max_seq_len=ctx_size, device=dev)
        if hasattr(model, "make_kv_cache")
        else None
    )
    thought, _th_etx = generate_chatml_reply(
        model,
        bpe,
        messages,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        repetition_window=repetition_window,
        max_new_tokens=max_thought_tokens,
        assistant_role="thought",
        seed=seed,
        on_token=on_thought_token,
        kv_cache=shared_cache,
    )
    with_thought = list(messages) + [("thought", thought)]
    reply_seed = None if seed is None else seed + 10007
    reply, stopped_etx = generate_chatml_reply(
        model,
        bpe,
        with_thought,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        repetition_window=repetition_window,
        max_new_tokens=max_reply_tokens,
        assistant_role=assistant_role,
        seed=reply_seed,
        on_token=on_reply_token,
        kv_cache=shared_cache,
    )
    return thought, reply, stopped_etx
