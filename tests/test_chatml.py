"""Tests for Papote ChatML formatting, loss masking, special-token init, and generation."""

from __future__ import annotations

import torch

from papote.bpe import BPE
from papote.chatml import (
    ETX_TOKEN,
    STX_TOKEN,
    encode_chatml_for_training,
    encode_chatml_messages,
    format_chatml,
    generate_chatml_reply,
    get_chatml_token_ids,
    init_chatml_special_tokens,
    normalize_im_aliases,
)
from papote.eval import DEFAULT_BPE
from papote.model import Transformer


def _load_bpe() -> BPE:
    return BPE.load(str(DEFAULT_BPE))


def test_chatml_format_and_atomic_special_tokens():
    bpe = _load_bpe()
    tids = get_chatml_token_ids(bpe)
    assert tids["stx"] == 2
    assert tids["etx"] == 3

    msgs = [
        {"role": "system", "content": "Un café sur le port."},
        {"role": "user", "content": "Salut !"},
        {"role": "assistant", "content": "Bonsoir."},
    ]
    rendered = format_chatml(msgs, add_generation_prompt=True)
    assert rendered.startswith(f"{STX_TOKEN}system\nUn café sur le port.{ETX_TOKEN}\n")
    assert rendered.endswith(f"{STX_TOKEN}assistant\n")

    ids = bpe.encode_text(rendered)
    assert ids[0] == tids["stx"]
    assert ids.count(tids["stx"]) == 4
    assert ids.count(tids["etx"]) == 3
    assert normalize_im_aliases("<|im_start|>user\nHi<|im_end|>") == f"{STX_TOKEN}user\nHi{ETX_TOKEN}"


def test_chatml_encode_pins_system_prompt_when_trimming():
    bpe = _load_bpe()
    sys_msg = ("system", "Scène très importante dans un phare isolé.")
    msgs = [sys_msg] + [
        ("user" if i % 2 == 0 else "assistant", f"Réplique numéro {i} avec pas mal de mots.")
        for i in range(20)
    ]
    ids = encode_chatml_messages(bpe, msgs, add_generation_prompt=True, max_tokens=64)
    assert len(ids) <= 64
    decoded = bpe.decode_text(ids)
    assert "phare isolé" in decoded
    assert "numéro 19" in decoded


def test_chatml_training_mask_targets_assistant_and_etx_only():
    bpe = _load_bpe()
    tids = get_chatml_token_ids(bpe)
    msgs = [
        ("system", "Une pluie fine tombe."),
        ("user", "Bonjour."),
        ("assistant", "Salut à toi."),
    ]
    ids, weights = encode_chatml_for_training(bpe, msgs, max_len=256, user_weight=0.0)
    assert len(weights) == len(ids) - 1
    targets = ids[1:]
    # Exact non-zero targets should decode to assistant content + <|ETX|>
    active_targets = [tid for tid, w in zip(targets, weights) if w > 0.5]
    assert active_targets[-1] == tids["etx"]
    assert bpe.decode_text(active_targets).strip() == "Salut à toi."


def test_chatml_training_mask_targets_both_thought_and_assistant():
    bpe = _load_bpe()
    tids = get_chatml_token_ids(bpe)
    msgs = [
        ("system", "Bureau enfumé."),
        ("user", "Où étiez-vous ?"),
        ("thought", "Il ment sur son alibi."),
        ("assistant", "Chez moi."),
    ]
    ids, weights = encode_chatml_for_training(bpe, msgs, max_len=256, thought_weight=1.0)
    targets = ids[1:]
    active_targets = [tid for tid, w in zip(targets, weights) if w > 0.5]
    decoded = bpe.decode_text(active_targets)
    assert "Il ment sur son alibi." in decoded
    assert "Chez moi." in decoded
    assert active_targets.count(tids["etx"]) == 2

    # Explicitly setting thought_weight=0.0 disables thought loss while keeping assistant
    ids0, weights0 = encode_chatml_for_training(bpe, msgs, max_len=256, thought_weight=0.0)
    active0 = [tid for tid, w in zip(ids0[1:], weights0) if w > 0.5]
    decoded0 = bpe.decode_text(active0)
    assert "Il ment" not in decoded0
    assert "Chez moi." in decoded0


def test_chatml_special_token_init_and_generation_smoke():
    bpe = _load_bpe()
    tids = get_chatml_token_ids(bpe)
    model = Transformer(
        num_tokens=bpe.vocab_size(),
        hidden_size=64,
        num_heads=4,
        head_size=16,
        num_layers=2,
        mlp_dim=128,
        context_size=128,
    )
    init_chatml_special_tokens(model, bpe)
    emb = model.token_embedding.token_embedding.weight
    assert emb[tids["etx"]].norm().item() > 0.5 * emb[tids["eot"]].norm().item()

    # Force ETX logit highest to verify immediate atomic stop
    with torch.no_grad():
        model.token_embedding.unembed.bias.fill_(-10.0)
        model.token_embedding.unembed.bias[tids["etx"]] = 20.0

    reply, stopped = generate_chatml_reply(
        model,
        bpe,
        [("system", "Test."), ("user", "Coucou")],
        temperature=0.0,
        max_new_tokens=16,
    )
    assert stopped is True
    assert reply == ""

    from papote.chatml import generate_chatml_think_reply

    th, rep, st_th = generate_chatml_think_reply(
        model,
        bpe,
        [("system", "Test."), ("user", "Coucou")],
        temperature=0.0,
        max_thought_tokens=8,
        max_reply_tokens=8,
    )
    assert st_th is True
    assert th == "" and rep == ""


def test_forward_last_logits_matches_full_forward_dense_and_plain():
    from papote.chatml import _forward_last_logits

    torch.manual_seed(0)
    x = torch.randint(0, 64, (1, 12))
    for dense in (False, True):
        m = Transformer(
            num_tokens=64,
            hidden_size=32,
            num_heads=4,
            head_size=8,
            num_layers=2,
            mlp_dim=64,
            context_size=32,
            dense_residual=dense,
        ).eval()
        with torch.no_grad():
            full = m(x)[0, -1, :].float()
            fast = _forward_last_logits(m, x)
        assert torch.allclose(full, fast, atol=1e-5)
