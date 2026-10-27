from pathlib import Path

import pytest

from papote.bpe import BPE


def test_bpe_roundtrip():
    bpe = BPE()
    # Train a tiny tokenizer from an iterator so no external files are needed.
    bpe.tokenizer.train_from_iterator([
        "hello world",
    ], vocab_size=100, min_frequency=1)
    ids = bpe.encode_text("hello world")
    decoded = bpe.decode_text(ids)
    assert decoded == "hello world"


@pytest.mark.parametrize("text", ["hello world", "é🙂", "\x00\n", ""])
def test_token_byte_lengths(text):
    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    bpe.add_special("<|MASK|>")
    byte_lengths = bpe.token_byte_lengths()

    assert sum(byte_lengths[i] for i in bpe.encode_text(text)) == len(
        text.encode("utf-8")
    )
    for token in ("<|NUL|>", "<|SOH|>", "<|EOT|>", "<|MASK|>"):
        assert byte_lengths[bpe.token_to_id(token)] == 0

    # A chunk can start or end inside a UTF-8 character.
    assert [byte_lengths[i] for i in bpe.encode_text("é")] == [1, 1]


def test_token_byte_lengths_with_merges_and_added_tokens():
    bpe = BPE()
    bpe.tokenizer.train_from_iterator(["hello world"], vocab_size=300, min_frequency=1)
    bpe.tokenizer.add_tokens(["café"])
    byte_lengths = bpe.token_byte_lengths()

    for text in ("hello world", "café"):
        ids = bpe.encode_text(text)
        assert len(ids) < len(text)
        assert sum(byte_lengths[i] for i in ids) == len(text.encode("utf-8"))

