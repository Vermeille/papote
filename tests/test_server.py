from pathlib import Path

import pytest
import torch

import papote.train as training
from papote.server import build_sampler, Printer
from papote.model import make_transformer, transformer_from_checkpoint
from papote.bpe import BPE


@pytest.mark.parametrize(
    "experiment, special_tokens",
    [
        ("base", []),
        ("think", ["<|THINK|>"]),
        ("fim", ["<|SUFFIX|>", "<|PREFIX|>", "<|WRAP|>"]),
    ],
)
def test_checkpoint_roundtrip(tmp_path, monkeypatch, experiment, special_tokens):
    """Ensure checkpoints saved by training can be loaded by the server."""
    fixtures = Path(__file__).parent.resolve()
    bpe = BPE.load(str(fixtures / "bpe.json"))
    inputs = torch.tensor([bpe.encode_text("hello world")])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(inputs, inputs.clone()), batch_size=1
    )
    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(training.torch, "compile", lambda model: model)
    monkeypatch.setattr(
        training.data,
        "SynchronizedDataLoader",
        lambda *args, **kwargs: loader,
    )
    monkeypatch.chdir(tmp_path)
    training.train(
        datapath=str(fixtures / "data"),
        lr=1e-3,
        chinchilla_factor=0.001,
        model_size="tiny-1M",
        pretrained=None,
        bpe_path=str(fixtures / "bpe.json"),
        batch_size=1,
        global_batch_size=16,
        rank=0,
        world_size=1,
        experiment=experiment,
        ctx=16,
        max_steps=1,
        test_dir=str(fixtures / "data"),
    )

    path = next((tmp_path / "model_tiny-1M").glob("ckpt_*.pth"))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    bpe2 = BPE()
    bpe2.load_state_dict(ckpt["bpe"])
    expected_vocab = dict(bpe.vocab)
    expected_vocab.update(
        (token, len(bpe.vocab) + i) for i, token in enumerate(special_tokens)
    )
    assert bpe2.vocab == expected_vocab
    text = "hello world é🙂"
    assert bpe2.encode_text(text) == bpe.encode_text(text)
    assert bpe2.decode_text(bpe2.encode_text(text)) == text
    for token in special_tokens:
        assert bpe2.encode_text(token) == [expected_vocab[token]]
    model2 = transformer_from_checkpoint(ckpt)
    load_res = model2.load_state_dict(ckpt["model"])
    assert not load_res.missing_keys
    assert not load_res.unexpected_keys


def test_build_sampler_uses_printer():
    """``build_sampler`` should attach a ``Printer`` event handler."""

    class DummyBPE:
        vocab = [b"a", b"b", b"c"]
        specials = {}

        def decode_text(self, ids, separator=""):
            if isinstance(ids, int):
                ids = [ids]
            tokens = []
            for i in ids:
                if i < len(self.vocab):
                    tokens.append(self.vocab[i].decode("utf-8"))
                else:
                    tokens.append(str(i))
            return separator.join(tokens)

    sent = []

    def send(msg):
        sent.append(msg)

    model = make_transformer("tiny-1M", vocab_size=5, context_len=8)
    bpe = DummyBPE()
    sampler = build_sampler(model, bpe, send)

    assert isinstance(sampler.event_handler, Printer)

    sampler.event_handler([1, 2], 1, 0.5, 0.0)
    assert sent, "send should be called by the printer"

