from pathlib import Path

import pytest
import torch

import papote.chat as chat
import papote.interactive as interactive
import papote.server as server
import papote.train as training
from papote.server import build_sampler, Printer
from papote.model import load_checkpoint, make_transformer, transformer_from_checkpoint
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


@pytest.mark.parametrize("compiled_prefix", [False, True])
def test_load_checkpoint_handles_compiled_uncompiled_and_rope_base(
    tmp_path, compiled_prefix
):
    """``load_checkpoint`` loads compiled/uncompiled checkpoints and restores ABF RoPE."""
    fixtures = Path(__file__).parent.resolve()
    bpe = BPE.load(str(fixtures / "bpe.json"))
    model = make_transformer("tiny-1M", len(bpe.vocab), 32, rope_base=50000.0)
    sd = model.state_dict()
    if compiled_prefix:
        sd = {f"_orig_mod.{k}": v for k, v in sd.items()}

    ckpt_path = tmp_path / "ckpt.pth"
    torch.save(
        {
            "model": sd,
            "bpe": bpe.state_dict(),
            "model_type": "tiny-1M",
        },
        ckpt_path,
    )

    loaded, loaded_bpe = load_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert int(loaded.context_size.item()) == 32
    rot = loaded.transformer_blocks[0].sa.rotary
    assert rot.base == pytest.approx(50000.0, rel=1e-3)
    assert tuple(rot.cos_cached.shape)[0] == 32
    assert loaded_bpe.vocab == bpe.vocab


def test_interactive_printer_and_chat_sampler_with_real_bpe(capsys):
    """Interactive ``Printer`` and ``chat.build_sampler`` work with real ``BPE``."""
    fixtures = Path(__file__).parent.resolve()
    bpe = BPE.load(str(fixtures / "bpe.json"))
    model = make_transformer("tiny-1M", len(bpe.vocab), 16)

    ids = bpe.encode_text("hello world")
    printer = interactive.Printer(bpe, separator="")
    printer(ids, None, None, None)
    printer(ids, ids[0], torch.tensor(0.5), torch.tensor(-0.1))
    out = capsys.readouterr().out
    assert "hello world" in out

    opts = chat.Options("alice", 16)
    sampler = chat.build_sampler(model, bpe, dict(opts.__dict__))
    assert isinstance(sampler.event_handler, interactive.Printer)
    assert sampler.event_handler.print_prompt is False


def test_server_index_ignores_subdirectories_and_missing_dir(tmp_path, monkeypatch):
    """``server.index()`` handles missing ``generated/`` and skips subdirectories."""
    monkeypatch.chdir(tmp_path)
    client = server.app.test_client()

    resp = client.get("/")
    assert resp.status_code == 200

    gen_dir = tmp_path / "generated"
    (gen_dir / "nested_run").mkdir(parents=True)
    (gen_dir / "story.txt").write_text("bonjour", encoding="utf-8")

    resp2 = client.get("/")
    html_body = resp2.get_data(as_text=True)
    assert resp2.status_code == 200
    assert "story.txt" in html_body
    assert "nested_run" not in html_body

