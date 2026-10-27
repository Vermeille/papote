import math
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

import papote.train as training
from papote.bpe import BPE


class ConstantLossModel(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.nll = torch.nn.Parameter(torch.tensor(math.log(2)))
        self.vocab_size = vocab_size

    def num_parameters(self):
        return 1

    def num_parameters_without_embeddings(self):
        return 1

    def mu_parametrization(self):
        return {(False, 1): [self.nll]}

    def forward(self, inputs, output_ids=None):
        if output_ids is not None:
            return self.nll.expand_as(output_ids)
        return self.nll.expand(*inputs.shape, self.vocab_size)


@pytest.fixture
def training_metrics(monkeypatch):
    bpe_path = Path(__file__).with_name("bpe.json")
    bpe = BPE.load(str(bpe_path))
    model = ConstantLossModel(len(bpe.vocab))
    recipe = Mock(trackio_run=None)
    make_recipe = Mock(return_value=recipe)
    monkeypatch.setattr(training, "make_transformer", lambda *args: model)
    monkeypatch.setattr(training.tch.recipes, "TrainAndCall", make_recipe)
    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(training.torch, "compile", lambda model: model)

    def setup(loss_scale=1, test_batches=()):
        weighting = Mock(weight=torch.ones(4))
        weighting.from_loss.side_effect = lambda loss, mask: loss * loss_scale
        monkeypatch.setattr(
            training.data, "SeqWeightedLoss", lambda *args, **kwargs: weighting
        )
        monkeypatch.setattr(
            training.EXPERIMENTS["base"],
            "loss_weighting",
            lambda self: weighting,
            raising=False,
        )
        monkeypatch.setattr(training, "DataLoader", lambda *args: test_batches)
        training.train(
            datapath=str(bpe_path.parent / "data"),
            lr=1e-3,
            chinchilla_factor=0.001,
            model_size="tiny-1M",
            pretrained=None,
            bpe_path=str(bpe_path),
            batch_size=2,
            global_batch_size=8,
            rank=0,
            world_size=1,
            experiment="base",
            ctx=4,
            max_steps=1,
            test_dir=str(bpe_path.parent / "data"),
        )
        return make_recipe.call_args.args[1:3]

    return setup, bpe, model


def byte_metric_batch(bpe):
    pad = bpe.token_to_id("<|NUL|>")
    targets = torch.tensor(
        [
            bpe.encode_text("a") + [pad] * 3,
            bpe.encode_text("é") + [bpe.token_to_id("<|EOT|>"), pad],
        ]
    )
    # Different input byte counts catch accidentally normalizing by inputs.
    inputs = torch.full_like(targets, bpe.token_to_id("b"))
    return inputs, targets


@pytest.mark.parametrize("loss_scale", [1, 3])
def test_logged_loss_is_unweighted_bits_per_target_byte(training_metrics, loss_scale):
    setup, bpe, model = training_metrics
    train_fun, _ = setup(loss_scale=loss_scale)

    logged = train_fun(byte_metric_batch(bpe))

    # Four scored tokens (including EOT), representing three source bytes.
    assert logged["loss"] == pytest.approx(4 / 3)
    assert logged["ppl"] == pytest.approx(2 ** logged["loss"])
    assert model.nll.grad.item() == pytest.approx(loss_scale)


def test_logged_loss_handles_all_padding(training_metrics):
    setup, bpe, _ = training_metrics
    train_fun, _ = setup()
    padding = torch.full((2, 4), bpe.token_to_id("<|NUL|>"))

    logged = train_fun((padding, padding))

    assert logged["loss"] == 0
    assert logged["ppl"] == 1


def test_validation_loss_aggregates_bits_and_bytes(training_metrics, monkeypatch):
    setup, bpe, model = training_metrics
    inputs, targets = byte_metric_batch(bpe)
    batches = [(inputs[:1], targets[:1]), (inputs[1:], targets[1:])]
    _, test_fun = setup(test_batches=batches)
    # Exercise the GPU-only validation callback with CPU tensors.
    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(training.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(training.torch, "autocast", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(
        training,
        "default_sampler",
        lambda *args, **kwargs: Mock(sample=lambda prompt: ""),
    )

    logged = test_fun()

    expected = 4 * math.log2(model.vocab_size) / 3
    assert logged["loss"] == pytest.approx(expected)
    assert logged["ppl"] == pytest.approx(2 ** expected)
