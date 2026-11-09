import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torchelie.callbacks as tcb
import trackio

import papote.train as training


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_context_metrics_log_with_torchelie(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    values = torch.tensor([1.5, 0.5], device=device, requires_grad=True)
    run = SimpleNamespace(project="papote-test", log=Mock())
    logger = tcb.TrackioLogger(trackio_project=run.project, run=run)

    logger.log(10, {
        "loss": 1.0,
        "loss_at_pos": training.LogCtxLoss(values),
        "pos_weight": training.LogCtxLoss(values * 2),
        "inspect": "<h3>Best</h3><p>hello</p>",
        "outs": "hello<br/>world",
    })

    run.log.assert_called_once()
    logged = run.log.call_args.args[0]
    assert run.log.call_args.kwargs == {"step": 10}
    assert logged["loss"] == 1.0
    assert isinstance(logged["inspect"], trackio.Html)
    assert isinstance(logged["outs"], trackio.Html)
    for name, expected in (
        ("loss_at_pos", [1.5, 0.5]),
        ("pos_weight", [3.0, 1.0]),
    ):
        table = logged[name]
        assert isinstance(table, trackio.Table)
        assert json.loads(json.dumps(table.data)) == [
            {"position": i, "value": value} for i, value in enumerate(expected)
        ]


@pytest.mark.parametrize("values", [[], [1.5, 0.5]])
def test_context_metrics_accept_lists(values):
    table = training.LogCtxLoss(values).to_trackio()
    assert isinstance(table, trackio.Table)
    assert len(table.data) == len(values)


@pytest.mark.parametrize(
    "enabled, fails", [(True, False), (True, True), (False, False)]
)
def test_training_finishes_trackio_run(monkeypatch, enabled, fails):
    recipe = Mock(trackio_run=object() if enabled else None)
    if fails:
        recipe.run.side_effect = RuntimeError("training failed")
    make_recipe = Mock(return_value=recipe)
    finish = Mock()
    monkeypatch.setattr(training.tch.recipes, "TrainAndCall", make_recipe)
    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(training.torch, "compile", lambda model: model)
    monkeypatch.setattr(training.trackio, "finish", finish)
    fixtures = Path(__file__).parent
    kwargs = dict(
        datapath=str(fixtures / "data"),
        lr=1e-3,
        chinchilla_factor=0.001,
        model_size="tiny-1M",
        pretrained=None,
        bpe_path=str(fixtures / "bpe.json"),
        batch_size=2,
        global_batch_size=32,
        rank=0,
        world_size=1,
        ctx=32,
        max_steps=1,
        test_dir=str(fixtures / "data"),
    )

    if fails:
        with pytest.raises(RuntimeError, match="training failed"):
            training.train(**kwargs)
    else:
        training.train(**kwargs)

    assert make_recipe.call_args.kwargs["trackio_project"] is None
    assert "visdom_env" not in make_recipe.call_args.kwargs
    recipe.run.assert_called_once_with(1)
    assert finish.call_count == int(enabled)
