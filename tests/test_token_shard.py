"""Unit tests for TokenShardSampler and fast shard training options."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import papote.data_utils as data
import papote.train as training


def test_token_shard_u16_sequential_and_multi_epoch_shuffle(tmp_path):
    shard_path = tmp_path / "train.u16"
    meta_path = tmp_path / "train.json"
    # Allocate 12 physical chunks but declare only 10 valid chunks in metadata (matching build_token_shard.py).
    arr = np.arange(12 * 5, dtype=np.uint16).reshape(12, 5)
    arr.tofile(shard_path)
    meta_path.write_text(json.dumps({"n_chunks": 10, "chunk_len": 5}), encoding="utf-8")

    assert data.is_token_shard_path(shard_path)
    sampler = data.TokenShardSampler(shard_path, num_tokens=5, shuffle="after_first", seed=123)
    assert len(sampler) == 10

    # Epoch 0: exact sequential order 0..9
    ep0 = [x.tolist() for x, _ in sampler]
    expected_ep0 = [arr[i, :-1].astype(np.int64).tolist() for i in range(10)]
    assert ep0 == expected_ep0

    # Epoch 1: deterministic reshuffle containing exact same 10 chunks
    ep1 = [x.tolist() for x, _ in sampler]
    assert sorted(ep1) == sorted(expected_ep0)
    assert ep1 != expected_ep0

    # Verify next-token targets match chunk[1:]
    sampler2 = data.TokenShardSampler(shard_path, num_tokens=5, shuffle=False)
    for i, (x, y) in enumerate(sampler2):
        assert x.dtype == torch.long and y.dtype == torch.long
        assert x.tolist() == arr[i, :-1].astype(np.int64).tolist()
        assert y.tolist() == arr[i, 1:].astype(np.int64).tolist()


def test_token_shard_pt_dict_and_ddp_sharding(tmp_path):
    pt_path = tmp_path / "eval.pt"
    a = torch.arange(0, 15, dtype=torch.int32).reshape(3, 5)
    b = torch.arange(15, 30, dtype=torch.int32).reshape(3, 5)
    torch.save({"src_a": a, "src_b": b}, pt_path)

    assert data.is_token_shard_path(pt_path)
    r0 = data.TokenShardSampler(pt_path, num_tokens=5, rank=0, world_size=2, shuffle=False)
    r1 = data.TokenShardSampler(pt_path, num_tokens=5, rank=1, world_size=2, shuffle=False)
    assert len(r0) == 3 and len(r1) == 3

    xs0 = [x.tolist() for x, _ in r0]
    xs1 = [x.tolist() for x, _ in r1]
    all_expected = [row[:-1].tolist() for row in torch.cat([a, b], dim=0)]
    assert sorted(xs0 + xs1) == sorted(all_expected)


def test_token_shard_length_mismatch_raises(tmp_path):
    shard_path = tmp_path / "bad.u16"
    np.zeros((4, 5), dtype=np.uint16).tofile(shard_path)
    (tmp_path / "bad.json").write_text(json.dumps({"n_chunks": 4, "chunk_len": 5}), encoding="utf-8")

    with pytest.raises(ValueError, match="chunk_len=5"):
        data.TokenShardSampler(shard_path, num_tokens=9)


def test_train_accepts_token_shards_and_eval_flags(tmp_path, monkeypatch):
    bpe_path = Path(__file__).with_name("bpe.json")
    shard_path = tmp_path / "train.u16"
    eval_path = tmp_path / "eval.pt"
    np.ones((16, 5), dtype=np.uint16).tofile(shard_path)
    torch.save(torch.ones((4, 5), dtype=torch.long), eval_path)

    recipe = Mock(trackio_run=None)
    make_recipe = Mock(return_value=recipe)
    monkeypatch.setattr(training.tch.recipes, "TrainAndCall", make_recipe)
    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(training.torch, "compile", lambda model: model)

    training.train(
        datapath=str(shard_path),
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
        test_dir=str(eval_path),
        test_every=2000,
        log_every=50,
        sample_eval=False,
    )

    assert make_recipe.call_args.kwargs["test_every"] == 2000
    assert make_recipe.call_args.kwargs["log_every"] == 50
    train_loader = make_recipe.call_args.args[3]
    assert isinstance(train_loader.dataset, data.TokenShardSampler)
    assert train_loader.num_workers == 0
