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


def test_token_shard_cursor_state_dict_resume_and_subpool(tmp_path):
    shard_path = tmp_path / "train.u16"
    arr = np.arange(20 * 5, dtype=np.uint16).reshape(20, 5)
    arr.tofile(shard_path)
    (tmp_path / "train.json").write_text(
        json.dumps({"n_chunks": 20, "chunk_len": 5}), encoding="utf-8"
    )

    # Sub-pool [4, 14) -> exactly 10 chunks (rows 4..13)
    s1 = data.TokenShardSampler(
        shard_path, num_tokens=5, shuffle="after_first", seed=77, start_chunk=4, end_chunk=14
    )
    assert len(s1) == 10
    it1 = iter(s1)
    first3 = [next(it1)[0].tolist() for _ in range(3)]
    assert first3 == [arr[i, :-1].astype(np.int64).tolist() for i in range(4, 7)]
    assert s1.cursor == 7
    sd = s1.state_dict()

    # Resume into fresh sampler -> continues from exact chunk 7..13 without repeating 4..6
    s2 = data.TokenShardSampler(
        shard_path, num_tokens=5, shuffle="after_first", seed=77, start_chunk=4, end_chunk=14
    )
    s2.load_state_dict(sd)
    rest_ep0 = [x.tolist() for x, _ in s2]
    assert rest_ep0 == [arr[i, :-1].astype(np.int64).tolist() for i in range(7, 14)]

    # Mid-epoch-1 deterministic shuffle resume
    it_ep1_ref = iter(
        data.TokenShardSampler(
            shard_path, num_tokens=5, shuffle="after_first", seed=77, start_chunk=4, end_chunk=14
        )
    )
    # Advance ref through epoch 0
    _ = list(it_ep1_ref)
    s_ref = data.TokenShardSampler(
        shard_path, num_tokens=5, shuffle="after_first", seed=77, start_chunk=4, end_chunk=14
    )
    _ = list(s_ref)
    full_ep1 = [x.tolist() for x, _ in s_ref]

    it2 = iter(s2)
    ep1_head = [next(it2)[0].tolist() for _ in range(4)]
    sd_ep1 = s2.state_dict()
    s3 = data.TokenShardSampler(
        shard_path, num_tokens=5, shuffle="after_first", seed=77, start_chunk=4, end_chunk=14
    )
    s3.load_state_dict(sd_ep1)
    ep1_tail = [x.tolist() for x, _ in s3]
    assert ep1_head + ep1_tail == full_ep1

    # DDP rank parity cursor resume (world_size=2)
    r0 = data.TokenShardSampler(shard_path, num_tokens=5, rank=0, world_size=2, shuffle=False, start_chunk=4, end_chunk=14)
    r1 = data.TokenShardSampler(shard_path, num_tokens=5, rank=1, world_size=2, shuffle=False, start_chunk=4, end_chunk=14)
    it_r0, it_r1 = iter(r0), iter(r1)
    head0 = [next(it_r0)[0].tolist() for _ in range(2)]
    head1 = [next(it_r1)[0].tolist() for _ in range(2)]
    sd0, sd1 = r0.state_dict(), r1.state_dict()

    r0_b = data.TokenShardSampler(shard_path, num_tokens=5, rank=0, world_size=2, shuffle=False, start_chunk=4, end_chunk=14)
    r1_b = data.TokenShardSampler(shard_path, num_tokens=5, rank=1, world_size=2, shuffle=False, start_chunk=4, end_chunk=14)
    r0_b.load_state_dict(sd0)
    r1_b.load_state_dict(sd1)
    tail0 = [x.tolist() for x, _ in r0_b]
    tail1 = [x.tolist() for x, _ in r1_b]
    expected_all = [arr[i, :-1].astype(np.int64).tolist() for i in range(4, 14)]
    assert sorted(head0 + tail0 + head1 + tail1) == sorted(expected_all)
    assert len(head0 + tail0) == 5 and len(head1 + tail1) == 5

