from collections import Counter
from datetime import timedelta
from pathlib import Path
import random

import pytest
import torch
from torch.utils.data import DataLoader

import papote.data_utils as data_utils
from papote.data_utils import ChunkSampler, SynchronizedDataLoader


def parse_tokens(text):
    return [int(token) for token in text.split()]


@pytest.mark.parametrize("num_chunks", [0, 10, 1000, 1001, 2500])
def test_chunk_sampler_shuffles_each_epoch_and_preserves_chunks(
    tmp_path, monkeypatch, num_chunks
):
    tokens = list(range(2 * num_chunks))
    (tmp_path / "tokens.txt").write_text(" ".join(map(str, tokens)))
    dataset = ChunkSampler(tmp_path, 2, "", parse_tokens)
    monkeypatch.setattr(data_utils, "random", random.Random(0))

    first = [(x.item(), y.item()) for x, y in dataset]
    second = [(x.item(), y.item()) for x, y in dataset]
    expected = list(zip(tokens[::2], tokens[1::2]))
    assert sorted(first) == expected
    assert sorted(second) == expected
    if num_chunks > 1:
        assert first != expected
        assert first != second


def test_chunk_sampler_shuffles_tail_after_streaming(tmp_path, monkeypatch):
    tokens = list(range(2 * 1001))
    (tmp_path / "tokens.txt").write_text(" ".join(map(str, tokens)))
    dataset = ChunkSampler(tmp_path, 2, "", parse_tokens)
    rng = random.Random(0)
    monkeypatch.setattr(rng, "randint", lambda low, high: high)
    monkeypatch.setattr(data_utils, "random", rng)

    samples = [(x.item(), y.item()) for x, y in dataset]
    expected = list(zip(tokens[::2], tokens[1::2]))
    assert samples[0] == expected[999]
    assert sorted(samples) == expected
    assert samples[1:] != expected[:999] + [expected[1000]]


def test_chunk_sampler_reshuffles_files_without_changing_shards(tmp_path, monkeypatch):
    for file_id in range(12):
        (tmp_path / f"{file_id:02}.txt").write_text(f"{file_id} {file_id}")

    visited = []

    def track_file(text):
        tokens = parse_tokens(text)
        visited.append(tokens[0])
        return tokens

    dataset = ChunkSampler(tmp_path, 2, "", track_file, rank=1, world_size=2)
    original_files = dataset.files.copy()
    monkeypatch.setattr(data_utils, "random", random.Random(0))
    for _ in dataset:
        pass
    first_order = visited.copy()
    visited.clear()
    for _ in dataset:
        pass

    expected = list(range(1, 12, 2))
    assert sorted(first_order) == expected
    assert sorted(visited) == expected
    assert first_order != expected
    assert visited != first_order
    assert dataset.files == original_files


@pytest.mark.parametrize(
    'world_size, num_workers',
    [(1, 0), (1, 2), (1, 4), (2, 0), (2, 2), (2, 4), (3, 2), (10, 0)],
)
def test_chunk_sampler_shards_without_duplicates_or_missing_chunks(
    tmp_path, world_size, num_workers
):
    expected = []
    for file_id in range(7):
        start = 100 * file_id
        tokens = list(range(start, start + 2 * (file_id % 3 + 1)))
        (tmp_path / f'{file_id}.txt').write_text(' '.join(map(str, tokens)))
        expected.extend(zip(tokens[::2], tokens[1::2]))

    samples = []
    for rank in range(world_size):
        dataset = ChunkSampler(
            tmp_path, 2, '', parse_tokens, rank=rank, world_size=world_size
        )
        loader = DataLoader(
            dataset,
            batch_size=None,
            num_workers=num_workers,
            multiprocessing_context='spawn' if num_workers else None,
        )
        samples.extend((x.item(), y.item()) for x, y in loader)
    assert Counter(samples) == Counter(expected)


def test_chunk_sampler_uses_updated_file_list_and_spawned_workers(tmp_path):
    for file_id in range(7):
        (tmp_path / f'{file_id}.txt').write_text(f'{file_id} {file_id + 1}')

    samples = []
    for rank in range(2):
        dataset = ChunkSampler(
            tmp_path, 2, '', parse_tokens, rank=rank, world_size=2
        )
        # Training removes held-out files after constructing the dataset.
        dataset.files = dataset.files[2:]
        loader = DataLoader(
            dataset, batch_size=None, num_workers=2, multiprocessing_context='spawn'
        )
        samples.extend((x.item(), y.item()) for x, y in loader)
    assert Counter(samples) == Counter((i, i + 1) for i in range(2, 7))


def test_synchronized_loader_without_process_group():
    loader = SynchronizedDataLoader(torch.arange(5), batch_size=2, drop_last=True)
    for _ in range(2):
        assert [batch.tolist() for batch in loader] == [[0, 1], [2, 3]]


def run_uneven_distributed_loader(rank, init_path, output_dir):
    torch.set_num_threads(1)
    dist = torch.distributed
    dist.init_process_group(
        'gloo', init_method=f'file://{init_path}', rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        model = torch.nn.Linear(1, 1, bias=False)
        model.register_buffer('marker', torch.tensor(0.0))
        model = torch.nn.parallel.DistributedDataParallel(model)
        loader = SynchronizedDataLoader(
            torch.arange(2 + 3 * rank, dtype=torch.float).view(-1, 1),
            batch_size=1,
        )
        counts = []
        for _ in range(2):
            count = 0
            for batch in loader:
                model(batch).sum().backward()
                model.zero_grad(set_to_none=True)
                count += 1
            counts.append(count)
            # Evaluation also uses DDP buffer broadcasts, so ranks must agree
            # on where the training epoch ends.
            model.eval()
            with torch.no_grad():
                model(torch.ones(1, 1))
            model.train()
        Path(output_dir, f'{rank}.txt').write_text(','.join(map(str, counts)))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason='Gloo distributed backend is unavailable',
)
def test_synchronized_loader_stops_all_ranks_at_shortest_shard(tmp_path):
    torch.multiprocessing.spawn(
        run_uneven_distributed_loader,
        args=(str(tmp_path / 'process_group'), str(tmp_path)),
        nprocs=2,
    )
    assert (tmp_path / '0.txt').read_text() == '2,2'
    assert (tmp_path / '1.txt').read_text() == '2,2'


def test_chunk_sampler_skips_py_by_default_and_supports_custom_extensions(tmp_path):
    (tmp_path / "story.txt").write_text("1 2")
    (tmp_path / "note.md").write_text("3 4")
    (tmp_path / "scraper.py").write_text("5 6")

    default_ds = ChunkSampler(tmp_path, 2, "", parse_tokens)
    assert [Path(p).name for p in default_ds.files] == ["note.md", "story.txt"]

    py_ds = ChunkSampler(tmp_path, 2, "", parse_tokens, extensions={".py"})
    assert [Path(p).name for p in py_ds.files] == ["scraper.py"]
