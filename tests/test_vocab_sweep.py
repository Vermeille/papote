import json
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

from papote.bpe import BPE
from papote.vocab_sweep import (
    evaluation_rows,
    learning_rate,
    paired_bpb_interval,
    prepare_manifest,
    round_budget,
    split_for_digest,
    train_update,
    truncate_tokenizer,
)


def test_split_keeps_duplicate_contents_together():
    assignments = [split_for_digest(str(index), 42) for index in range(100)]
    assert set(assignments) == {"train", "validation", "test"}
    assert assignments == [split_for_digest(str(index), 42) for index in range(100)]


def test_manifest_holds_out_documents_before_tokenizer_training(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for index in range(100):
        (data / f"{index}.txt").write_text(f"Document {index}")
    output = tmp_path / "output"
    output.mkdir()
    args = Namespace(data=str(data), seed=42, tokenizer_mib=1, validation_mib=1, test_mib=1)

    manifest = prepare_manifest(args, output)

    train, validation, test = [set(manifest[key]) for key in ("train", "validation", "test")]
    assert train and validation and test
    assert not train & validation
    assert not train & test
    assert not validation & test
    assert set(manifest["tokenizer_train"]) <= train


def test_truncated_tokenizers_preserve_bytes():
    bpe = BPE()
    bpe.tokenizer.train_from_iterator(["hello world é🙂"], vocab_size=300, min_frequency=1)
    document = bpe.state_dict()
    base = len(document["model"]["vocab"]) - len(document["model"]["merges"])
    maximum = len(document["model"]["vocab"])
    for size in (base, maximum):
        tokenizer = Tokenizer.from_str(json.dumps(truncate_tokenizer(document, size)))
        assert tokenizer.get_vocab_size() == size
        text = "hello world é🙂"
        assert tokenizer.decode(tokenizer.encode(text).ids) == text
    with pytest.raises(ValueError):
        truncate_tokenizer(document, base - 1)


@pytest.mark.parametrize("context", [1, 2, 3, 8])
def test_evaluation_scores_every_target_byte_once(tmp_path, context):
    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    text = "aé🙂z"
    (tmp_path / "sample.txt").write_text(text)
    args = Namespace(ctx=context)
    manifest = {"data": str(tmp_path), "validation": ["sample.txt"]}

    rows, owners = evaluation_rows(args, manifest, bpe, "validation")

    byte_lengths = torch.tensor(bpe.token_byte_lengths())
    assert byte_lengths[rows[:, 1:].long()].sum().item() == len(text.encode("utf-8"))
    assert owners == [0] * len(rows)


def test_budget_rounding_and_scheduler_share_the_full_horizon():
    assert round_budget(10, 3) == 12
    assert round_budget(0.5, 3) == 3
    assert learning_rate(0, 1000, 0.001) == 0
    assert learning_rate(10, 1000, 0.001) == 0.001
    assert learning_rate(1000, 1000, 0.001) == 0
    assert learning_rate(100, 1000, 0.001) > learning_rate(500, 1000, 0.001)


def test_paired_uncertainty_preserves_ties_at_the_halving_cutoff():
    first = {"documents": [
        {"path": str(i), "nats": 10.0, "bytes": 10} for i in range(20)
    ]}
    second = deepcopy(first)
    for index, row in enumerate(second["documents"]):
        row["nats"] += 1 if index % 2 else -1

    lower, upper = paired_bpb_interval(first, second)

    assert lower < 0 < upper
    for row in second["documents"]:
        row["nats"] += 5
    assert paired_bpb_interval(first, second)[0] > 0
    second["documents"][0]["bytes"] += 1
    with pytest.raises(ValueError, match="same nonempty document set"):
        paired_bpb_interval(first, second)


class ConstantLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.linspace(-0.5, 0.5, 8))

    def forward(self, inputs, output_ids):
        logits = self.logits.expand(*inputs.shape, 8).transpose(1, 2)
        return torch.nn.functional.cross_entropy(logits, output_ids, reduction="none")


@pytest.mark.parametrize("microbatch", [1, 2])
def test_physical_microbatches_preserve_virtual_batch_gradients(microbatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    rows = torch.tensor([
        [1, 2, 3, 0, 0], [1, 3, 4, 5, 0],
        [1, 4, 5, 6, 7], [1, 5, 6, 0, 0],
        [1, 2, 3, 4, 5], [1, 3, 4, 0, 0],
        [1, 4, 5, 0, 0], [1, 5, 6, 7, 0],
    ], dtype=torch.int32)
    byte_lengths = torch.tensor([0, 1, 2, 1, 3, 1, 2, 1])
    args = Namespace(lr=0.01, batch_size=4)
    reference = ConstantLogits().cuda()
    split = deepcopy(reference)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=args.lr)
    split_optimizer = torch.optim.SGD(split.parameters(), lr=args.lr)

    expected = train_update(
        args, reference, reference_optimizer, rows, 0, 2, 4, 0, 100, byte_lengths
    )
    actual = train_update(
        args, split, split_optimizer, rows, 0, 2, microbatch, 0, 100, byte_lengths
    )

    assert actual == pytest.approx(expected)
    torch.testing.assert_close(split.logits.grad, reference.logits.grad)
    torch.testing.assert_close(split.logits, reference.logits)
