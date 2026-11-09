import os
import random
import tempfile
import torch

from papote.data_utils import (
    RandomPromptSplit,
    Tokenize,
    Crop,
    Permute,
    NFKC,
    Pad,
    Align,
    Tagger,
    NextTokenObjective,
    ReservoirSampler,
    SeqWeightedLoss,
    binary_entropy,
)

from papote.experiments.randomcase.utils import RandomCase


class DummyBPE:
    def encode_text(self, text):
        return [ord(c) for c in text]


def test_random_case():
    rc_lower = RandomCase("L_", "U_", lowercase_p=1.0, uppercase_p=0.0)
    assert rc_lower("Hi") == "L_hi"
    rc_upper = RandomCase("L_", "U_", lowercase_p=0.0, uppercase_p=1.0)
    assert rc_upper("Hi") == "U_HI"
    rc_none = RandomCase("L_", "U_", lowercase_p=0.0, uppercase_p=0.0)
    assert rc_none("Hi") == "Hi"


def test_random_prompt_split():
    rps = RandomPromptSplit("<S>", p=1.0)
    random.seed(0)
    result = rps("hello")
    assert "<S>" in result and len(result) > len("hello")


def test_tokenize_and_crop():
    tok = Tokenize(DummyBPE())
    result = tok("hi")
    expected = [ord(c) for c in "hi<|EOT|>"]
    assert result == expected
    crop = Crop(3)
    assert crop([1, 2, 3, 4]) == [1, 2, 3]


def test_nfkc_pad_align():
    nfkc = NFKC()
    assert nfkc("ｔｅｓｔ") == "test"
    pad = Pad(5, 0)
    assert pad([1, 2]) == [1, 2, 0, 0, 0]
    align = Align(4, 0)
    assert align([1, 2, 3, 4, 5]) == [1, 2, 3, 4, 5, 0, 0, 0]


def test_permute():
    p = Permute(3, 4)
    assert len(p.permutations) == 3
    assert torch.equal(p.permutations[0], torch.arange(4))
    for perm in p.permutations:
        assert torch.equal(torch.sort(perm).values, torch.arange(4))

    random.seed(0)
    expected_idx = random.randrange(3)
    random.seed(0)
    seq = torch.arange(4)
    idx, perm, permuted = p(seq)
    assert idx == expected_idx
    assert torch.equal(perm, p.permutations[idx])
    assert torch.equal(permuted, seq[perm])


def test_tagger():
    with tempfile.TemporaryDirectory() as tmpdir:
        tag_file = os.path.join(tmpdir, "tags.txt")
        with open(tag_file, "w") as f:
            f.write("dir/subdir tag1 tag2\n")
            f.write("dir tag3\n")
        tagger = Tagger(tag_file)
        random.seed(0)
        tags = tagger.tag_path("dir/subdir/file")
        assert tags == "tag3tag1tag2<|NUL|>"
        assert tagger.tags() == {"tag1", "tag2", "tag3"}


def test_next_token_objective():
    obj = NextTokenObjective()
    data_list = [1, 2, 3]
    x, y = obj(data_list)
    assert x == [1, 2]
    assert y == [2, 3]
    tensor = torch.tensor([1, 2, 3])
    x_t, y_t = obj(tensor)
    assert torch.equal(x_t, torch.tensor([1, 2]))
    assert torch.equal(y_t, torch.tensor([2, 3]))


def test_reservoir_sampling_stays_within_buffer_after_extra_adds(monkeypatch):
    reservoir = ReservoirSampler(2)
    for value in range(3):
        reservoir.add(value)

    monkeypatch.setattr("papote.data_utils.random.randint", lambda low, high: high)
    assert reservoir.sample(replacement=3) == 1
    assert reservoir.sample(replacement=4) == 3
    assert reservoir.samples == [0, 4]


def test_seq_weighted_loss_and_binary_entropy():
    loss_fn = SeqWeightedLoss()
    x = torch.randn(3, 5)
    y = torch.tensor([1, 2, 3])
    mask = torch.ones(3)
    loss = loss_fn(x, y, mask)
    assert loss.shape == (3,)
    precomputed = torch.nn.functional.cross_entropy(x, y, reduction="none")
    from_precomputed = loss_fn.from_loss(precomputed, mask)
    assert from_precomputed.shape == (3,)
    logits = torch.zeros(2, 2)
    labels = torch.tensor([0, 1])
    be = binary_entropy(logits, labels, "none")
    expected = torch.full((2,), 2 * torch.log(torch.tensor(2.0)))
    assert torch.allclose(be, expected)
