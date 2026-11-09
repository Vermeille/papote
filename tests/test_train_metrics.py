import pytest
import torch

from papote.train import NumTokens


@pytest.mark.parametrize("pad_token", [0, 99])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_num_tokens_excludes_padding_across_batches(pad_token, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    counter = NumTokens(pad_token)
    state = {"metrics": {}}
    for inputs, expected in (
        ([[1, pad_token, 2], [pad_token, 3, pad_token]], 3),
        ([[pad_token, pad_token, pad_token]], 3),
        ([[1, 2, 3]], 6),
    ):
        x = torch.tensor(inputs, device=device)
        state["batch"] = (x, torch.ones_like(x))
        counter.on_batch_end(state)

        assert state["metrics"]["num_tokens"] == expected
        assert isinstance(state["metrics"]["num_tokens"], int)
