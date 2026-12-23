import json
import os
import random
import unicodedata
import numpy as np
import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset
import ftfy
from papote.utils import txt_extensions


class TextSampler:
    def __init__(self, text, num_tokens, bpe):
        self.text = text
        self.num_tokens = num_tokens
        self.bpe = bpe

    def __len__(self):
        return len(self.text) // (10 * self.num_tokens)

    def __getitem__(self, i):
        start = random.randint(0, len(self.text) - self.num_tokens * 10)
        enc = self.bpe.encode_text(self.text[start : start + self.num_tokens * 10])
        return torch.tensor(enc[: self.num_tokens], dtype=torch.long)


class EvalDirSampler:
    def __init__(self, directory, num_tokens, bpe):
        # recursively iterate over all files in directory
        text = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                fpath = os.path.join(root, file)
                with open(fpath, "r", errors="ignore") as f:
                    text.append(f.read())

        text = "\n".join(text)
        text = bpe.encode_text(text)
        self.samples = [
            text[i : i + num_tokens]
            for i in range(0, len(text) - num_tokens, num_tokens // 2)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return torch.tensor(self.samples[i], dtype=torch.long)


class RandomPromptSplit:
    def __init__(self, split_token, p=0.5):
        self.p = p
        self.split_token = split_token

    def __call__(self, text):
        if len(text) < 2:
            return text

        if random.uniform(0, 1) < self.p:
            split_point = random.randrange(0, len(text) - 1)
            text = text[:split_point] + self.split_token + text[split_point:]
        return text


class Tokenize:
    def __init__(self, bpe):
        self.bpe = bpe

    def __call__(self, text):
        return self.bpe.encode_text(text + "<|EOT|>")


class Crop:
    def __init__(self, max_tokens):
        self.max_tokens = max_tokens

    def __call__(self, text):
        if len(text) > self.max_tokens:
            text = text[: self.max_tokens]
        return text


class Permute:

    def __init__(self, n, k):
        self.permutations = [torch.arange(k)]
        for _ in range(n - 1):
            self.permutations.append(torch.randperm(k))

    def __call__(self, x):
        idx = random.randrange(len(self.permutations))
        perm = self.permutations[idx]
        if isinstance(x, torch.Tensor):
            return idx, perm, x[perm]
        else:
            return idx, perm, [x[i] for i in perm.tolist()]


class FillInTheMiddle:
    def __init__(self, suffix, prefix, wrap, p=0.5):
        self.p = p
        self.suffix = suffix
        self.prefix = prefix
        self.wrap = wrap

    def __call__(self, text):
        if not random.uniform(0, 1) < self.p or len(text) <= 6:
            return text
        text = text[:-3]
        split_point = random.randrange(0, len(text) - 1)
        text = (
            [self.suffix]
            + text[split_point:]
            + [self.prefix]
            + text[:split_point]
            + [self.wrap]
        )
        return text


class MLMObjective:
    def __init__(self, mask_token, p):
        self.mask_token = mask_token
        self.p = p

    def __call__(self, x):
        x, y = NextTokenObjective()(x)
        # randomly mask 15% of the input tokens
        mask = torch.rand_like(x, dtype=torch.float) < self.p
        x[mask] = self.mask_token
        return x, y


class NextTokenObjective:
    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            return x[:-1], x[1:].clone()
        else:
            return x[:-1], list(x[1:])


class ReservoirSampler:
    """A bounded shuffle buffer that replaces a random stored sample."""

    def __init__(self, k):
        self.k = k
        self.samples = []

    def add(self, x):
        if len(self.samples) < self.k:
            self.samples.append(x)

    def full(self):
        return len(self.samples) == self.k

    def sample(self, *, replacement):
        i = random.randint(0, len(self.samples) - 1)
        out = self.samples[i]
        self.samples[i] = replacement
        return out


class ChunkSampler(IterableDataset):
    def __init__(
        self,
        directory,
        num_tokens,
        start_of_file_token,
        transform,
        to_input_and_target=NextTokenObjective(),
        *,
        rank=0,
        world_size=1,
        extensions=None,
    ):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Expected world_size >= 1 and 0 <= rank < world_size")
        self.num_tokens = num_tokens
        self.start_of_file_token = start_of_file_token
        self.transform = transform
        self.to_input_and_target = to_input_and_target
        # Store these in the parent process; spawned workers have no process group.
        self.rank = rank
        self.world_size = world_size
        self.extensions = (
            {ext.lower() for ext in extensions}
            if extensions is not None
            else txt_extensions
        )

        if os.path.isfile(directory):
            with open(directory, "r") as f:
                self.files = [
                    line.strip()
                    for line in f
                    if line.strip() and not line.lstrip().startswith("#")
                ]
        else:
            # load list of files to ignore from directory/ignore.txt
            ignore_path = os.path.join(directory, "ignore.txt")
            ignore = set()
            if os.path.exists(ignore_path):
                with open(ignore_path, "r") as f:
                    ignore = set(f.read().split("\n"))
            # recursively iterate over all files in directory
            self.files = []
            for root, dirs, files in os.walk(directory):
                for file in files:
                    fpath = os.path.join(root, file)
                    if not any(file.lower().endswith(ext) for ext in self.extensions):
                        continue
                    if fpath in ignore:
                        print("ignoring", fpath)
                        continue
                    self.files.append(fpath)
            self.files.sort()

        print("found", len(self.files), "files")

    def __iter__(self):
        return self.generate()

    def generate(self):
        reservoir = ReservoirSampler(1000)

        worker = torch.utils.data.get_worker_info()
        progress = tqdm.tqdm if worker is None or worker.id == 0 else (lambda x: x)
        files = self.files[self.rank :: self.world_size]
        if worker is not None:
            files = files[worker.id :: worker.num_workers]
        # Shuffle only after sharding so workers and ranks keep disjoint files.
        random.shuffle(files)
        for file in progress(files):
            with open(file, "r", errors="ignore") as f:
                content = self.start_of_file_token + f.read()
            tokens = self.transform(content)
            for i in range(0, len(tokens), self.num_tokens):
                out = self.to_input_and_target(
                    torch.tensor(tokens[i : i + self.num_tokens], dtype=torch.long)
                )
                if not reservoir.full():
                    reservoir.add(out)
                else:
                    yield reservoir.sample(replacement=out)

        random.shuffle(reservoir.samples)
        for out in reservoir.samples:
            yield out


def is_token_shard_path(path) -> bool:
    """Return True if ``path`` is an existing pre-tokenized ``.u16`` or ``.pt`` shard."""
    if not isinstance(path, (str, os.PathLike)):
        return False
    p = os.fspath(path)
    return os.path.isfile(p) and p.lower().endswith((".u16", ".pt"))


class TokenShardSampler(IterableDataset):
    """Fast IterableDataset streaming pre-tokenized fixed-length chunks from a ``.u16`` or ``.pt`` shard.

    Avoids per-file disk I/O and live CPU BPE tokenization. Supports:
      - ``.u16``: raw ``uint16`` binary array of shape ``(n_chunks, num_tokens)``
        (validates sibling ``.json`` ``chunk_len`` if present).
      - ``.pt``: saved ``torch.Tensor`` of shape ``(n_chunks, num_tokens)`` or a
        ``dict[str, torch.Tensor]`` (such as balanced multi-source eval sets).
    """

    def __init__(
        self,
        path,
        num_tokens,
        to_input_and_target=NextTokenObjective(),
        *,
        rank=0,
        world_size=1,
        shuffle: bool | str = False,
        seed: int = 2026,
        start_chunk: int = 0,
        end_chunk: int | None = None,
    ):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Expected world_size >= 1 and 0 <= rank < world_size")
        if shuffle not in (False, True, "after_first"):
            raise ValueError(
                f"Expected shuffle in (False, True, 'after_first'), got {shuffle!r}"
            )
        self.path = os.fspath(path)
        self.num_tokens = int(num_tokens)
        self.to_input_and_target = to_input_and_target
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.seed = int(seed)
        self._epoch = 0

        lower = self.path.lower()
        if lower.endswith(".u16"):
            self._kind = "u16"
            meta_path = os.path.splitext(self.path)[0] + ".json"
            n_chunks = None
            if os.path.isfile(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                meta_len = int(meta.get("chunk_len", self.num_tokens))
                if meta_len != self.num_tokens:
                    raise ValueError(
                        f"Shard {self.path} has chunk_len={meta_len}, expected {self.num_tokens}"
                    )
                if "n_chunks" in meta:
                    n_chunks = int(meta["n_chunks"])
            n_u16 = os.path.getsize(self.path) // 2
            max_chunks = n_u16 // self.num_tokens
            if max_chunks == 0:
                raise ValueError(
                    f"Shard {self.path} has {n_u16} uint16 values, fewer than num_tokens={self.num_tokens}"
                )
            self.n_chunks = min(n_chunks, max_chunks) if n_chunks is not None else max_chunks
            self._pt_chunks = None
        elif lower.endswith(".pt"):
            self._kind = "pt"
            obj = torch.load(self.path, map_location="cpu", weights_only=False)
            if isinstance(obj, dict):
                tensors = [torch.as_tensor(v, dtype=torch.long) for v in obj.values() if len(v) > 0]
                chunks = torch.cat(tensors, dim=0) if tensors else torch.empty((0, self.num_tokens), dtype=torch.long)
            else:
                chunks = torch.as_tensor(obj, dtype=torch.long)
            if chunks.ndim != 2 or chunks.shape[1] != self.num_tokens:
                raise ValueError(
                    f"Tensor shard {self.path} has shape {tuple(chunks.shape)}, expected (*, {self.num_tokens})"
                )
            self._pt_chunks = chunks.contiguous()
            self.n_chunks = int(self._pt_chunks.shape[0])
        else:
            raise ValueError(f"Unsupported token shard extension for {self.path!r}")

        self.start_chunk = max(0, min(int(start_chunk), self.n_chunks))
        self.end_chunk = (
            self.n_chunks
            if end_chunk is None
            else max(self.start_chunk, min(int(end_chunk), self.n_chunks))
        )
        self.cursor = self.start_chunk
        self._pos_in_epoch = 0

        pool_n = self.end_chunk - self.start_chunk
        print(
            f"loaded token shard {self.path}: {pool_n:,} chunks "
            f"[{self.start_chunk:,}..{self.end_chunk:,}) x {self.num_tokens} tokens "
            f"({pool_n * (self.num_tokens - 1) / 1e6:.2f}M train tokens)"
        )

    def state_dict(self) -> dict:
        return {
            "cursor": int(self.cursor),
            "epoch": int(self._epoch),
            "pos_in_epoch": int(self._pos_in_epoch),
        }

    def load_state_dict(self, state: dict):
        if not isinstance(state, dict):
            return
        cur = int(state.get("cursor", self.start_chunk))
        self.cursor = max(self.start_chunk, min(cur, self.end_chunk))
        self._epoch = max(0, int(state.get("epoch", 0)))
        self._pos_in_epoch = max(0, int(state.get("pos_in_epoch", 0)))

    def __len__(self):
        pool_n = max(0, self.end_chunk - self.start_chunk)
        return (pool_n - self.rank + self.world_size - 1) // self.world_size

    def __iter__(self):
        epoch = self._epoch
        worker = torch.utils.data.get_worker_info()
        pool_n = self.end_chunk - self.start_chunk
        if pool_n <= 0:
            return

        do_shuffle = self.shuffle is True or (self.shuffle == "after_first" and epoch > 0)
        if do_shuffle:
            rng = np.random.default_rng(self.seed + epoch)
            order = self.start_chunk + rng.permutation(pool_n)
            order = order[self.rank :: self.world_size]
            if worker is not None:
                order = order[worker.id :: worker.num_workers]
            if self._pos_in_epoch > 0 and self._pos_in_epoch < len(order):
                order = order[self._pos_in_epoch :]
            start_pos = self._pos_in_epoch
        else:
            if self.cursor >= self.end_chunk:
                self.cursor = self.start_chunk
            base_start = self.cursor + self.rank
            step = self.world_size
            if worker is not None:
                base_start = self.cursor + self.rank + worker.id * self.world_size
                step = self.world_size * worker.num_workers
            order = range(base_start, self.end_chunk, step)
            start_pos = self._pos_in_epoch

        if self._kind == "u16":
            mm = np.memmap(
                self.path,
                dtype=np.uint16,
                mode="r",
                shape=(self.n_chunks, self.num_tokens),
            )
            for k, idx in enumerate(order):
                chunk = torch.from_numpy(np.array(mm[idx], dtype=np.int64))
                if not do_shuffle:
                    self.cursor = min(self.end_chunk, int(idx) - self.rank + self.world_size)
                self._pos_in_epoch = start_pos + k + 1
                yield self.to_input_and_target(chunk)
        else:
            chunks = self._pt_chunks
            for k, idx in enumerate(order):
                if not do_shuffle:
                    self.cursor = min(self.end_chunk, int(idx) - self.rank + self.world_size)
                self._pos_in_epoch = start_pos + k + 1
                yield self.to_input_and_target(chunks[int(idx)])

        self._epoch = epoch + 1
        self._pos_in_epoch = 0
        self.cursor = self.start_chunk


class SynchronizedDataLoader(torch.utils.data.DataLoader):
    """End a distributed epoch when the first rank runs out of batches.

    File shards can contain different numbers of chunks. Dropping the remaining
    batches on longer ranks keeps DDP forward/backward and evaluation in sync.
    """

    def __iter__(self):
        batches = super().__iter__()
        dist = torch.distributed
        if (
            not dist.is_available()
            or not dist.is_initialized()
            or dist.get_world_size() == 1
        ):
            yield from batches
            return

        device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl"
            else torch.device("cpu")
        )
        exhausted = object()
        while True:
            batch = next(batches, exhausted)
            has_batch = torch.tensor(batch is not exhausted, device=device)
            dist.all_reduce(has_batch, op=dist.ReduceOp.MIN)
            if not has_batch.item():
                return
            yield batch


class Tagger:
    def __init__(self, tag_file, max_tags=4, prefix=""):
        self.max_tags = max_tags
        self.path2tags = {}
        with open(tag_file, "r") as f:
            for line in f:
                path, *tags = line.split()
                self.path2tags[prefix + path] = tags

    def tags(self):
        return set(t for path_tags in self.path2tags.values() for t in path_tags)

    def tag_path(self, path):
        tags = []
        components = path.split("/")
        while len(components) > 0:
            tag = self.path2tags.get("/".join(components))
            if tag is not None:
                tags += tag
            components = components[:-1]

        if self.max_tags is not None:
            tags = tags[: self.max_tags]
            tags = tags + ["<|NUL|>"] * (self.max_tags - len(tags))
        random.shuffle(tags)
        return "".join(tags)


class Pad:
    def __init__(self, ctx, pad_id):
        self.ctx = ctx
        self.pad_id = pad_id

    def __call__(self, data):
        return data + [self.pad_id] * max(0, self.ctx - len(data))


class Align:
    def __init__(self, ctx, pad_id):
        self.ctx = ctx
        self.pad_id = pad_id

    def __call__(self, data):
        # align data to a multiple of ctx tokens by adding padding
        if len(data) % self.ctx != 0:
            data += [self.pad_id] * (self.ctx - len(data) % self.ctx)
        return data


class SeqWeightedLoss(torch.nn.Module):
    def __init__(self, beta=0.999, loss_fn=F.cross_entropy):
        super().__init__()
        self.beta = beta
        self.loss_fn = loss_fn

    def from_loss(self, loss, mask):
        with torch.no_grad():
            w = (loss * mask).sum(0) / mask.sum(0)
            w /= w.median()
            if not hasattr(self, "weight"):
                self.register_buffer("weight", w.detach())
            self.weight = self.beta * self.weight + (1 - self.beta) * w
        return loss / self.weight

    def forward(self, x, y, mask, reduction="none"):
        loss = self.loss_fn(x, y, reduction=reduction)
        return self.from_loss(loss, mask)


@torch.jit.script
def binary_entropy(logits, labels, reduction: str):
    # make one hot from labels
    labels = torch.zeros_like(logits).scatter_(1, labels.unsqueeze(1), 1.0)
    return F.binary_cross_entropy_with_logits(logits, labels, reduction=reduction).sum(
        1
    )


class NFKC:
    # Targeted UTF-8-decoded-as-Latin1 mojibake markers; avoids triggering slow pure-Python
    # ftfy.fix_text() on normal French uppercase letters like 'Âme' or 'CHÂTEAU'.
    _MOJIBAKE_MARKERS = (
        "Ã©", "Ã¨", "Ã ", "Ãª", "Ã®", "Ã´", "Ã»", "Ã§", "Ã‰", "Ãˆ", "Ã€",
        "â€™", "â€œ", "â€", "Â«", "Â»", "Â ", "\ufffd",
    )

    def __call__(self, text):
        if any(m in text for m in self._MOJIBAKE_MARKERS):
            return ftfy.fix_text(text, normalization="NFKC")
        return unicodedata.normalize("NFKC", text)
