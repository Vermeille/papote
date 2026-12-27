import json
import os
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
import torch

from papote.utils import txt_extensions

try:
    from tokenizers import ByteLevelBPETokenizer
except ImportError:  # tokenizers >= 1.0 removed the legacy high-level wrapper
    ByteLevelBPETokenizer = None


def _new_empty_byte_bpe():
    if ByteLevelBPETokenizer is not None:
        return ByteLevelBPETokenizer(unicode_normalizer="nfkc")
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel()
    tok.decoder = decoders.ByteLevel()
    return tok


class BPE:
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer if tokenizer is not None else _new_empty_byte_bpe()
        self._compiled = None
        self.specials = {}

    def _backend(self):
        """Return a runnable tokenizer backend across tokenizers 0.x and 1.x."""
        if hasattr(self.tokenizer, "compile"):
            if self._compiled is None:
                self._compiled = self.tokenizer.compile()
            return self._compiled
        return self.tokenizer

    @property
    def vocab(self):
        return self._backend().get_vocab()

    def vocab_size(self) -> int:
        return int(self._backend().get_vocab_size())

    @staticmethod
    def load(directory):
        return BPE(tokenizer=Tokenizer.from_file(directory))

    def tokenize(self, text):
        be = self._backend()
        ids = be.encode(text).ids
        if hasattr(be, "decode_batch"):
            return be.decode_batch([[i] for i in ids])
        return [be.decode([i]) for i in ids]

    def encode_text(self, text):
        return self._backend().encode(text).ids

    def decode_text(self, ids, separator=None):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        be = self._backend()
        if separator is None:
            return be.decode(ids)
        tokens = [be.decode([i]) for i in ids]
        return separator.join(tokens)

    def token_byte_lengths(self):
        """Return source byte counts by token ID, with zero for special tokens."""
        be = self._backend()
        vocab = be.get_vocab()
        if hasattr(be, "added_tokens"):
            added_tokens = be.added_tokens
        else:
            added_tokens = be.get_added_tokens_decoder()
        lengths = [0] * len(vocab)
        for token, token_id in vocab.items():
            if token_id in added_tokens:
                added = added_tokens[token_id]
                lengths[token_id] = (
                    0 if added.special else len(added.content.encode("utf-8"))
                )
            else:
                # ByteLevel represents each source byte as one Unicode character.
                lengths[token_id] = len(token)
        return lengths

    def to_json_str(self) -> str:
        return self.tokenizer.to_str()

    @staticmethod
    def from_json_str(data: str) -> "BPE":
        return BPE(tokenizer=Tokenizer.from_str(data))

    def state_dict(self):
        return json.loads(self.tokenizer.to_str())

    def load_state_dict(self, state_dict):
        self.tokenizer = Tokenizer.from_str(json.dumps(state_dict))
        self._compiled = None

    def save(self, directory):
        self.tokenizer.save(directory)

    def learn(self, directory, target_vocab_size=4096, min_frequency=2):
        """Train a Byte-Level BPE tokenizer on all text files under ``directory``."""
        if not hasattr(self.tokenizer, "train"):
            raise RuntimeError(
                "BPE.learn() requires tokenizers < 1.0 (ByteLevelBPETokenizer.train was removed in tokenizers 1.x)."
            )
        files = []
        for root, _, filenames in os.walk(directory):
            for file in filenames:
                if not any(file.endswith(ext) for ext in txt_extensions):
                    print(f"Skipping {file} as it is not a text file.")
                    continue
                files.append(os.path.join(root, file))
        default_specials = [
            "<|NUL|>",
            "<|SOH|>",
            "<|STX|>",
            "<|ETX|>",
            "<|EOT|>",
            "<|ENQ|>",
            "<|ACK|>",
            "<|BEL|>",
            "<|BS|>",
            "<|HT|>",
        ]
        if len(default_specials) != len(set(default_specials)):
            raise ValueError("Default special tokens must be unique")
        print(f"Training on {len(files)} files.")
        self.tokenizer.train(
            files=files,
            vocab_size=target_vocab_size,
            min_frequency=min_frequency,
            special_tokens=default_specials,
        )
        self._compiled = None
        vocab = self.vocab
        for token in default_specials:
            self.specials[token] = vocab.get(token, None)

    def token_to_id(self, token):
        be = self._backend()
        if hasattr(be, "token_to_id"):
            return be.token_to_id(token)
        return be.get_vocab().get(token, None)

    def add_special(self, special: str):
        """Add a special token if not already present."""
        if self.token_to_id(special) is None:
            self.tokenizer.add_special_tokens([special])
            self._compiled = None
        self.specials[special] = self.token_to_id(special)
