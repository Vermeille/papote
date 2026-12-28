import torch
from typing import List, Optional
from contextlib import suppress
import torch.nn.functional as F
from papote.data_utils import NFKC


class RawLogits:

    def __call__(self, logits, idx, prompt):
        return logits, idx


class ForbiddenTokens:

    def __init__(self, forbidden: List[int]):
        self.forbidden = torch.tensor(forbidden)

    def __call__(self, logits, idx, prompt):
        logits[self.forbidden] = -float('inf')
        return logits, idx


class CumulativeRepetitionPenalty:

    def __init__(self, penalty: float = 0.95, window: int = 32):
        self.penalty = penalty
        self.window = window

    def __call__(self, logits, idx, prompt):
        counts = torch.bincount(prompt[-self.window:],
                                minlength=max(idx.max(), prompt.max()) + 1)
        counts = torch.gather(counts, 0, idx)
        counts = self.penalty**counts.float()
        return logits * counts, idx


class FixedRepetitionPenalty:

    def __init__(self, penalty: float = 0.8, window: int = 32):
        self.penalty = penalty
        self.window = window

    def __call__(self, logits, idx, prompt):
        counts = torch.bincount(prompt[-self.window:],
                                minlength=max(idx.max(), prompt.max()) + 1)
        counts = torch.gather(counts, 0, idx)
        m = logits.min()
        return (logits - m) * torch.where(counts >= 1, self.penalty, 1.0), idx


class Temperature:

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def __call__(self, logits, idx, prompt):
        return logits / self.temperature, idx


class TopK:

    def __init__(self, k: int = 40):
        self.k = k

    def __call__(self, logits, idx, prompt):
        top_indices = torch.topk(logits, min(self.k, logits.shape[-1]))[1]
        return logits[top_indices], idx[top_indices]


class TopP:

    def __init__(self, p: float = 0.95):
        self.p = p

    def __call__(self, logits, idx, prompt):
        sorted_indices = torch.argsort(logits, descending=True)
        probs = F.softmax(logits[sorted_indices], dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        mask = cumulative_probs < self.p
        # Include the token that reaches the threshold, and keep at least one.
        mask[1:] = mask[:-1].clone()
        mask[0] = True
        if self.p >= 1:
            mask[:] = True
        selected = sorted_indices[mask]
        return logits[selected], idx[selected]


class MinP:

    def __init__(self, p: float = 0.1):
        self.p = p

    def __call__(self, logits, idx, prompt):
        probs = F.softmax(logits, dim=-1)
        max_probs = probs.max(dim=-1).values
        keep = probs > max_probs * self.p
        print('keep', keep.float().sum().item())
        return logits[keep], idx[keep]

class Typical:

    def __init__(self, p: Optional[float]):
        self.p = p

    def __call__(self, logits, idx, prompt):
        if self.p is None:
            return logits, idx
        normalized = F.log_softmax(logits, dim=-1)
        entropy = torch.special.entr(normalized.exp()).sum(dim=-1)
        shifted = torch.abs(-normalized - entropy)
        typical_sorted = torch.argsort(shifted, dim=-1)
        typical_probs = normalized.exp()[typical_sorted].cumsum(dim=-1)
        mask = typical_probs < self.p
        mask[1:] = mask[:-1].clone()
        mask[0] = True
        if self.p >= 1:
            mask[:] = True
        selected = typical_sorted[mask]
        return logits[selected], idx[selected]


class StopTooLong:

    def __init__(self, max_length: int = 1024):
        self.max_length = max_length

    def __call__(self, prompt):
        return len(prompt) >= self.max_length


class StopOnEos:

    def __init__(self, eos: int):
        self.eos = eos

    def __call__(self, prompt):
        return prompt[-1] == self.eos


class LogitsComposite:

    def __init__(self, *samplers):
        self.samplers = samplers

    def __call__(self, logits, idx, prompt):
        for sampler in self.samplers:
            logits, idx = sampler(logits, idx, prompt)
        return logits, idx


class StopComposite:

    def __init__(self, *stoppers):
        self.stoppers = stoppers

    def __call__(self, prompt):
        for stopper in self.stoppers:
            if stopper(prompt):
                return True
        return False


class NullEventHandler:

    def __call__(self, encoded, next_token, prob, logit):
        pass


class PromptPassthrough:

    def __call__(self, prompt):
        return prompt


class Sampler:

    def __init__(self,
                 model,
                 bpe,
                 logits_policy=RawLogits(),
                 stopping_criterion=StopTooLong(1024),
                 event_handler=NullEventHandler(),
                 prompt_processor=PromptPassthrough()):
        self.model = model
        self.bpe = bpe
        self.ctx_len = model.context_size
        self.logits_policy = logits_policy
        self.stopping_criterion = stopping_criterion
        self.event_handler = event_handler
        self.prompt_processor = prompt_processor

    @torch.no_grad()
    def sample(self, prompt):
        model = self.model
        bpe = self.bpe

        rank = next(model.parameters()).device
        ctx_len = int(self.ctx_len)
        cache = (
            model.make_kv_cache(1, max_seq_len=ctx_len, device=rank)
            if hasattr(model, "make_kv_cache")
            else None
        )
        model.eval()
        prompt = NFKC()(prompt)
        encoded = bpe.encode_text(prompt)
        with suppress(KeyboardInterrupt):
            self.event_handler(encoded, None, None, None)
            while not self.stopping_criterion(encoded):
                encoded = self.prompt_processor(encoded)

                win = encoded[-ctx_len:]
                prompt_t = torch.tensor(win, dtype=torch.long)

                if cache is not None:
                    raw_lg = cache.step_window(model, win, last_only=True)[0, 0].float().cpu()
                else:
                    raw_lg = model((prompt_t[None]).to(rank), None)[0][-1].float().cpu()
                logits = F.log_softmax(raw_lg, dim=-1)
                idx = torch.arange(logits.shape[-1])

                cfg_logits, idx = self.logits_policy(logits, idx, prompt_t)

                probs = F.softmax(cfg_logits, dim=-1)
                next_idx = torch.multinomial(probs, 1).item()
                next_token = idx[next_idx].item()

                self.event_handler(encoded, next_token, probs[next_idx],
                                   cfg_logits[next_idx])

                encoded.append(next_token)
            return bpe.decode_text(encoded)

    @torch.no_grad()
    def sample_batch(self, prompts: List[str]) -> List[str]:
        """Generate continuations for multiple prompts in batched KV+Canon-cached forwards."""
        if not prompts:
            return []
        if len(prompts) == 1:
            return [self.sample(prompts[0])]

        model = self.model
        bpe = self.bpe
        nfkc = NFKC()
        encoded_list = [bpe.encode_text(nfkc(p)) for p in prompts]

        device = next(model.parameters()).device
        ctx_len = int(self.ctx_len)
        model.eval()

        # Fast left-padded KV+Canon-cached batched path when prompt_processor is passthrough
        if hasattr(model, "make_kv_cache") and isinstance(self.prompt_processor, PromptPassthrough):
            active = [i for i, enc in enumerate(encoded_list) if not self.stopping_criterion(enc)]
            if not active:
                return [bpe.decode_text(enc) for enc in encoded_list]

            # Left-pad active prompts to max prompt length (clamped to ctx_len - 1)
            pad_id = bpe.token_to_id("<|EOT|>")
            if pad_id is None:
                pad_id = 0
            wins = [encoded_list[i][-(ctx_len - 1) :] if ctx_len > 1 else encoded_list[i][-1:] for i in active]
            max_p = max(len(w) for w in wins)
            bsz = len(active)
            x_pref = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
            am_pref = torch.zeros((bsz, max_p), dtype=torch.bool, device=device)
            for row, w in enumerate(wins):
                x_pref[row, max_p - len(w) :] = torch.tensor(w, dtype=torch.long, device=device)
                am_pref[row, max_p - len(w) :] = True

            cache = model.make_kv_cache(bsz, max_seq_len=ctx_len, device=device)
            use_pad_mask = not bool(am_pref.all().item())
            batch_logits = F.log_softmax(
                model(
                    x_pref,
                    kv_cache=cache,
                    last_only=True,
                    attention_mask=am_pref if use_pad_mask else None,
                )[:, 0, :].float(),
                dim=-1,
            ).cpu()

            done = [False] * bsz
            while True:
                next_ids = [pad_id] * bsz
                any_active = False
                for row, i in enumerate(active):
                    if done[row]:
                        continue
                    win_t = torch.tensor(encoded_list[i][-ctx_len:], dtype=torch.long)
                    logits = batch_logits[row]
                    idx = torch.arange(logits.shape[-1])
                    cfg_logits, idx = self.logits_policy(logits, idx, win_t)
                    probs = F.softmax(cfg_logits, dim=-1)
                    nxt = int(idx[torch.multinomial(probs, 1).item()].item())
                    encoded_list[i].append(nxt)
                    next_ids[row] = nxt
                    if self.stopping_criterion(encoded_list[i]):
                        done[row] = True
                    else:
                        any_active = True

                if not any_active:
                    break
                if cache.seq_len >= ctx_len:
                    # Roll over any unfinished rows cleanly with single-stream cached sampler
                    for row, i in enumerate(active):
                        if not done[row]:
                            row_cache = model.make_kv_cache(1, max_seq_len=ctx_len, device=device)
                            while not self.stopping_criterion(encoded_list[i]):
                                win = encoded_list[i][-ctx_len:]
                                win_t = torch.tensor(win, dtype=torch.long)
                                lg = F.log_softmax(
                                    row_cache.step_window(model, win, last_only=True)[0, 0].float().cpu(),
                                    dim=-1,
                                )
                                idx = torch.arange(lg.shape[-1])
                                cfg_logits, idx = self.logits_policy(lg, idx, win_t)
                                probs = F.softmax(cfg_logits, dim=-1)
                                encoded_list[i].append(int(idx[torch.multinomial(probs, 1).item()].item()))
                    break

                nxt_t = torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(1)
                batch_logits = F.log_softmax(
                    model(nxt_t, kv_cache=cache, last_only=True)[:, 0, :].float(),
                    dim=-1,
                ).cpu()

            return [bpe.decode_text(enc) for enc in encoded_list]

        # Fall back to sequential sampling if prompts start with unequal lengths or custom prompt_processor.
        if len({len(e) for e in encoded_list}) != 1:
            return [self.sample(p) for p in prompts]

        active = [
            i for i, enc in enumerate(encoded_list)
            if not self.stopping_criterion(enc)
        ]
        while active:
            step_windows = []
            for i in active:
                encoded_list[i] = self.prompt_processor(encoded_list[i])
                step_windows.append(encoded_list[i][-ctx_len:])
            if len({len(w) for w in step_windows}) != 1:
                for i in active:
                    while not self.stopping_criterion(encoded_list[i]):
                        encoded_list[i] = self.prompt_processor(encoded_list[i])
                        win = torch.tensor(encoded_list[i][-ctx_len:], dtype=torch.long)
                        logits = F.log_softmax(
                            model(win[None].to(device), None)[0][-1].float().cpu(),
                            dim=-1,
                        )
                        idx = torch.arange(logits.shape[-1])
                        cfg_logits, idx = self.logits_policy(logits, idx, win)
                        probs = F.softmax(cfg_logits, dim=-1)
                        next_token = idx[torch.multinomial(probs, 1).item()].item()
                        encoded_list[i].append(next_token)
                break

            batch = torch.tensor(step_windows, dtype=torch.long, device=device)
            batch_logits = F.log_softmax(model(batch, None)[:, -1, :].float(), dim=-1).cpu()
            next_active = []
            for row_idx, i in enumerate(active):
                win_t = torch.tensor(step_windows[row_idx], dtype=torch.long)
                logits = batch_logits[row_idx]
                idx = torch.arange(logits.shape[-1])
                cfg_logits, idx = self.logits_policy(logits, idx, win_t)
                probs = F.softmax(cfg_logits, dim=-1)
                next_idx = torch.multinomial(probs, 1).item()
                encoded_list[i].append(idx[next_idx].item())
                if not self.stopping_criterion(encoded_list[i]):
                    next_active.append(i)
            active = next_active

        return [bpe.decode_text(enc) for enc in encoded_list]


class PromptCFG:

    def __init__(self, model, cfg, bpe):
        self.model = model
        self.prompt = []
        self.prev_len = 10000000
        self.cfg = cfg
        self.device = next(model.parameters()).device
        self.bpe = bpe
        self._u_cache = (
            model.make_kv_cache(1, device=self.device)
            if hasattr(model, "make_kv_cache")
            else None
        )

    @staticmethod
    def list_startswith(l, prefix):
        return len(l) >= len(prefix) and all(l[i] == prefix[i]
                                             for i in range(len(prefix)))

    def __call__(self, logits, idx, prompt):
        # Detect if the prompt has changed (new sampling run)
        if len(prompt) < self.prev_len:
            self.prompt = list(prompt)
            if self._u_cache is not None:
                self._u_cache.reset()
        self.prev_len = len(prompt)
        # Remove the saved prompt from the beginning of the current prompt
        # Warning: we have to account for the fact that the prompt may start to
        # be out of the context window
        for i in range(len(self.prompt)):
            if self.list_startswith(prompt, self.prompt[i:]):
                prompt = prompt[len(self.prompt) - i:]
                break
        else:
            # If the prompt hasn't changed, we don't need to do anything
            return logits, idx
        if len(prompt) <= 3:
            return logits, idx

        if self._u_cache is not None:
            u_raw = self._u_cache.step_window(
                self.model, [int(t) for t in prompt.tolist()], last_only=True
            )[0, 0].float().cpu()
        else:
            u_raw = self.model(prompt[None].to(self.device))[0][-1].float().cpu()
        unconditional_logits = F.log_softmax(u_raw, dim=-1)

        cond_logits = F.log_softmax(logits, dim=-1)
        cfg_logits = self.cfg * cond_logits + (1 -
                                               self.cfg) * unconditional_logits
        return cfg_logits, idx


class ForbiddenLogits:

    def __init__(self, forbidden):
        self.forbidden = forbidden

    def __call__(self, logits, idx, prompt):
        mask = torch.full_like(idx, True, dtype=torch.bool)
        mask[torch.tensor(self.forbidden)] = False
        return logits[mask], idx[mask]


def candidates_for_continuation(vocab: list[bytes],
                                continuation: bytes) -> list[int]:
    # TODO: use a trie (Copilot's suggestion. I thought about it too but are we
    # gaining much and is it worth the complexity?)
    candidates = [
        i for i, token in enumerate(vocab)
        if continuation.startswith(token) or token.startswith(continuation)
    ]
    candidates.sort(key=lambda i: len(vocab[i]), reverse=True)
    return candidates


def tokenize_continuation(
        vocab: list[bytes],
        continuation: bytes) -> tuple[list[int], list[int], bytes]:
    tokens = []
    while True:
        candidates = candidates_for_continuation(vocab, continuation)
        assert len(candidates) > 0, f'No candidates for {continuation}'
        token = vocab[candidates[0]]
        if continuation.startswith(token):
            tokens.append(candidates[0])
            continuation = continuation[len(token):]
        else:
            return tokens, candidates, continuation


class TokenHealer:

    def __init__(self, vocab: list[bytes]):
        self.vocab = vocab
        self.num_rollback_chars = max(len(token) for token in vocab)
        self.continuation = b''
        self.first = True
        self.candidates = None

    def prompt_processor(self, tokens: list[int]) -> list[int]:
        if self.first:
            self.first = False
            # backtrack as many tokens / characters as the longest token
            continuation = b''
            while len(continuation) < self.num_rollback_chars and len(
                    tokens) > 1:
                continuation = self.vocab[tokens[-1]] + continuation
                tokens = tokens[:-1]
        else:
            if self.continuation == b'':
                self.candidates = None
                return tokens
            assert (self.continuation.startswith(self.vocab[tokens[-1]])
                    or self.vocab[tokens[-1]].startswith(self.continuation))
            continuation = self.continuation[len(self.vocab[tokens[-1]]):]

        # restore unambiguous tokens from the continuation
        next_tokens, candidates, continuation = tokenize_continuation(
            self.vocab, continuation)
        tokens += next_tokens
        # set candidates
        self.candidates = candidates
        self.continuation = continuation
        return tokens

    def only_valid_logits(self, logits, idx, prompt):
        if self.candidates is None:
            return logits, idx
        mask = torch.full_like(idx, False, dtype=torch.bool)
        mask[torch.tensor(self.candidates)] = True
        return logits[mask], idx[mask]

    def __call__(self, *args):
        if len(args) == 1 and isinstance(args[0], list):
            return self.prompt_processor(args[0])
        elif len(args) == 3 and isinstance(args[0], torch.Tensor):
            return self.only_valid_logits(*args)
        else:
            raise ValueError(f'Invalid arguments: {args}')


def default_sampler(model,
                    bpe,
                    top_k=30,
                    top_p=0.95,
                    temperature=0.7,
                    length=1024,
                    repeat_penalty=0.8,
                    repeat_window=32,
                    typical_p=None,
                    cfg=None,
                    sep=''):
    healer = TokenHealer(bpe.vocab)
    policy = []

    if cfg is not None:
        policy.append(PromptCFG(model, cfg, bpe))

    policy += [
        #healer,
        #ForbiddenLogits([ bpe.specials['<|SYN|>'], bpe.specials['<|ETB|>'], bpe.specials['<|NAK|>'] ])
    ]
    policy += [
        #FixedRepetitionPenalty(repeat_penalty, repeat_window),
        TopK(top_k),
        TopP(top_p),
    ]

    if typical_p is not None:
        policy.append(Typical(typical_p))

    policy += [Temperature(temperature)]

    return Sampler(model,
                   bpe,
                   logits_policy=LogitsComposite(*policy),
                   stopping_criterion=StopTooLong(length),
                   #prompt_processor=healer
                   )
