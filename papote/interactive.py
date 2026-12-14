from contextlib import nullcontext
from typing import Optional
import readline
import torch
import sys
from types import SimpleNamespace
from colored import fg, bg, attr
from papote.bpe import BPE
from papote.model import Transformer, load_checkpoint, transformer_from_checkpoint
import papote.sampler as S
from papote.utils import OptionsBase


class Printer:

    colors = [
        'red',
        'orange_red_1',
        'dark_orange',
        'orange_1',
        'yellow',
        'light_green_2',
    ]

    def __init__(self, bpe, separator='', print_prompt=True):
        self.bpe = bpe
        self.separator = separator
        self.print_prompt = print_prompt

    def __call__(self, prompt, next_token, prob, logit):
        if next_token is None:
            if self.print_prompt:
                print(
                    self.bpe.decode_text(prompt, self.separator),
                    end=self.separator,
                    flush=True,
                )
        else:
            color = self.colors[int(min(float(prob), 0.99) * len(self.colors))]
            print(
                fg(color)
                + self.bpe.decode_text([int(next_token)])
                + attr("reset"),
                end=self.separator,
                flush=True,
            )


class Options(OptionsBase):
    sep: Optional[str] = ''
    temperature: float = 0.7
    top_k: int = 100
    top_p: float = 0.95
    typical_p: Optional[float] = None
    cfg: Optional[float] = 5
    repeat_penalty: float = 0.9
    repeat_window: int = 16
    length: int

    def __init__(self, length):
        super().__init__()
        self.length = length


def build_sampler(model, bpe, **kwargs):
    sep = kwargs.pop('sep', '')
    sampler = S.default_sampler(model, bpe, **kwargs)
    sampler.event_handler = Printer(bpe, sep)
    return sampler


if __name__ == '__main__':
    model, bpe = load_checkpoint(sys.argv[1])

    opts = Options(int(model.context_size.item()))
    sampler = build_sampler(model, bpe, **opts.__dict__)
    use_cuda = next(model.parameters()).is_cuda
    cast = (
        torch.autocast('cuda', dtype=torch.bfloat16)
        if use_cuda
        else nullcontext()
    )
    # Sample from the model
    with torch.inference_mode(), cast:
        while True:
            print(opts.__dict__)
            try:
                text = input('>>> ')
            except EOFError:
                sys.exit(0)

            if not text:
                continue
            text = text.replace('\\n', '\n')

            if text.startswith('!'):
                try:
                    opts.parse(text[1:])
                except Exception as e:
                    continue
                sampler = build_sampler(model, bpe, **opts.__dict__)
                continue

            out = sampler.sample(text)
            print()
