import argparse
from contextlib import nullcontext
from typing import Optional
import readline
import torch
import sys
from types import SimpleNamespace
from papote.bpe import BPE
from papote.chatml import (
    format_chatml,
    generate_chatml_reply,
    generate_chatml_think_reply,
    is_chatml_checkpoint,
    is_think_checkpoint,
)
from papote.model import Transformer, load_checkpoint, transformer_from_checkpoint
from papote.sampler import default_sampler
from papote.interactive import build_sampler as interactive_sampler, Printer
from papote.utils import OptionsBase


class ReversePrompt:

    def __init__(self, bpe, reverse_prompt):
        self.bpe = bpe
        self.reverse_prompt = reverse_prompt

    def __call__(self, encoded):
        text = self.bpe.decode_text(encoded)
        return text.endswith(self.reverse_prompt)


class Options(OptionsBase):
    sep: Optional[str] = ''
    temperature: float = 0.7
    top_k: int = 30
    top_p: float = 0.9
    typical_p: Optional[float] = None
    cfg: Optional[float] = 3
    repeat_penalty: float = 0.8
    repeat_window: int = 32
    length: int
    from_: str

    def __init__(self, from_, length):
        super().__init__()
        self.from_ = from_
        self.length = length


def build_sampler(model, bpe, opts):
    reverse_prompt = ReversePrompt(bpe, opts.pop('from_') + '>')
    sampler = interactive_sampler(model, bpe, **opts)
    sampler.stopping_criterion = reverse_prompt
    sampler.event_handler.print_prompt = False
    return sampler


def run_chatml_repl(
    ckpt_path: str,
    *,
    system: str = '',
    think: bool = False,
    temperature: float = 0.72,
    top_p: float = 0.90,
    rep_penalty: float = 1.08,
    max_new: int = 128,
    device: Optional[str] = None,
) -> None:
    """Interactive ChatML (`<|STX|>role\\n...<|ETX|>`) REPL with live system-scene & CoT toggles."""
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    dtype = torch.bfloat16 if dev.type == 'cuda' else torch.float32
    model, bpe = load_checkpoint(ckpt_path, device=dev, dtype=dtype)
    messages: list[tuple[str, str]] = []
    if system:
        messages.append(('system', system))

    print(
        f'Papote ChatML REPL ({ckpt_path}) | think={think} T={temperature} top_p={top_p} rep={rep_penalty}\n'
        'Commands: !system <scene>, !think, !temp <f>, !top_p <f>, !rep <f>, !reset, !history, !exit\n'
    )
    if system:
        print(f'[system] {system}\n')

    while True:
        try:
            text = input('user> ').replace('\\n', '\n').strip()
        except EOFError:
            break
        if not text:
            continue
        if text.startswith('!'):
            parts = text.split(None, 1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ''
            if cmd == '!exit':
                break
            if cmd == '!reset':
                messages = [('system', system)] if system else []
                print('[reset conversation]')
                continue
            if cmd == '!think':
                think = not think
                print(f'[think={think}]')
                continue
            if cmd == '!system':
                system = arg
                if messages and messages[0][0] == 'system':
                    messages[0] = ('system', system)
                elif system:
                    messages.insert(0, ('system', system))
                print(f'[system] {system}')
                continue
            if cmd == '!history':
                print('\n````\n' + format_chatml(messages) + '````\n')
                continue
            if cmd == '!temp' and arg:
                temperature = float(arg)
                print(f'[temperature={temperature}]')
                continue
            if cmd == '!top_p' and arg:
                top_p = float(arg)
                print(f'[top_p={top_p}]')
                continue
            if cmd == '!rep' and arg:
                rep_penalty = float(arg)
                print(f'[rep_penalty={rep_penalty}]')
                continue
            print(f'[unknown command: {cmd}]')
            continue

        messages.append(('user', text))
        if think:
            print('\033[2mthought> ', end='', flush=True)
            thought, reply, _stopped = generate_chatml_think_reply(
                model,
                bpe,
                messages,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=rep_penalty,
                max_thought_tokens=96,
                max_reply_tokens=max_new,
                on_thought_token=lambda tok_s, _tid, _p: print(tok_s, end='', flush=True),
                on_reply_token=lambda tok_s, _tid, _p: None,
            )
            print('\033[0m')
            print(f'assistant> {reply}')
            messages.append(('thought', thought))
            messages.append(('assistant', reply))
        else:
            print('assistant> ', end='', flush=True)
            reply, _stopped = generate_chatml_reply(
                model,
                bpe,
                messages,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=rep_penalty,
                max_new_tokens=max_new,
                on_token=lambda tok_s, _tid, _p: print(tok_s, end='', flush=True),
            )
            print()
            messages.append(('assistant', reply))


if __name__ == '__main__':
    use_chatml = '--chatml' in sys.argv or '--think' in sys.argv or (
        len(sys.argv) >= 2
        and not sys.argv[1].startswith('-')
        and (len(sys.argv) == 2 or sys.argv[2].startswith('-'))
        and is_chatml_checkpoint(sys.argv[1])
    )
    if use_chatml or any(a.startswith('--') for a in sys.argv[1:]):
        ap = argparse.ArgumentParser(description='Papote ChatML interactive REPL')
        ap.add_argument('ckpt', help='Checkpoint path (.pt / .pth)')
        ap.add_argument('--chatml', action='store_true', help='Use ChatML <|STX|>/<|ETX|> format')
        ap.add_argument('--think', action='store_true', help='Enable social/world/plot <|STX|>thought CoT')
        ap.add_argument('--no-think', action='store_true', help='Disable CoT even on Think checkpoints')
        ap.add_argument('--system', default='', help='Scene / persona system prompt')
        ap.add_argument('--temperature', type=float, default=0.68)
        ap.add_argument('--top-p', type=float, default=0.90)
        ap.add_argument('--rep-penalty', type=float, default=1.08)
        ap.add_argument('--max-new', type=int, default=128)
        ap.add_argument('--device', default=None)
        args = ap.parse_args()
        auto_think = args.think or (not args.no_think and is_think_checkpoint(args.ckpt))
        run_chatml_repl(
            args.ckpt,
            system=args.system,
            think=auto_think,
            temperature=args.temperature,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            max_new=args.max_new,
            device=args.device,
        )
        sys.exit(0)

    model, bpe = load_checkpoint(sys.argv[1])

    opts = Options(sys.argv[2], int(model.context_size.item()))
    # Sample from the model
    sampler = build_sampler(model, bpe, dict(opts.__dict__))
    history = f'{opts.from_}>'
    print(f'{opts.from_}> ', end='')
    to_ = 'moi' if len(sys.argv) < 4 else sys.argv[3]
    use_cuda = next(model.parameters()).is_cuda
    cast = (
        torch.autocast('cuda', dtype=torch.bfloat16)
        if use_cuda
        else nullcontext()
    )
    with torch.inference_mode(), cast:
        while True:
            text = input(' ').replace('\\n', '\n')
            if not text:
                break

            if text.startswith('!'):
                if text == '!exit':
                    sys.exit(0)
                elif text == '!reset':
                    history = ''
                elif text == '!history':
                    print('\n````')
                    print(history)
                    print('````\n')
                else:
                    try:
                        opts.parse(text[1:])
                    except Exception as e:
                        continue
                print(f'{opts.from_}> ', end='')
                sampler = build_sampler(model, bpe, dict(opts.__dict__))
                continue
            history += f' {text}\n{to_}>'
            print(f'{to_}>', end='')
            history = sampler.sample(history)
