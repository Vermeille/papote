"""Score files in a corpus with a pretrained/WS checkpoint and output selected file paths.

Usage (two-phase WSD workflow):
  # Phase 1: Warmup + Stable on full corpus
  uv run python -m papote.train --model fim-xs --bpe x-bpe.json --data data/ \\
      --schedule wsd --phase ws --output-dir model_ws

  # Select clean easy files (writes one file path per line, zero disk duplication)
  uv run python -m papote.select_subset --checkpoint model_ws/ckpt_20000.pth \\
      --data data/ --keep-pct 25 --output easy_files.txt

  # Phase 2: Decay on the selected files, preserving full optimizer state via --resume
  uv run python -m papote.train --model fim-xs --resume model_ws/ckpt_20000.pth \\
      --data easy_files.txt --test-dir test/ --schedule wsd --phase decay \\
      --decay-iters <N> --max-steps 1 --min-lr-ratio 0.0 --output-dir model_wsd_final
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import math
import os
from pathlib import Path
import sys

import torch
import tqdm

from papote.bpe import BPE
from papote.experiments import EXPERIMENTS
from papote.model import transformer_from_checkpoint
from papote.utils import txt_extensions


def chunk_rep4_rate(token_ids: list[int] | torch.Tensor) -> float:
    """Fraction of repeated token 4-grams inside a sequence (0.0 = all unique)."""
    seq = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
    n4 = len(seq) - 3
    if n4 <= 0:
        return 0.0
    counts = Counter(tuple(seq[i : i + 4]) for i in range(n4))
    return 1.0 - len(counts) / n4


def has_whitespace_junk(text: str) -> bool:
    """Detect formatting-padding artifacts (4+ spaces or 4+ consecutive newlines)."""
    return ("    " in text) or ("\n\n\n\n" in text)


def collect_text_files(directory: str, extensions: set[str] | None = None) -> list[str]:
    """Recursively collect text files matching ``ChunkSampler`` rules (including ignore.txt)."""
    if os.path.isfile(directory):
        with open(directory, "r") as f:
            return [
                line.strip()
                for line in f
                if line.strip() and not line.lstrip().startswith("#")
            ]

    exts = {e.lower() for e in extensions} if extensions is not None else txt_extensions
    ignore_path = os.path.join(directory, "ignore.txt")
    ignore: set[str] = set()
    if os.path.exists(ignore_path):
        with open(ignore_path, "r") as f:
            ignore = set(f.read().split("\n"))

    files: list[str] = []
    for root, _dirs, filenames in os.walk(directory):
        for fname in filenames:
            fpath = os.path.join(root, fname)
            if not any(fname.lower().endswith(ext) for ext in exts):
                continue
            if fpath in ignore:
                continue
            files.append(fpath)
    files.sort()
    return files


@torch.no_grad()
def score_files_bpb(
    model: torch.nn.Module,
    files: list[str],
    bpe: BPE,
    ctx: int,
    *,
    batch_size: int = 32,
    max_rep4: float | None = 0.02,
    drop_ws_junk: bool = True,
    dedup: bool = True,
    min_tokens: int = 32,
    experiment: str = "base",
    device: torch.device | None = None,
    show_progress: bool = True,
) -> tuple[list[str], torch.Tensor, list[str]]:
    """Filter and score text files by bits-per-byte (BPB) under ``model``.

    Returns:
      - ``kept_files``: paths that passed hygiene filters and had >= ``min_tokens`` tokens
      - ``bpbs``: float32 tensor of exact per-file BPB (total nats / total bytes / ln 2)
      - ``dropped_files``: paths dropped by hygiene filters, deduplication, or length
    """
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    chunk_len = ctx + 1
    pad_id = bpe.token_to_id("<|NUL|>")
    soh_token = "<|SOH|>"
    exp = EXPERIMENTS[experiment](bpe, ctx)
    transform = exp.transforms()
    bl = torch.tensor(bpe.token_byte_lengths(), dtype=torch.float32, device=device)
    use_amp = device.type == "cuda"

    seen_hashes: set[bytes] = set()
    kept_files: list[str] = []
    dropped_files: list[str] = []
    file_nats: list[float] = []
    file_bytes: list[float] = []

    pending_chunks: list[list[int]] = []
    pending_file_idx: list[int] = []

    def flush_batch():
        if not pending_chunks:
            return
        max_l = max(len(c) for c in pending_chunks)
        fill_id = pad_id if pad_id is not None else 0
        inp = torch.full((len(pending_chunks), max_l), fill_id, dtype=torch.long, device=device)
        lengths = torch.empty(len(pending_chunks), dtype=torch.long, device=device)
        for bi, row in enumerate(pending_chunks):
            inp[bi, : len(row)] = torch.tensor(row, dtype=torch.long)
            lengths[bi] = len(row) - 1
        x, y = inp[:, :-1], inp[:, 1:]
        pos = torch.arange(y.shape[1], device=device).unsqueeze(0)
        mask = pos < lengths.unsqueeze(1)
        if pad_id is not None:
            mask = mask & y.ne(pad_id)

        ctx_mgr = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
        with ctx_mgr:
            tok_loss = model(x, output_ids=y).float()

        row_nats = (tok_loss * mask).sum(dim=1).cpu().tolist()
        row_bytes = (bl[y] * mask).sum(dim=1).cpu().tolist()
        for fidx, nats, nbytes in zip(pending_file_idx, row_nats, row_bytes):
            file_nats[fidx] += nats
            file_bytes[fidx] += nbytes

        pending_chunks.clear()
        pending_file_idx.clear()

    it = tqdm.tqdm(files, desc="Scoring files", disable=not show_progress)
    for fpath in it:
        with open(fpath, "r", errors="ignore") as f:
            raw_text = f.read()
        if drop_ws_junk and has_whitespace_junk(raw_text):
            dropped_files.append(fpath)
            continue
        if dedup:
            h = hashlib.blake2b(raw_text.encode("utf-8", errors="ignore"), digest_size=8).digest()
            if h in seen_hashes:
                dropped_files.append(fpath)
                continue
            seen_hashes.add(h)

        tokens = list(transform(soh_token + raw_text))
        if len(tokens) < max(2, min_tokens):
            dropped_files.append(fpath)
            continue

        # Check mean chunk 4-gram repetition so looping/corrupt files are dropped without false positives
        chunks = [tokens[s : s + chunk_len] for s in range(0, len(tokens), chunk_len) if len(tokens) - s >= 2]
        if max_rep4 is not None:
            mean_rep4 = sum(chunk_rep4_rate(c) for c in chunks) / len(chunks)
            if mean_rep4 >= max_rep4:
                dropped_files.append(fpath)
                continue

        fidx = len(kept_files)
        kept_files.append(fpath)
        file_nats.append(0.0)
        file_bytes.append(0.0)

        for c in chunks:
            pending_chunks.append(c)
            pending_file_idx.append(fidx)
            if len(pending_chunks) >= batch_size:
                flush_batch()

    flush_batch()

    if was_training:
        model.train()

    if not kept_files:
        return kept_files, torch.empty(0, dtype=torch.float32), dropped_files

    bpbs = torch.tensor(
        [n / max(b, 1.0) / math.log(2.0) for n, b in zip(file_nats, file_bytes)],
        dtype=torch.float32,
    )
    return kept_files, bpbs, dropped_files


def select_indices_by_bpb(
    bpbs: torch.Tensor,
    *,
    keep_pct: float = 25.0,
    min_pct: float = 0.0,
    max_bpb: float | None = None,
) -> torch.Tensor:
    """Return indices selected by BPB percentile band or absolute ceiling."""
    n = len(bpbs)
    if n == 0:
        return torch.empty(0, dtype=torch.long)
    if max_bpb is not None:
        mask = bpbs <= float(max_bpb)
        if min_pct > 0.0:
            lo = float(torch.quantile(bpbs, min_pct / 100.0).item())
            mask = mask & (bpbs >= lo)
        return torch.nonzero(mask, as_tuple=False).squeeze(-1)

    if not (0.0 <= min_pct < keep_pct <= 100.0):
        raise ValueError(f"Expected 0 <= min_pct < keep_pct <= 100, got ({min_pct}, {keep_pct})")
    order = torch.argsort(bpbs)
    lo_i = int(round(n * (min_pct / 100.0)))
    hi_i = max(lo_i + 1, int(round(n * (keep_pct / 100.0))))
    return order[lo_i:hi_i]


def load_checkpoint_model_and_bpe(
    checkpoint_path: str,
    bpe_path: str | None = None,
    device: torch.device | None = None,
):
    """Load a ``papote.train`` checkpoint (handling ``_orig_mod.`` prefixes) + its BPE."""
    import __main__
    from papote.train import LogCtxLoss

    if not hasattr(__main__, "LogCtxLoss"):
        __main__.LogCtxLoss = LogCtxLoss

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if bpe_path is not None:
        bpe = BPE.load(bpe_path)
    elif "bpe" in ckpt:
        bpe = BPE()
        bpe.load_state_dict(ckpt["bpe"])
    else:
        raise ValueError("Checkpoint has no embedded 'bpe'; please pass --bpe")

    model = transformer_from_checkpoint(ckpt)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state, strict=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    return model, bpe, ckpt


def main():
    parser = argparse.ArgumentParser(
        description="Self-score files with a WS checkpoint and output selected (or ignored) file paths."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to WS checkpoint (.pth)")
    parser.add_argument("--data", required=True, help="Input directory of text files (or file listing paths)")
    parser.add_argument("--output", default=None, help="Output text file (one path per line; defaults to stdout)")
    parser.add_argument(
        "--mode",
        default="keep",
        choices=["keep", "ignore"],
        help="'keep' outputs selected paths (default); 'ignore' outputs rejected paths for ignore.txt",
    )
    parser.add_argument("--bpe", default=None, help="Optional BPE path (default: use checkpoint BPE)")
    parser.add_argument("--ctx", type=int, default=512, help="Scoring chunk context length (default: 512)")
    parser.add_argument("--keep-pct", type=float, default=25.0, help="Keep lowest X%% clean files by BPB (default: 25)")
    parser.add_argument("--min-pct", type=float, default=0.0, help="Optional lower percentile cutoff (default: 0.0)")
    parser.add_argument("--max-bpb", type=float, default=None, help="Optional absolute BPB ceiling instead of --keep-pct")
    parser.add_argument("--max-rep4", type=float, default=0.02, help="Drop files with any chunk 4-gram repetition >= threshold (default: 0.02)")
    parser.add_argument("--keep-ws-junk", action="store_true", help="Do not drop files with 4+ spaces or 4+ newlines")
    parser.add_argument("--no-dedup", action="store_true", help="Disable exact file deduplication")
    parser.add_argument("--min-tokens", type=int, default=32, help="Drop files shorter than N tokens (default: 32)")
    parser.add_argument("--sort-by-bpb", action="store_true", help="Order output paths from lowest to highest BPB instead of alphabetically")
    parser.add_argument("--batch-size", type=int, default=32, help="Scoring batch size")
    parser.add_argument("--device", default=None, help="Device override (e.g. 'cuda' or 'cpu')")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, bpe, _ckpt = load_checkpoint_model_and_bpe(args.checkpoint, args.bpe, device=device)

    files = collect_text_files(args.data)
    kept_files, bpbs, dropped_files = score_files_bpb(
        model,
        files,
        bpe,
        args.ctx,
        batch_size=args.batch_size,
        max_rep4=args.max_rep4 if args.max_rep4 > 0 else None,
        drop_ws_junk=not args.keep_ws_junk,
        dedup=not args.no_dedup,
        min_tokens=args.min_tokens,
        device=device,
        show_progress=args.output is not None,
    )
    if len(kept_files) == 0:
        raise RuntimeError(f"No clean files passed hygiene filters in {args.data!r}")

    sel_idx = select_indices_by_bpb(
        bpbs,
        keep_pct=args.keep_pct,
        min_pct=args.min_pct,
        max_bpb=args.max_bpb,
    )
    sel_set = set(sel_idx.tolist())

    if args.mode == "keep":
        if args.sort_by_bpb:
            out_paths = [kept_files[i] for i in sel_idx.tolist()]
        else:
            out_paths = sorted(kept_files[i] for i in sel_set)
    else:
        rejected_clean = [kept_files[i] for i in range(len(kept_files)) if i not in sel_set]
        out_paths = sorted(dropped_files + rejected_clean)

    body = "\n".join(out_paths) + ("\n" if out_paths else "")
    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(body, encoding="utf-8")
        sel_bpbs = bpbs[sel_idx]
        print(
            f"Selected {len(sel_idx):,}/{len(kept_files):,} clean files "
            f"(dropped {len(dropped_files):,} junk/dup) -> wrote {len(out_paths):,} paths ({args.mode}) to {out_path} | "
            f"BPB=[{sel_bpbs.min().item():.4f}, {sel_bpbs.max().item():.4f}] (mean {sel_bpbs.mean().item():.4f})",
            file=sys.stderr,
        )
    else:
        sys.stdout.write(body)


if __name__ == "__main__":
    main()
