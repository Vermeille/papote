"""Stochastic Weight Averaging (SWA / EMA) over Papote training checkpoints.

Averages model weights from the rolling checkpoints of a Warmup-Stable (WS) run
to cancel peak-LR oscillation before entering WSD decay (or for standalone
anytime evaluation / inference).

Usage:
  # Average all rolling checkpoints in model_ws/ into a --resume-ready v_only SWA ckpt
  uv run python -m papote.swa model_ws/ -o model_ws/swa.pth

  # Average only the last 6 checkpoints with EMA weighting (weights-only for inference)
  uv run python -m papote.swa model_ws/ --last 6 --ema-decay 0.75 \\
      --mode weights_only -o model_ws/ema6_weights.pth

  # Decay from the SWA checkpoint at ~0.5x peak LR (avoids re-heating the SWA basin)
  uv run python -m papote.train --model fim-xs --resume model_ws/swa.pth \\
      --data data/ --ctx 2048 --rope-base 50000 --batch-size 4 \\
      --lr 0.001 --embed-lr 0.00665 --muon-lr 0.00707 \\
      --schedule wsd --phase decay --decay-iters 6000 --decay-curriculum h2e \\
      --output-dir model_decay
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import re
from typing import Iterable, Sequence

import torch

_STEP_RE = re.compile(r"(\d+)(?=\.[^.]+$)")


def _checkpoint_sort_key(path: Path) -> tuple[int, int, str]:
    match = _STEP_RE.search(path.name)
    if match is not None:
        return (0, int(match.group(1)), path.name)
    return (1, 0, path.name)


def discover_checkpoints(
    inputs: Sequence[str | Path],
    *,
    pattern: str = "ckpt_*.pth",
    last_n: int | None = None,
    exclude: Path | None = None,
) -> list[Path]:
    """Resolve checkpoint file paths from directories and/or explicit files.

    When scanning a directory, matches ``pattern``, skips ``*_best.pth`` and
    ``exclude``, and sorts checkpoints numerically by step suffix.
    """
    exclude_resolved = exclude.resolve() if exclude is not None else None
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            matched = []
            for cand in p.glob(pattern):
                if not cand.is_file():
                    continue
                if cand.name.endswith("_best.pth"):
                    continue
                if exclude_resolved is not None and cand.resolve() == exclude_resolved:
                    continue
                matched.append(cand)
            matched.sort(key=_checkpoint_sort_key)
            paths.extend(matched)
        elif p.is_file():
            if exclude_resolved is not None and p.resolve() == exclude_resolved:
                continue
            paths.append(p)
        else:
            raise FileNotFoundError(f"Checkpoint path does not exist: {p}")

    if last_n is not None:
        if last_n < 1:
            raise ValueError(f"Expected last_n >= 1, got {last_n}")
        paths = paths[-last_n:]

    if not paths:
        raise ValueError("No checkpoints found to average")
    return paths


def compute_weights(n: int, ema_decay: float | None = None) -> list[float]:
    """Return normalized averaging weights ordered oldest -> newest."""
    if n < 1:
        raise ValueError(f"Expected n >= 1, got {n}")
    if ema_decay is None:
        return [1.0 / n] * n
    if not (0.0 < ema_decay <= 1.0):
        raise ValueError(f"Expected 0 < ema_decay <= 1, got {ema_decay}")
    raw = [ema_decay ** (n - 1 - i) for i in range(n)]
    total = sum(raw)
    return [w / total for w in raw]


def zero_first_moments(opt_state: dict) -> tuple[dict, int, int]:
    """Zero AdamW ``exp_avg`` and Muon ``momentum_buffer`` while keeping ``exp_avg_sq``.

    Supports both single PyTorch optimizers and ``CompositeOptimizer`` state dicts.
    """
    out = copy.deepcopy(opt_state)
    sub_opts = out.get("optimizers", [out])
    n_zeroed = 0
    n_kept_v = 0
    for sub in sub_opts:
        if not isinstance(sub, dict):
            continue
        state = sub.get("state", {})
        if not isinstance(state, dict):
            continue
        for pstate in state.values():
            if not isinstance(pstate, dict):
                continue
            for key in ("exp_avg", "momentum_buffer"):
                if key in pstate and torch.is_tensor(pstate[key]):
                    pstate[key].zero_()
                    n_zeroed += 1
            if "exp_avg_sq" in pstate and torch.is_tensor(pstate["exp_avg_sq"]):
                n_kept_v += 1
    return out, n_zeroed, n_kept_v


def _sanitize_callbacks_for_swa(
    callbacks_obj: object, *, zero_moments: bool
) -> tuple[int, int, int]:
    """Walk nested torchelie callback state dicts to zero first moments and clear saved_fnames."""
    found_opt = 0
    total_zeroed = 0
    total_kept_v = 0

    def walk(obj: object) -> None:
        nonlocal found_opt, total_zeroed, total_kept_v
        if isinstance(obj, dict):
            if "saved_fnames" in obj and isinstance(obj["saved_fnames"], list):
                obj["saved_fnames"] = []
            if "last_best_name" in obj:
                obj["last_best_name"] = None
            if (
                zero_moments
                and "opt" in obj
                and isinstance(obj["opt"], dict)
                and ("optimizers" in obj["opt"] or "state" in obj["opt"])
            ):
                new_opt, nz, nv = zero_first_moments(obj["opt"])
                obj["opt"] = new_opt
                found_opt += 1
                total_zeroed += nz
                total_kept_v += nv
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(callbacks_obj)
    return found_opt, total_zeroed, total_kept_v


def _normalize_key(key: str) -> str:
    return key.replace("_orig_mod.", "")


def average_checkpoints(
    paths: Iterable[str | Path],
    output_path: str | Path,
    *,
    mode: str = "v_only",
    ema_decay: float | None = None,
) -> dict:
    """Average model weights across ``paths`` and save a Papote checkpoint to ``output_path``.

    Args:
        paths: Ordered checkpoint paths (oldest -> newest).
        output_path: Destination ``.pth`` file.
        mode:
            - ``"v_only"`` (default): Full ``--resume``-ready checkpoint copied from the
              latest checkpoint with averaged weights, zeroed first-moment buffers
              (``exp_avg`` / ``momentum_buffer``), and preserved AdamW ``exp_avg_sq``.
            - ``"weights_only"``: Compact checkpoint with averaged weights + BPE/model
              metadata for inference or ``--pretrained``.
            - ``"full_opt"``: Full ``--resume``-ready checkpoint keeping the latest
              checkpoint's untouched optimizer state.
        ema_decay: Optional exponential decay per checkpoint step in ``(0, 1]``.
            ``None`` performs uniform SWA.

    Returns:
        Summary dictionary with averaged checkpoint paths, weights, and optimizer stats.
    """
    if mode not in ("v_only", "weights_only", "full_opt"):
        raise ValueError(
            f"Unknown mode {mode!r}; expected 'v_only', 'weights_only', or 'full_opt'"
        )

    ckpt_paths = [Path(p) for p in paths]
    if not ckpt_paths:
        raise ValueError("Expected at least one checkpoint path")

    weights = compute_weights(len(ckpt_paths), ema_decay=ema_decay)

    acc: dict[str, torch.Tensor] | None = None
    last_ckpt: dict | None = None
    last_key_map: dict[str, str] | None = None
    last_sd_key = "model"

    for idx, (path, w) in enumerate(zip(ckpt_paths, weights)):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd_key = "model" if "model" in ck else "state_dict"
        raw_sd = ck[sd_key]
        norm_sd = {_normalize_key(k): v for k, v in raw_sd.items()}

        if acc is None:
            acc = {}
            for nk, tensor in norm_sd.items():
                if tensor.is_floating_point():
                    acc[nk] = tensor.detach().float() * w
                else:
                    acc[nk] = tensor.detach().clone()
        else:
            if set(norm_sd.keys()) != set(acc.keys()):
                raise ValueError(
                    f"Checkpoint {path} has mismatched model keys compared to {ckpt_paths[0]}"
                )
            for nk, tensor in norm_sd.items():
                if tensor.is_floating_point():
                    acc[nk].add_(tensor.detach().float(), alpha=w)
                else:
                    acc[nk] = tensor.detach().clone()

        if idx == len(ckpt_paths) - 1:
            last_ckpt = ck
            last_sd_key = sd_key
            last_key_map = {_normalize_key(k): k for k in raw_sd.keys()}
        else:
            del ck

    assert acc is not None and last_ckpt is not None and last_key_map is not None

    averaged_sd = {}
    for nk, orig_key in last_key_map.items():
        ref = last_ckpt[last_sd_key][orig_key]
        if acc[nk].is_floating_point():
            if nk.endswith(".inv_freq"):
                averaged_sd[orig_key] = acc[nk].float()
            else:
                averaged_sd[orig_key] = acc[nk].to(ref.dtype)
        else:
            averaged_sd[orig_key] = acc[nk]
    del acc

    n_opt_found = 0
    n_zeroed = 0
    n_kept_v = 0

    if mode == "weights_only":
        out_ckpt = {
            last_sd_key: averaged_sd,
            "swa_sources": [str(p) for p in ckpt_paths],
            "swa_weights": weights,
            "swa_mode": mode,
        }
        for meta_key in (
            "bpe",
            "model_type",
            "experiment",
            "model_spec",
            "cfg",
            "k_norm",
            "vocab_size",
            "context_size",
        ):
            if meta_key in last_ckpt:
                out_ckpt[meta_key] = last_ckpt[meta_key]
    else:
        out_ckpt = last_ckpt
        out_ckpt[last_sd_key] = averaged_sd
        out_ckpt["swa_sources"] = [str(p) for p in ckpt_paths]
        out_ckpt["swa_weights"] = weights
        out_ckpt["swa_mode"] = mode
        if "callbacks" in out_ckpt:
            n_opt_found, n_zeroed, n_kept_v = _sanitize_callbacks_for_swa(
                out_ckpt["callbacks"], zero_moments=(mode == "v_only")
            )
        if "test_loop" in out_ckpt:
            _sanitize_callbacks_for_swa(out_ckpt["test_loop"], zero_moments=False)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, out_path)

    return {
        "output": str(out_path),
        "mode": mode,
        "num_checkpoints": len(ckpt_paths),
        "sources": [str(p) for p in ckpt_paths],
        "weights": weights,
        "optimizers_updated": n_opt_found,
        "first_moments_zeroed": n_zeroed,
        "second_moments_preserved": n_kept_v,
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Average Papote checkpoints (SWA / EMA) for WSD decay or inference."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Checkpoint directory (e.g. model_ws/) or explicit .pth checkpoint files",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination path for the averaged checkpoint (.pth)",
    )
    parser.add_argument(
        "--last",
        type=int,
        default=None,
        help="Only average the last N checkpoints (default: all matched checkpoints)",
    )
    parser.add_argument(
        "--pattern",
        default="ckpt_*.pth",
        help="Glob pattern when scanning directories (default: ckpt_*.pth)",
    )
    parser.add_argument(
        "--mode",
        default="v_only",
        choices=["v_only", "weights_only", "full_opt"],
        help=(
            "Checkpoint mode: 'v_only' (default, --resume-ready with zeroed first moments "
            "and preserved AdamW exp_avg_sq), 'weights_only' (compact for inference/--pretrained), "
            "or 'full_opt' (keep latest optimizer state untouched)"
        ),
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=None,
        help="Optional EMA decay factor per checkpoint in (0, 1] (default: uniform SWA)",
    )
    args = parser.parse_args(argv)

    out_path = Path(args.output)
    paths = discover_checkpoints(
        args.inputs, pattern=args.pattern, last_n=args.last, exclude=out_path
    )
    print(
        f"[SWA] Averaging {len(paths)} checkpoints ({args.mode}, "
        f"{'uniform' if args.ema_decay is None else f'ema={args.ema_decay}'}): "
        f"{[p.name for p in paths]}",
        flush=True,
    )
    summary = average_checkpoints(
        paths, out_path, mode=args.mode, ema_decay=args.ema_decay
    )
    print(
        f"[SWA] Saved {summary['output']} ({summary['size_mb']:.1f} MB)",
        flush=True,
    )
    if args.mode == "v_only":
        print(
            f"[SWA] Optimizer state: zeroed {summary['first_moments_zeroed']} first-moment "
            f"buffers, preserved {summary['second_moments_preserved']} exp_avg_sq buffers. "
            "Tip: pass ~0.5x peak LR (--lr / --embed-lr / --muon-lr) when running WSD decay.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
