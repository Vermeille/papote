# Papote
[![Tests](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Papote is a full reimplementation from scratch of generative language models.
It is mainly done as way to learn in depth the intricacies of writing and
training language models. The end goal is to train it on some conversation
archives and have a virtual double of myself.

It includes:

- A BPE reimplementation that may or may not be 100% correct, written in Cython
  for efficienty. Training and inference code.
- A base transformer with various architecture configurations.
- An interactive interface to play with prompting. And a chat interface.

Anyway, don't use Papote. It's not meant to be used in production. I'm just
building skill and understanding. Use HuggingFace.

## Installation

Papote can be installed from source using standard Python packaging tools.

Using `pip`:

```bash
pip install .
```

Using [`uv`](https://github.com/astral-sh/uv):

```bash
uv pip install .
```

## Development with `uv`

Papote manages its dependencies with [`uv`](https://github.com/astral-sh/uv).
After cloning the repository, install the project requirements with:

```bash
uv sync
```

This creates a `.venv` directory containing all dependencies. Run commands inside
this environment using `uv run`, for example:

```bash
uv run pytest                 # run the test suite
uv run python papote/chat.py  # start the chat interface
```

Training uses ordinary cross-entropy over all non-padding tokens by default.
Use `--experiment base` for ordinary next-token prediction, or
`--experiment weighted-loss` to enable positional loss weighting. Perplexity
uses unweighted losses in either mode.

Logged training and validation `loss` is unweighted cross-entropy in bits per byte,
summed over non-padding targets and divided by their source byte count. Special
tokens add no bytes. Perplexity is per byte (`2 ** loss`).

GPU training logs to Trackio on rank zero. Each project is named
`mylm-{experiment}_{model}-lr={lr}`, with `-finetune` appended when loading a
pretrained model. Scalars and HTML reports are logged directly; context losses
and position weights are logged as tables of positions and values. Training
flushes the run when it finishes or exits with an error.

Open the local dashboard with:

```bash
uv run trackio show
```

## Training Recipes

By default on CUDA, `papote.train` uses a hybrid **Muon + AdamW** optimizer with
width-scaled learning rates, LR-scaled Muon weight decay (matching AdamW's
effective per-step decay), and zero weight decay on input embeddings,
unembedding (`lm_head`), and 1D norm/bias parameters.

### Recommended: WSD + SWA + Half-LR `h2e` Decay + Context Extension

Warmup-Stable-Decay (WSD) lets you pretrain quickly at short context (`ctx=512`),
average the rolling WS checkpoints with **SWA** (`papote.swa`) to cancel peak-LR
oscillation, and then extend context length (`512 -> 2048` with ABF RoPE
`--rope-base 50000`) while sharpening prose quality during decay using the online
**hard-to-easy (`h2e`)** difficulty curriculum (`p40-p80` in the first half of
decay to concentrate learning on rich text, then `p10-p40` in the second half to
polish on clean prose while dropping both boilerplate `< p10` and noisy outliers
`> p80`):

```bash
# Phase 1: Warmup + Stable pretraining at ctx=512
uv run python -m papote.train \
    --model fim-xs \
    --bpe bpe.json \
    --data data/ \
    --ctx 512 \
    --batch-size 16 \
    --global-batch-size 16384 \
    --schedule wsd \
    --phase ws \
    --output-dir model_ws

# Phase 1.5: SWA over the rolling WS checkpoints (cancels peak-LR noise for free)
# Default --mode v_only zeroes stale first moments (exp_avg / momentum_buffer)
# while preserving AdamW exp_avg_sq (v_t) for clean --resume decay.
uv run python -m papote.swa model_ws/ -o model_ws/swa.pth

# Phase 2: Decay from SWA at ~0.5x peak LR + 4x context extension (ABF RoPE 50k) + h2e
# Lowering the starting decay LR (~0.5x peak) avoids re-heating the SWA basin.
uv run python -m papote.train \
    --model fim-xs \
    --resume model_ws/swa.pth \
    --data data/ \
    --ctx 2048 \
    --rope-base 50000 \
    --batch-size 4 \
    --global-batch-size 16384 \
    --lr 0.001 --embed-lr 0.00665 --muon-lr 0.00707 \
    --schedule wsd \
    --phase decay \
    --decay-iters 6000 \
    --decay-shape cosine \
    --min-lr-ratio 0.05 \
    --decay-curriculum h2e \
    --output-dir model_ctx2048_h2e
```

> **Note:** For `fim-xs` (`d=512`), the default auto peak LRs are `--lr 0.002`,
> `--embed-lr 0.0133`, `--muon-lr 0.01414`, so the values above are `0.5x` peak.
> If decaying directly from a non-SWA WS checkpoint instead, omit the LR overrides
> to decay from `1.0x` peak LR.

### Checkpoint Averaging (`papote.swa`)

`papote.swa` averages any directory of rolling checkpoints (sorted numerically by
step, skipping `*_best.pth`) or explicit checkpoint paths in FP32 on CPU:

```bash
# Resume-ready SWA checkpoint for half-LR WSD decay (default: --mode v_only)
uv run python -m papote.swa model_ws/ -o model_ws/swa.pth

# Compact weights-only checkpoint (last 6 checkpoints, EMA decay 0.75) for inference / anytime eval
uv run python -m papote.swa model_ws/ --last 6 --ema-decay 0.75 \
    --mode weights_only -o model_ws/ema6_weights.pth
```

Modes:
- `v_only` *(default)*: Full `--resume` checkpoint with averaged weights, zeroed AdamW `exp_avg` & Muon `momentum_buffer`, and preserved AdamW `exp_avg_sq`.
- `weights_only`: Compact checkpoint (`model`, `bpe`, `model_type`, `experiment`) for inference, `papote.chat`, or `--pretrained`.
- `full_opt`: Full `--resume` checkpoint keeping the latest checkpoint's optimizer state untouched.

### Single-Run WSD with Automatic `h2e` Decay

If you prefer a single run at fixed context length, `--phase full` runs
zero-overhead passthrough during Warmup + Stable and automatically activates the
online `h2e` curriculum during the final `--decay-iters`:

```bash
uv run python -m papote.train \
    --model fim-xs \
    --bpe bpe.json \
    --data data/ \
    --schedule wsd \
    --phase full \
    --decay-curriculum h2e \
    --output-dir model_wsd_h2e
```

### Offline File-Level Subset Selection

For domain-targeted or pre-filtered file lists (zero disk duplication), score a
corpus with a WS checkpoint using `papote.select_subset` and pass the resulting
path list to `--data`:

```bash
uv run python -m papote.select_subset \
    --checkpoint model_ws/ckpt_20000.pth \
    --data data/ \
    --min-pct 10 --keep-pct 50 \
    --output clean_files.txt
```

### Key WSD, Curriculum, and Context Flags

| Flag | Default | Purpose |
|---|---|---|
| `--schedule` | `cosine` | `cosine` or `wsd` (Warmup-Stable-Decay) |
| `--phase` | `ws` | WSD phase: `ws`, `decay` (use with `--resume`), or `full` |
| `--decay-iters` | `20%` of total | Microbatch count for the WSD decay phase |
| `--decay-shape` | `cosine` | Decay curve: `cosine`, `linear`, or `sqrt` |
| `--decay-curriculum` | `none` | `h2e` enables online self-scored `hard -> easy` filtering during decay |
| `--curriculum-hard-band` | `0.40,0.80` | BPB percentile band for the first half of `h2e` decay |
| `--curriculum-easy-band` | `0.10,0.40` | BPB percentile band for the second half of `h2e` decay |
| `--curriculum-split` | `0.5` | Decay progress fraction where `h2e` switches from hard to easy |
| `--ctx` | `512` | Context length; can be increased on `--resume` / `--pretrained` |
| `--rope-base` | `None` | RoPE theta (`10000` from scratch, preserved on `--resume`; e.g. `50000` for `ctx=2048` ABF) |

