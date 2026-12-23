# Papote
[![Tests](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Papote is a from-scratch PyTorch research codebase for training, probing, and
dissecting small French language models on a single consumer GPU (8 GiB RTX 4060 Ti).

## Installation & Tests

Papote uses [`uv`](https://github.com/astral-sh/uv) for dependency management:

```bash
uv sync
uv run pytest
```

## The Santa Architecture

Papote's canonical architecture (**Santa**) combines four validated upgrades over a
standard RoPE + SwiGLU decoder, trained with width-scaled **Muon + AdamW** and
`torch.compile` + BF16 Flash/cuDNN SDPA:

1. **Canon-4 local causal depthwise convolutions** (`Canon(d, k=4)`) before attention and MLP.
2. **Qwen input-dependent attention gate** (`sigmoid(W_g x)` fused into `qkv`).
3. **Santa per-head posterior gate** (`sigmoid(att @ W_go + b_go)` with `W_go ∈ R^{H × d_v × d_v}`, zero-initialized so step 0 is a smooth no-op).
4. **Dense scalar residual routing** (`dense_alphas`), where every sublayer and the final readout take a learned linear combination of all prior sublayer outputs (zero final RMSNorm, making Direct Logit Attribution exact).

Canonical specs in [model_specs/fim.py](file:///home/vermeille/papote/model_specs/fim.py):

| Spec | Width `D` | Layers `L` | Heads `H` (`d=64`) | SwiGLU `mlp_dim` | Backbone Params | Total Params (16k vocab) |
|---|---:|---:|---:|---:|---:|---:|
| `santa-mini` | 256 | 4 | 4 | 704 | 3.69M | 12.10M |
| `santa-xxs` | 384 | 6 | 6 | 1024 | 11.98M | 24.58M |
| `santa-xxs-wide` | 512 | 4 | 8 | 1344 | 13.78M | 30.58M |
| `santa-xs` | 512 | 8 | 8 | 1344 | 27.57M | 44.36M |
| `santa-xs-wide` | 640 | 6 | 10 | 1664 | 31.89M | 52.88M |
| `santa-s-wide` | 640 | 8 | 10 | 1664 | 42.53M | 63.52M |
| `santa-m-wide` | 768 | 8 | 12 | 1984 | 60.68M | 85.86M |

## Canonical French Benchmark & Reference Leaderboard

All evaluations use exact tokenizer-invariant **UTF-8 bits-per-byte (BPB)** on the
locked balanced evaluation sets in `benchmarks/assets/` (`eval512_balanced.pt`,
`eval2048_balanced.pt`) and the audited **Soul Probes v2** suite (40 minimal-pair
log-prob contrasts across subtext, theory of mind, plot causality, character voice,
coreference, and reality floor, plus 8 long narrative/dialogue vibe scenes).
Full structured reference numbers live in [benchmarks/reference_scores.json](file:///home/vermeille/papote/benchmarks/reference_scores.json).

| Model | Params (tot) | `EV2048 clean3` BPB ↓ | `EV2048 unique2` BPB ↓ | Calib Gap (`bpb-H`) | Soul Pairs (`ALL / 40`) ↑ | `SOUL / 24` ↑ | Vibe `rep4` ↓ | French `nw4` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **santa-m-wide (h2e v2 + endSWA4)** | **86M** (61M bb) | **0.97873** | **0.96569** | **+4.6m** | 33/40 (82.5%) | 20/24 (83.3%) | 11.4% | 0.11% |
| santa-m-wide (Uniform 1.214B) | 86M (61M bb) | 0.98050 | 0.96782 | +13.9m | 33/40 (82.5%) | 20/24 (83.3%) | **7.1%** | **0.00%** |
| santa-m-wide (WS_SWA10, 0 decay) | 86M (61M bb) | 0.99367 | 0.98110 | +6.2m | 34/40 (85.0%) | 21/24 (87.5%) | 16.1% | **0.00%** |
| Qwen3.5-0.8B-Base *(HF ref)* | 853M | 1.15084 | 1.15783 | -5.8m | **36/40 (90.0%)** | 21/24 (87.5%) | 11.5% | 0.17% |
| Qwen3-0.6B-Base *(HF ref)* | 596M | 1.14034 | 1.15550 | +3.3m | 35/40 (87.5%) | **22/24 (91.7%)** | 17.5% | 2.57% |
| SmolLM2-1.7B *(HF ref)* | 1,711M | 1.27149 | 1.27693 | +4.6m | 29/40 (72.5%) | 17/24 (70.8%) | 39.5% | 4.61% |
| SmolLM2-360M *(HF ref)* | 362M | 1.51708 | 1.51949 | +2.9m | 23/40 (57.5%) | 15/24 (62.5%) | 25.5% | 5.09% |
| SmolLM2-135M *(HF ref)* | 135M | 1.68365 | 1.68333 | -3.3m | 25/40 (62.5%) | 15/24 (62.5%) | 42.8% | 1.46% |

> `clean3` = `epub_classics + raw_fanfic + raw_x` (excludes the `epub_fantasy` Pratchett
> single-author outlier); `unique2` = `epub_classics + raw_x`.

## Evaluation, Probing & Mechanistic Tools

### 1. Exact UTF-8 BPB, Calibration & Bootstrap CIs (`papote.eval`)

Works on both full `.pth` checkpoints (`papote.train`), compact `_bf16.pt` snapshots
(`scripts/train_santa.py`), and any HuggingFace causal LM (`--hf-model`):

```bash
# Show canonical Santa + Qwen + SmolLM2 leaderboard
uv run python -m papote.eval

# Evaluate & compare two checkpoints with 95% paired bootstrap CIs
uv run python -m papote.eval \
    --ckpt generated/santa_m/ckpts/santa_m_wide_1214m_final_bf16.pt \
           generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt

# Benchmark an external HuggingFace model apples-to-apples in UTF-8 BPB
uv run python -m papote.eval --hf-model Qwen/Qwen3.5-0.8B-Base
```

### 2. Soul Probes v2 & Generative Vibe Check (`papote.probe`)

```bash
# Fast 40 minimal-pair log-prob check (~2s on GPU)
uv run python -m papote.probe --ckpt path/to/model_bf16.pt --mode pairs

# Full Soul Probes v2 (40 pairs + 60 open probes + 8 long vibe scenes + 2 greedy checks)
uv run python -m papote.probe --ckpt path/to/model_bf16.pt --mode all \
    --json-out probes.json --vibe-out vibe.txt
```

### 3. Mechanistic Interpretability (`papote.mech`)

Runs four CPU- or GPU-compatible diagnostics on any Papote checkpoint:
- `gates`: Qwen `W_g` SVD ranks, block-diagonal energy, `Q/K/V/O` subspace $R^2$, Santa `w_go`/`b_go`, Canon taps, and `dense_alphas`.
- `rope`: Exact RoPE phantom-gradient X-ray (`rot%` vs `rad%`, octave drift, relative-distance residual bias).
- `norms`: Per-layer `SA`/`MLP` update RMS, norm-confidence correlations, and positional BPB/entropy curve.
- `dla`: Exact Direct Logit Attribution & running Logit Lens (sublayers + top boosting/inhibiting heads).

```bash
uv run python -m papote.mech --ckpt path/to/model_bf16.pt --analysis all
```

## Training & Data Pipeline

### 1. Build a Zero-Leakage `uint16` French Shard (`scripts/build_fr_shard.py`)

Single-pass bounded-memory builder with French prose filtering, targeted NFKC
mojibake repair, SHA-1 + 3-anchor near-edition deduplication, 16-gram eval leakage
gating against `benchmarks/assets/eval*.pt`, and 16-bucket out-of-core global shuffle:

```bash
uv run python scripts/build_fr_shard.py \
    --corpus-root /path/to/corpus \
    --out-dir generated/santa_m/data
```

### 2. Train Santa with WSD + SWA + Replay-Safe `h2e v2` (`scripts/train_santa.py`)

```bash
# Fast 3-point LR sweep on shard tail (leaves offset=0 unseen)
uv run python scripts/train_santa.py --mode lr_probe --model santa-m-wide

# Full WSD pretraining (atomic rolling --resume + permanent WS checkpoint)
uv run python scripts/train_santa.py --mode train --model santa-m-wide --lr-scale 0.85 --resume

# Two-stage SWA -> low-LR (0.16x -> 0.05x) replay-safe h2e v2 + endSWA4 decay
uv run python scripts/train_santa.py --mode swa_h2e_v2 --model santa-m-wide \
    --swa-ckpt generated/santa_m/ckpts/santa_m_wide_swa10_ws_bf16.pt \
    --ws-opt-ckpt generated/santa_m/ckpts/santa_m_wide_ws_971m_full.pt
```

To sync JSONL logs to a Trackio server (`TRACKIO_SPACE_ID` / `TRACKIO_WRITE_TOKEN`):

```bash
uv run python scripts/sync_trackio.py \
    --project mylm-santa-m \
    --name santa-m-wide-swa10-h2e-v2 \
    --metrics-jsonl generated/santa_m/swa_h2e_v2_metrics.jsonl
```

### 3. General Trainer (`papote.train`), SWA (`papote.swa`) & Offline Subset Selection

For training directly from directories of text files (with online `h2e` curriculum,
`--ctx 2048 --rope-base 50000` ABF context extension, or offline file scoring):

```bash
uv run python -m papote.train --model santa-xs --bpe benchmarks/assets/general_16k_bpe.json \
    --data data/ --schedule wsd --phase full --decay-curriculum h2e --output-dir model_run

uv run python -m papote.swa model_run/ -o model_run/swa.pth
uv run python -m papote.select_subset --checkpoint model_run/swa.pth --data data/ --output clean.txt
```

## Interactive Model Inspector, Prompting, Chat & Research Docs

Launch the full **Papote Model Inspector** web workbench (live streaming generation
with probability/entropy/BPB token coloring and counterfactual branching, Layer × Head
Qwen/Santa gate & attention heatmaps, exact Logit Lens, Direct Logit Attribution,
Soul Probes v2 + Qwen/SmolLM2 comparison, and live `ev512`/`EV2048` evaluation):

```bash
# Auto-discovers the best local checkpoint (or pass a specific .pt / .pth path)
uv run python -m papote.server --port 5000
uv run python -m papote.server generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt

# Terminal CLIs
uv run python papote/interactive.py   # interactive completion REPL
uv run python papote/chat.py          # chat CLI
```

Interactive HTML experiment write-ups and PDF scaling reports live under
[explanations/](file:///home/vermeille/papote/explanations/index.html) and `reports/`.
