# Papote Codebase Guide

This repository contains a from‑scratch PyTorch implementation of language-model
training, evaluation, Soul probing, and mechanistic interpretability tooling.
The `papote` package houses core modules; `model_specs` defines canonical
architecture ladders; `benchmarks/` stores locked evaluation assets and reference
scores; and `scripts/` holds shard-building and Trackio sync CLIs.

## Navigation
- Use `rg` (ripgrep) to search through the source tree.
- Core modules live under `papote/`.
- Locked eval chunks, canonical 16k French BPE, 157k French lexicon, and
  Santa/Qwen/SmolLM2 reference scores live under `benchmarks/`.
- Interactive HTML research documentation lives under `explanations/`.

## Important files and classes
- `papote/model.py` – canonical `Transformer`, `TransformerBlock`, `SelfAttention`
  (Qwen input gate, Santa `feat64` sigmoid posterior gate, K-only L2 key
  normalization `k_norm` with `scale=1.0`, `zero_q_init`, optional GQA and
  asymmetric `v_head_size`), `Canon` (with incremental conv state), `KVCache`
  (centralized pre-allocated KV + Canon cache with unpadded & left-padded batch
  support and `last_only` unembed), `Rotary` (with ABF `extend_context`),
  `dense_residual`, and unified `load_checkpoint` (supports both `.pth` and
  compact `_bf16.pt` snapshots with legacy `k_norm=False` compatibility).
- `papote/bpe.py` – HuggingFace `tokenizers`-backed BPE wrapper (`BPE`) with
  byte-length accounting for exact UTF-8 BPB.
- `papote/eval.py` – canonical UTF-8 BPB, calibration (`ent_bpb`, `gap`, `T*`),
  difficulty-band, and 5,000-resample 95% paired bootstrap evaluator (Papote & HF).
- `papote/probe.py` – audited Soul Probes v2 (40 exact-logprob minimal pairs,
  60 open-ended probes, 8 narrative/dialogue vibe scenes + 2 greedy anti-loop
  checks) with Qwen/SmolLM2/Santa reference leaderboard.
- `papote/mech.py` – mechanistic interpretability suite (`gates`, `rope` phantom
  gradients, `norms` & positional BPB, and exact Direct Logit Attribution `dla`).
- `papote/train.py`, `papote/swa.py`, `papote/select_subset.py` – canonical WSD +
  Muon/AdamW trainer (atomic checkpoints, exact shard-cursor resume, Flash/cuDNN
  SDPA guards, locked multi-source `eval*.pt` logging, SWA decay warmup,
  `--z-loss`, replay-safe `h2e-bpb v2`, `--save-bf16` with FP32 `inv_freq` /
  `--end-swa`), checkpoint averaging (`v_only` / `weights_only`, `.pth` & BF16
  `state_dict`), and offline file-level BPB subset selection.
- `papote/naming.py`, `papote/grow.py`, `papote/pipeline.py`, `papote/posttrain.py`,
  `papote/chatml.py` – canonical `<arch>-L<layers>-d<width>-v<gen>-<tokens>toks-<stage>`
  naming & `generated/models/` symlink registry, Orthogonal-Dual width growth and
  $W_q$-rescaled `k_norm=True` surgery, end-to-end `WS -> SWA -> WSD -> eval/probe -> post`
  pipeline planner/runner & task-vector `soup` merge, and ChatML + `--think`
  (`thought_weight=1.0`) SFT / `<|ETX|>`-safe DPO post-training.
- `papote/sampler.py`, `papote/inspector.py`, `papote/server.py`, `papote/chat.py`,
  `papote/interactive.py` – sampling helpers, Model Inspector tracing/web workbench
  (`papote/templates/inspector.html`, `papote/static/inspector.{css,js}`), and CLI REPLs.
- `model_specs/fim.py` – canonical `fim-*` and `santa-*` (`santa-mini` through
  `santa-l-wide`) architecture definitions.
- `scripts/build_fr_shard.py`, `scripts/sync_trackio.py`
  – zero-leakage `uint16` shard builder and idempotent Trackio uploader.

## Environment
This project relies on [`uv`](https://github.com/astral-sh/uv) for dependency
and virtual environment management. Install requirements with:

```bash
uv sync
```

Use `uv run` to execute commands inside the project's virtual environment, e.g.:

```bash
uv run pytest
uv run python -m papote.eval
```

## Running tests
Run the test suite with:

```bash
uv run pytest
```

Some tests exercise optional features and will be skipped if dependencies such
as CUDA or `torchelie` are unavailable. Note any skips in your report.

## Contribution guidelines
When submitting pull requests:

- Provide concise, descriptive commit messages.
- Run `uv run pytest` and include the command and results in the PR description.
- Ensure documentation and code changes follow the existing style conventions
  (PEP8 for Python).

## Research & Communication Guardrails
- **Be skeptical before claiming wins:** Never treat a single point estimate or
  small delta as signal without checking empirical noise (95% paired bootstrap
  CIs across chunks, seed-to-seed variance floor, per-source consistency, and
  single-chunk outliers). State explicitly when a difference is within noise.
- **Probe before training:** Challenge architectural hypotheses with cheap
  mechanistic, spectral, or causal probes first—preferably on CPU—rather than
  launching GPU runs just to keep the GPU busy.
- **Explain mechanisms in plain language:** Whenever introducing a new variant,
  gate, loss feature, or internal run slug, state the exact mathematical
  operation and architectural diff on first mention instead of using opaque
  names or jargon.
- **Respect shared local GPU resources:** Before launching training on the
  8 GiB RTX 4060 Ti, check `nvidia-smi` for free VRAM/contention (desktop apps
  like Lightroom can hold 6–7 GiB and trigger slow PCIe spillover). Run
  post-hoc weight/eval analysis on CPU when GPU is shared or unnecessary.
- **Verify visuals and secrets hygiene:** Always visually inspect generated
  PNG plots and exported PDF pages with `read_file` before presenting them.
  Never print or echo credentials from `../century-RL/.env`, and never create
  git commits unless explicitly requested.
- **Canonical model & checkpoint naming:** Always refer to and name models,
  checkpoints, plots, and logs using
  `<arch>-L<layers>-d<width>-v<gen>-<tokens>toks-<stage>` (e.g.,
  `santa-L8-d1024-v3-1.73Btoks-WS`), where `v<gen>` is strictly monotonic across
  lineage branches and `<stage>` tracks the pipeline:
  `WS` → `SWA` → `WSD` (decayed from `SWA`) → `chat` / `think` / experiment tag
  (e.g., `soup`, `groupchat`, `quietstar`) / `post` (combined post-training recipe).
- **Pure-2018 non-LLM-synthetic corpus ethos:** Never introduce LLM-generated
  synthetic text into training data. Treat unfiltered French prose, fanfic, and
  erotica as intentional project flavor rather than content to sanitize; keep
  personal chat archives (MSN/Messenger) scrubbed of raw handles and private
  identifiers in outputs.
