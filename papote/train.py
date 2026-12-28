from collections import deque
import html
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import random
import torchelie as tch
import trackio
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import torchelie.callbacks as tcb
from contextlib import nullcontext
from papote.sampler import Sampler, default_sampler
from papote.model import checkpoint_has_k_norm, list_models, make_transformer
import papote.data_utils as data
from papote.bpe import BPE
import papote.metrics as metrics
from papote.experiments import EXPERIMENTS


class _TrainingBudgetReached(Exception):
    """Internal control-flow signal raised when exact microbatch budget is reached."""


def atomic_torch_save(obj: dict, path: str | os.PathLike):
    """Crash-safe atomic checkpoint write via ``<path>.tmp`` + ``os.replace``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)


class AtomicCheckpoint(tcb.Checkpoint):
    """Drop-in ``tcb.Checkpoint`` writing via crash-safe ``.tmp`` + ``os.replace``."""

    def save(self, state):
        saved = tcb.recursive_state_dict(self.objects)
        nm = self.filename(state)
        atomic_torch_save(saved, nm)
        self.saved_fnames.append(nm)
        return saved

    def detach_save(self):
        import shutil

        src = self.saved_fnames[-1]
        nm = src.rsplit(".", 1)[0] + "_best.pth"
        tmp = nm + ".tmp"
        shutil.copyfile(src, tmp)
        os.replace(tmp, nm)
        if self.last_best_name is not None and self.last_best_name != nm:
            try:
                os.remove(self.last_best_name)
            except OSError:
                pass
        self.last_best_name = nm


def install_atomic_checkpoints(recipe):
    """Upgrade every ``tcb.Checkpoint`` on ``recipe`` to write atomically via ``os.replace``."""
    test_loop = getattr(recipe, "test_loop", None)
    cbs_holder = getattr(test_loop, "callbacks", None)
    cbs = getattr(cbs_holder, "cbs", None)
    if not isinstance(cbs, (list, tuple)):
        return
    for bucket in cbs:
        if not isinstance(bucket, (list, tuple)):
            continue
        for cb in bucket:
            if type(cb) is tcb.Checkpoint:
                cb.__class__ = AtomicCheckpoint


class BudgetStopCallback:
    """Stop training cleanly once the active phase reaches ``max_iters`` microbatches."""

    def __init__(self, max_iters: int, scheduler=None):
        self.max_iters = max(1, int(max_iters))
        self.scheduler = scheduler

    def on_batch_end(self, state):
        step = (
            int(self.scheduler.last_epoch)
            if self.scheduler is not None
            else (int(state.get("iters", 0)) + 1)
        )
        if step >= self.max_iters:
            raise _TrainingBudgetReached()


class EndSWACallback:
    """Accumulate ``n_snaps`` evenly spaced FP32 weight snapshots near the end of training."""

    def __init__(self, model, snap_iters: set[int], scheduler=None):
        self.model = model
        self.snap_iters = set(snap_iters)
        self.scheduler = scheduler
        self.acc: dict[str, torch.Tensor] | None = None
        self.count = 0

    @torch.no_grad()
    def on_batch_end(self, state):
        step = (
            int(self.scheduler.last_epoch)
            if self.scheduler is not None
            else (int(state.get("iters", 0)) + 1)
        )
        if step not in self.snap_iters:
            return
        sd = self.model.state_dict()
        if self.acc is None:
            self.acc = {
                k: (v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone())
                for k, v in sd.items()
            }
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    self.acc[k].add_(v.detach().cpu().float())
                else:
                    self.acc[k] = v.detach().cpu().clone()
        self.count += 1
        print(f"  [endSWA snap {self.count}/{len(self.snap_iters)}] iter {step:,}", flush=True)

    def averaged_bf16_state_dict(self) -> dict[str, torch.Tensor] | None:
        if self.acc is None or self.count == 0:
            return None
        return {
            k: (
                (v / self.count).float()
                if (v.is_floating_point() and k.endswith(".inv_freq"))
                else ((v / self.count).to(torch.bfloat16) if v.is_floating_point() else v)
            )
            for k, v in self.acc.items()
        }


def save_bf16_snapshot(
    basem,
    model_size: str,
    bpe: BPE,
    out_path: str | os.PathLike,
    *,
    state_dict: dict[str, torch.Tensor] | None = None,
    extra: dict | None = None,
):
    """Save a compact BF16 inference/eval snapshot loadable by ``papote.model.load_checkpoint``.

    Always preserves ``*.inv_freq`` RoPE buffers in ``float32`` so long-context ABF
    frequencies (e.g. ``rope_base=20000``) reload without BF16 quantization drift.
    """
    if state_dict is not None:
        sd = {
            k: (
                v.detach().cpu().float()
                if (v.is_floating_point() and k.endswith(".inv_freq"))
                else v.detach().cpu()
            )
            for k, v in state_dict.items()
        }
    else:
        sd = {
            k: (
                v.detach().cpu().float()
                if (v.is_floating_point() and k.endswith(".inv_freq"))
                else (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
            )
            for k, v in basem.state_dict().items()
        }
    models = list_models()
    cfg = dict(models[model_size]) if model_size in models else None
    if cfg is not None:
        if hasattr(basem, "k_norm"):
            cfg["k_norm"] = bool(basem.k_norm)
        blocks = getattr(basem, "transformer_blocks", None)
        if blocks and getattr(blocks[0].sa, "rotary", None) is not None:
            cfg["rope_base"] = float(blocks[0].sa.rotary.base)
    payload = {
        "model_spec": model_size,
        "cfg": cfg,
        "k_norm": bool(getattr(basem, "k_norm", False)),
        "vocab_size": bpe.vocab_size(),
        "context_size": int(basem.context_size.item()) if hasattr(basem, "context_size") else 512,
        "bpe": bpe.state_dict(),
        "state_dict": sd,
    }
    if extra:
        payload.update(extra)
    atomic_torch_save(payload, out_path)


def _sdpa_ctx(basem, device: torch.device):
    """Guard CUDA training with Flash/cuDNN SDPA when head dims match kernel requirements."""
    if device.type != "cuda":
        return nullcontext()
    blocks = getattr(basem, "transformer_blocks", None)
    if not blocks:
        return nullcontext()
    sa0 = getattr(blocks[0], "sa", None)
    if sa0 is None:
        return nullcontext()
    hd = getattr(sa0, "head_size", None)
    hdv = getattr(sa0, "v_head_size", hd)
    if hd == hdv and hd in (64, 128):
        return sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION])
    return nullcontext()


class BestAndWorst:
    def __init__(self, bpe, k=5):
        super().__init__()
        self.bpe = bpe
        self.k = k
        self.worst = []
        self.best = []

    def on_epoch_start(self, state):
        self.worst = []
        self.best = []

    @torch.no_grad()
    def on_batch_end(self, state):
        all = (
            self.best
            + self.worst
            + list(
                zip(
                    state["loss_per_sentence"],
                    (self.bpe.decode_text(xx) for xx in state["batch"][0]),
                )
            )
        )
        all.sort(key=lambda x: -x[0])
        self.worst = all[: self.k]
        self.best = all[-self.k :]

        if state["iters"] % 100 == 0:
            e = html.escape
            state["metrics"]["inspect"] = f"""<h3>Best</h3>
            <table>
            <tr><th>Loss</th><th>Text</th></tr>
            {''.join(f'<tr><td>{x[0]}</td><td>{e(repr(x[1]))}</td></tr>' for x
                in reversed(self.best))}
            </table>
            <h3>Worst</h3>
            <table>
            <tr><th>Loss</th><th>Text</th></tr>
            {''.join(f'<tr><td>{x[0]}</td><td>{e(repr(x[1]))}</td></tr>' for x in self.worst)}
            </table>
            """


class NumTokens:
    def __init__(self, pad_token):
        self.pad_token = pad_token
        self.num_tokens = 0

    @torch.no_grad()
    def on_batch_end(self, state):
        self.num_tokens += state["batch"][0].ne(self.pad_token).sum().item()
        state["metrics"]["num_tokens"] = self.num_tokens


class RandomPad:
    def __init__(self, pad_token):
        self.pad_token = pad_token

    def __call__(self, x):
        x, y = data.NextTokenObjective()(torch.tensor(x, dtype=torch.long))
        N = len(x)
        for _ in range(random.randrange(5)):
            num_pad_tokens = random.randint(0, 5)
            pos_pad_tokens = random.randint(1, len(x) - num_pad_tokens - 1)
            x = torch.cat(
                [
                    x[:pos_pad_tokens],
                    torch.tensor([self.pad_token] * num_pad_tokens, dtype=torch.long),
                    x[pos_pad_tokens:],
                ]
            )
            y = torch.cat(
                [
                    y[: pos_pad_tokens - 1],
                    torch.tensor(
                        [y[pos_pad_tokens - 1]] * num_pad_tokens, dtype=torch.long
                    ),
                    y[pos_pad_tokens - 1 :],
                ]
            )
        return x[:N], y[:N]


from papote.utils import LogCtxLoss


class FastOptimizerCallback(tcb.Optimizer):
    """Drop-in ``tcb.Optimizer`` that skips no-op ``p.grad *= 1.0`` sweeps."""

    def on_batch_end(self, state):
        if (state["iters"] + 1) % self.accumulation != 0:
            return
        if self.scaler is not None:
            self.scaler.unscale_(self.opt)
        ratio = self.grad_multiplier / self.accumulation
        if ratio != 1.0:
            grads = [
                p.grad.data
                for pg in self.opt.param_groups
                for p in pg["params"]
                if p.grad is not None
            ]
            if grads:
                torch._foreach_mul_(grads, ratio)
        if self.centralize_grad:
            for pg in self.opt.param_groups:
                for p in pg["params"]:
                    if p.grad is not None and p.dim() > 1:
                        flat = p.grad.view(p.shape[0], -1)
                        flat -= flat.mean(1, keepdim=True)
        if self.clip_grad_norm is not None:
            state["metrics"]["grad_norm"] = torch.nn.utils.clip_grad_norm_(
                (p for pg in self.opt.param_groups for p in pg["params"]),
                self.clip_grad_norm,
            )
        if self.scaler is not None:
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            self.opt.step()


class CompositeOptimizer:
    """Thin wrapper combining multiple PyTorch optimizers (e.g. Muon + AdamW) for torchelie."""

    def __init__(self, optimizers):
        self.optimizers = list(optimizers)

    @property
    def param_groups(self):
        return [g for opt in self.optimizers for g in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        loss = None
        for opt in self.optimizers:
            loss = opt.step(closure) if closure is not None else opt.step()
        return loss

    def state_dict(self):
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict):
        for opt, sd in zip(self.optimizers, state_dict["optimizers"]):
            opt.load_state_dict(sd)


class CosineDecayWithFloor:
    """Cosine warmup + cosine decay to a configurable floor ratio (default 0.05),
    plus linear momentum warmup (0.85 -> target) for Muon param groups.

    Applies the initial schedule at step 0 in ``__init__`` and on ``load_state_dict``
    so step 0 never spikes to peak LR during warmup.
    """

    def __init__(
        self,
        optimizer,
        total_iters: int,
        warmup_ratio: float = 0.01,
        min_lr_ratio: float = 0.05,
        mom_warmup_iters: int = 300,
        mom_start: float = 0.85,
    ):
        self.optimizer = optimizer
        self.total_iters = max(1, int(total_iters))
        self.warmup_ratio = warmup_ratio
        self.min_lr_ratio = min_lr_ratio
        self.mom_warmup_iters = max(0, int(mom_warmup_iters))
        self.mom_start = float(mom_start)
        self.last_epoch = 0
        for group in self.optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
            if "momentum" in group:
                group.setdefault("target_momentum", group["momentum"])
        self._apply_schedule()

    def _apply_schedule(self):
        warmup = int(self.total_iters * self.warmup_ratio)
        if warmup > 0 and self.last_epoch < warmup:
            lr_mul = 0.5 * (1.0 - math.cos(math.pi * self.last_epoch / warmup))
        else:
            progress = min(
                1.0,
                (self.last_epoch - warmup) / max(1, self.total_iters - warmup),
            )
            coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr_mul = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * coeff
        eff_mom_warmup = (
            min(self.mom_warmup_iters, max(1, int(self.total_iters * 0.1)))
            if self.mom_warmup_iters > 0
            else 0
        )
        mom_frac = (
            min(1.0, self.last_epoch / eff_mom_warmup) if eff_mom_warmup > 0 else 1.0
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr_mul * group["initial_lr"]
            if "target_momentum" in group:
                group["momentum"] = (
                    (1.0 - mom_frac) * self.mom_start
                    + mom_frac * group["target_momentum"]
                )

    def decay_progress(self) -> float | None:
        """Return decay progress in [0.0, 1.0] once past warmup, else None."""
        warmup = int(self.total_iters * self.warmup_ratio)
        if warmup > 0 and self.last_epoch < warmup:
            return None
        return min(
            1.0,
            (self.last_epoch - warmup) / max(1, self.total_iters - warmup),
        )

    def step(self):
        self.last_epoch += 1
        self._apply_schedule()

    def state_dict(self):
        return {"last_epoch": self.last_epoch}

    def load_state_dict(self, state_dict):
        self.last_epoch = state_dict.get("last_epoch", 0)
        self._apply_schedule()


class WarmupStableDecay:
    """Warmup-Stable-Decay (WSD) scheduler supporting manual 2-phase (WS + Decay) training.

    Phases:
      - ``"ws"``: cosine warmup ``0 -> 1`` over ``warmup_iters`` (with Muon momentum
        warmup ``mom_start -> target_momentum``), then holds constant at ``1.0``.
      - ``"decay"``: starts at ``1.0`` (with momentum already at ``target_momentum``)
        and decays smoothly to ``min_lr_ratio`` over ``decay_iters`` using
        ``decay_shape`` (``"cosine"``, ``"linear"``, or ``"sqrt"``).
      - ``"full"``: single-run WSD (warmup -> stable -> decay over the last
        ``decay_iters`` of ``total_iters``).

    When ``load_state_dict`` receives a checkpoint from ``phase="ws"`` while the
    active scheduler is in ``phase="decay"``, it transitions cleanly to decay step 0
    while keeping all restored optimizer momentum/variance state intact. Resuming a
    ``phase="decay"`` checkpoint in ``phase="decay"`` restores ``last_epoch``.
    """

    def __init__(
        self,
        optimizer,
        total_iters: int,
        *,
        phase: str = "ws",
        warmup_ratio: float = 0.01,
        decay_iters: int | None = None,
        decay_shape: str = "cosine",
        min_lr_ratio: float = 0.0,
        mom_warmup_iters: int = 300,
        mom_start: float = 0.85,
        decay_warmup_iters: int = 0,
    ):
        if phase not in ("ws", "decay", "full"):
            raise ValueError(f"Expected phase in ('ws', 'decay', 'full'), got {phase!r}")
        if decay_shape not in ("cosine", "linear", "sqrt"):
            raise ValueError(
                f"Expected decay_shape in ('cosine', 'linear', 'sqrt'), got {decay_shape!r}"
            )
        self.optimizer = optimizer
        self.total_iters = max(1, int(total_iters))
        self.phase = phase
        self.warmup_ratio = float(warmup_ratio)
        self.decay_iters = max(
            1,
            int(decay_iters)
            if decay_iters is not None
            else (
                self.total_iters
                if phase == "decay"
                else max(1, int(round(self.total_iters * 0.2)))
            ),
        )
        self.decay_shape = decay_shape
        self.min_lr_ratio = float(min_lr_ratio)
        self.mom_warmup_iters = max(0, int(mom_warmup_iters))
        self.mom_start = float(mom_start)
        self.decay_warmup_iters = max(0, int(decay_warmup_iters))
        self.last_epoch = 0
        self.transitioned_from_ws = False
        for group in self.optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
            if "momentum" in group:
                group.setdefault("target_momentum", group["momentum"])
        self._apply_schedule()

    def _decay_coeff(self, progress: float) -> float:
        p = min(1.0, max(0.0, progress))
        if self.decay_shape == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * p))
        if self.decay_shape == "linear":
            return 1.0 - p
        return 1.0 - math.sqrt(p)

    def _apply_schedule(self):
        if self.phase == "decay":
            if self.decay_warmup_iters > 0 and self.last_epoch < self.decay_warmup_iters:
                lr_mul = 0.05 + 0.95 * (self.last_epoch / self.decay_warmup_iters)
            else:
                eff_step = max(0, self.last_epoch - self.decay_warmup_iters)
                eff_total = max(1, self.decay_iters - self.decay_warmup_iters)
                progress = min(1.0, eff_step / eff_total)
                coeff = self._decay_coeff(progress)
                lr_mul = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * coeff
            mom_frac = 1.0
        else:
            warmup = int(self.total_iters * self.warmup_ratio)
            if warmup > 0 and self.last_epoch < warmup:
                lr_mul = 0.5 * (1.0 - math.cos(math.pi * self.last_epoch / warmup))
            elif self.phase == "ws":
                lr_mul = 1.0
            else:
                decay_start = max(warmup, self.total_iters - self.decay_iters)
                if self.last_epoch < decay_start:
                    lr_mul = 1.0
                else:
                    progress = min(
                        1.0,
                        (self.last_epoch - decay_start) / max(1, self.decay_iters),
                    )
                    coeff = self._decay_coeff(progress)
                    lr_mul = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * coeff

            eff_mom_warmup = (
                min(self.mom_warmup_iters, max(1, int(self.total_iters * 0.1)))
                if self.mom_warmup_iters > 0
                else 0
            )
            mom_frac = (
                min(1.0, self.last_epoch / eff_mom_warmup)
                if eff_mom_warmup > 0
                else 1.0
            )

        for group in self.optimizer.param_groups:
            group["lr"] = lr_mul * group["initial_lr"]
            if "target_momentum" in group:
                group["momentum"] = (
                    (1.0 - mom_frac) * self.mom_start
                    + mom_frac * group["target_momentum"]
                )

    def decay_progress(self) -> float | None:
        """Return decay progress in [0.0, 1.0] during decay, or None during WS."""
        if self.phase == "ws":
            return None
        if self.phase == "decay":
            return min(1.0, self.last_epoch / max(1, self.decay_iters))
        warmup = int(self.total_iters * self.warmup_ratio)
        decay_start = max(warmup, self.total_iters - self.decay_iters)
        if self.last_epoch < decay_start:
            return None
        return min(
            1.0,
            (self.last_epoch - decay_start) / max(1, self.decay_iters),
        )

    def step(self):
        self.last_epoch += 1
        self._apply_schedule()

    def state_dict(self):
        return {"last_epoch": self.last_epoch, "phase": self.phase}

    def load_state_dict(self, state_dict):
        saved_phase = state_dict.get("phase")
        if self.phase == "decay" and saved_phase != "decay":
            self.last_epoch = 0
            self.transitioned_from_ws = True
        else:
            self.last_epoch = int(state_dict.get("last_epoch", 0))
            self.transitioned_from_ws = False
        self._apply_schedule()


def build_scheduler(
    optimizer,
    *,
    schedule: str,
    total_iters: int,
    phase: str = "ws",
    warmup_ratio: float = 0.01,
    min_lr_ratio: float = 0.05,
    decay_iters: int | None = None,
    decay_shape: str = "cosine",
    decay_warmup_iters: int = 0,
):
    if schedule == "cosine":
        return CosineDecayWithFloor(
            optimizer,
            total_iters,
            warmup_ratio=warmup_ratio,
            min_lr_ratio=min_lr_ratio,
        )
    if schedule == "wsd":
        return WarmupStableDecay(
            optimizer,
            total_iters,
            phase=phase,
            warmup_ratio=warmup_ratio,
            decay_iters=decay_iters,
            decay_shape=decay_shape,
            min_lr_ratio=min_lr_ratio,
            decay_warmup_iters=decay_warmup_iters,
        )
    raise ValueError(f"Unknown schedule {schedule!r}; expected 'cosine' or 'wsd'")


def restore_training_state(
    recipe,
    resume_ckpt: dict,
    opt_cb,
    scheduler,
    *,
    override_initial_lrs: list[float] | None = None,
    model=None,
    target_ctx: int | None = None,
    rope_base: float | None = None,
):
    """Restore model + full optimizer state from ``resume_ckpt``.

    Preserves the new run's gradient accumulation / clipping config on ``opt_cb``
    (preventing torchelie's ``AutoStateDict`` from clobbering them), optionally
    extends context length and/or applies ABF ``rope_base`` on ``model``, and
    reapplies the active LR schedule after optimizer state restoration so
    WS -> Decay keeps every AdamW/Muon moment buffer intact while starting decay
    cleanly from peak LR.
    """
    keep_accum = opt_cb.accumulation
    keep_grad_mul = opt_cb.grad_multiplier
    keep_clip = opt_cb.clip_grad_norm

    # Drop auxiliary checkpoint metadata keys (e.g. `swa_sources` from `papote.swa`)
    # that are not registered attributes on `recipe`.
    filtered_ckpt = {k: v for k, v in resume_ckpt.items() if k in recipe.__dict__}
    recipe.load_state_dict(filtered_ckpt)

    # Prevent branching `--resume <ws_ckpt> --output-dir <new_dir>` from deleting
    # checkpoints in the source directory via restored Checkpoint.saved_fnames.
    test_loop = getattr(recipe, "test_loop", None)
    if test_loop is not None and hasattr(test_loop, "callbacks"):
        for bucket in getattr(test_loop.callbacks, "cbs", ()):
            for cb in bucket:
                if isinstance(cb, tcb.Checkpoint):
                    target_dir = os.path.normpath(os.path.dirname(cb.filename_base))
                    cb.saved_fnames = [
                        p
                        for p in cb.saved_fnames
                        if os.path.normpath(os.path.dirname(p)) == target_dir
                    ]
                    if (
                        cb.last_best_name is not None
                        and os.path.normpath(os.path.dirname(cb.last_best_name))
                        != target_dir
                    ):
                        cb.last_best_name = None

    if model is not None and (target_ctx is not None or rope_base is not None):
        prior_ctx = int(model.context_size.item()) if hasattr(model, "context_size") else None
        eff_ctx = int(target_ctx) if target_ctx is not None else prior_ctx
        if eff_ctx is not None and hasattr(model, "extend_context"):
            model.extend_context(eff_ctx, rope_base=rope_base)

    opt_cb.accumulation = keep_accum
    opt_cb.grad_multiplier = keep_grad_mul
    opt_cb.clip_grad_norm = keep_clip

    groups = opt_cb.opt.param_groups
    if override_initial_lrs is not None:
        if len(override_initial_lrs) != len(groups):
            raise ValueError(
                f"Expected {len(groups)} override LRs, got {len(override_initial_lrs)}"
            )
        for group, new_lr in zip(groups, override_initial_lrs):
            group["initial_lr"] = float(new_lr)
    else:
        for group in groups:
            group.setdefault("initial_lr", group["lr"])

    for group in groups:
        if "momentum" in group:
            group.setdefault("target_momentum", group["momentum"])

    if scheduler is not None:
        scheduler._apply_schedule()


def parse_difficulty_band(
    spec: str | tuple[float, float], *, absolute: bool = False
) -> tuple[float, float]:
    """Parse a band like ``'0.40,0.80'`` (percentile) or ``'1.04,1.40'`` (BPB)."""
    if isinstance(spec, (tuple, list)):
        if len(spec) != 2:
            raise ValueError(f"Expected 2-element band, got {spec!r}")
        lo, hi = float(spec[0]), float(spec[1])
    else:
        parts = [p.strip() for p in str(spec).split(",")]
        if len(parts) != 2:
            raise ValueError(
                f"Expected difficulty band 'lo,hi' (e.g. '0.40,0.80'), got {spec!r}"
            )
        lo, hi = float(parts[0]), float(parts[1])
    if absolute:
        if not (0.0 <= lo < hi):
            raise ValueError(f"Expected 0.0 <= lo < hi for BPB band, got ({lo}, {hi})")
    else:
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError(f"Expected 0.0 <= lo < hi <= 1.0, got ({lo}, {hi})")
    return (lo, hi)


class DifficultyCurriculumLoader:
    """Online self-scored hard-to-easy (h2e) difficulty curriculum wrapper for DataLoader.

    Outside decay (when ``scheduler.decay_progress() is None``), passes batches straight
    through with zero extra forward passes. During decay:
      - First half (``progress < split``): keeps chunks whose self-scored BPB falls in
        ``hard_band`` (default ``p40-p80``) to concentrate high-LR learning on rich prose.
      - Second half (``progress >= split``): keeps chunks in ``easy_band`` (default
        ``p10-p40``) to polish and sharpen the model on clean simple prose while dropping
        both trivial boilerplate (``< p10``) and noisy/corrupt outliers (``> p80``).

    Quantile thresholds are estimated online from a rolling ring buffer of unfiltered
    candidate chunk BPBs scored in ``torch.no_grad()`` (zero extra VRAM, works on any
    streaming corpus and with DDP).
    """

    def __init__(
        self,
        loader,
        model,
        exp,
        token_bytes: torch.Tensor,
        scheduler,
        device: torch.device,
        *,
        mode: str = "h2e",
        hard_band: tuple[float, float] = (0.40, 0.80),
        easy_band: tuple[float, float] = (0.10, 0.40),
        replay_band: tuple[float, float] | None = None,
        replay_frac: float = 0.0,
        split: float = 0.5,
        window: int = 4096,
        min_history: int = 256,
        dedup_window: int = 65536,
        quantile_refresh: int = 32,
        synchronize_ddp: bool = True,
        log_transitions: bool = True,
    ):
        if mode not in ("h2e", "h2e-bpb"):
            raise ValueError(
                f"Unknown decay curriculum mode {mode!r}; expected 'h2e' or 'h2e-bpb'"
            )
        is_abs = mode == "h2e-bpb"
        self.hard_band = parse_difficulty_band(hard_band, absolute=is_abs)
        self.easy_band = parse_difficulty_band(easy_band, absolute=is_abs)
        self.replay_band = (
            parse_difficulty_band(replay_band, absolute=is_abs)
            if replay_band is not None
            else None
        )
        self.replay_frac = float(replay_frac)
        if not (0.0 <= self.replay_frac < 1.0):
            raise ValueError(f"Expected 0.0 <= replay_frac < 1.0, got {replay_frac!r}")
        if not (0.0 < float(split) < 1.0):
            raise ValueError(f"Expected 0.0 < split < 1.0, got {split!r}")
        self.loader = loader
        self.model = model
        self.exp = exp
        self.token_bytes = token_bytes
        self.scheduler = scheduler
        self.device = device
        self.mode = mode
        self.split = float(split)
        self.window = max(16, int(window))
        self.min_history = max(1, min(int(min_history), self.window))
        self.dedup_window = max(0, int(dedup_window))
        self.quantile_refresh = max(1, int(quantile_refresh))
        self.synchronize_ddp = bool(synchronize_ddp)
        self.log_transitions = bool(log_transitions)

        self._history: deque[float] = deque(maxlen=self.window)
        self._active_phase: str | None = None
        self._q_cache: dict[tuple[float, float], tuple[tuple[float, float], int]] = {}
        self.candidates_seen: int = 0
        self.accepted_seen: int = 0
        self.last_cutoffs: tuple[float, float] | None = None

    @property
    def sampler(self):
        return getattr(self.loader, "sampler", None)

    def __getattr__(self, name: str):
        return getattr(self.loader, name)

    def active_band(self) -> tuple[str, tuple[float, float]] | None:
        progress = self.scheduler.decay_progress()
        if progress is None:
            return None
        if progress < self.split:
            return ("hard", self.hard_band)
        return ("easy", self.easy_band)

    def _quantiles(self, band: tuple[float, float], *, force: bool = False) -> tuple[float, float]:
        if self.mode == "h2e-bpb":
            self.last_cutoffs = (band[0], band[1])
            return band[0], band[1]
        cached = self._q_cache.get(band)
        ready_to_cache = len(self._history) >= min(self.window, 512)
        if (
            not force
            and ready_to_cache
            and cached is not None
            and cached[1] < self.quantile_refresh
            and cached[0][1] > cached[0][0] + 1e-4
        ):
            self._q_cache[band] = (cached[0], cached[1] + 1)
            self.last_cutoffs = cached[0]
            return cached[0]
        vals = torch.tensor(list(self._history), dtype=torch.float32)
        lo_q = float(torch.quantile(vals, band[0]).item())
        hi_q = float(torch.quantile(vals, band[1]).item())
        self._q_cache[band] = ((lo_q, hi_q), 0)
        self.last_cutoffs = (lo_q, hi_q)
        return lo_q, hi_q

    @torch.no_grad()
    def _score_batch_bpb(self, batch) -> torch.Tensor:
        x, y = self.exp.prepare_batch(batch)
        x_dev = x.to(self.device, non_blocking=True)
        y_dev = y.to(self.device, non_blocking=True)
        was_training = self.model.training
        self.model.eval()
        try:
            cast = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device.type == "cuda"
                else nullcontext()
            )
            with _sdpa_ctx(self.model, self.device), cast:
                token_loss = self.model(
                    self.exp.model_inputs(x_dev), output_ids=y_dev
                ).float()
            mask = self.exp.loss_mask(x_dev, y_dev)
            nbytes = (self.token_bytes[y_dev] * mask).sum(dim=1)
            nats = (token_loss * mask).sum(dim=1)
            bpbs = nats / nbytes.clamp_min(1.0) / math.log(2.0)
            bpbs = torch.where(nbytes > 0, bpbs, torch.full_like(bpbs, float("nan")))
            return bpbs.cpu()
        finally:
            if was_training:
                self.model.train()

    @staticmethod
    def _slice_sample(batch, idx: int):
        if isinstance(batch, tuple):
            return tuple(t[idx] for t in batch)
        if isinstance(batch, list):
            return [t[idx] for t in batch]
        return batch[idx]

    @staticmethod
    def _stack_samples(samples: list):
        first = samples[0]
        if isinstance(first, tuple):
            return tuple(
                torch.stack([s[k] for s in samples], dim=0) for k in range(len(first))
            )
        if isinstance(first, list):
            return [
                torch.stack([s[k] for s in samples], dim=0) for k in range(len(first))
            ]
        return torch.stack(samples, dim=0)

    @staticmethod
    def _batch_size(batch) -> int:
        return len(batch[0]) if isinstance(batch, (tuple, list)) else len(batch)

    @staticmethod
    def _prefix_key(batch, idx: int) -> bytes:
        seq = batch[0][idx] if isinstance(batch, (tuple, list)) else batch[idx]
        return seq[: min(16, seq.shape[-1])].detach().cpu().contiguous().numpy().tobytes()

    def _raw_iter(self):
        raw_it = iter(self.loader)
        accepted: deque = deque()
        replay_q: deque = deque()
        warmup_batches: deque = deque()
        dedup_ring: deque[bytes] = deque()
        dedup_set: set[bytes] = set()
        target_bs: int | None = None
        rpl_credit: float = 0.0

        def check_dedup(batch, idx: int) -> bool:
            if self.dedup_window <= 0:
                return True
            key = self._prefix_key(batch, idx)
            if key in dedup_set:
                return False
            if len(dedup_ring) >= self.dedup_window:
                old = dedup_ring.popleft()
                dedup_set.discard(old)
            dedup_ring.append(key)
            dedup_set.add(key)
            return True

        def ingest_scored_batch(
            batch,
            bpbs: torch.Tensor,
            lo_q: float,
            hi_q: float,
            rpl_cutoffs: tuple[float, float] | None = None,
        ):
            for i in range(len(bpbs)):
                score = float(bpbs[i].item())
                self.candidates_seen += 1
                if not math.isfinite(score):
                    continue
                if lo_q <= score <= hi_q:
                    if len(accepted) < 256 and check_dedup(batch, i):
                        accepted.append(self._slice_sample(batch, i))
                        self.accepted_seen += 1
                elif rpl_cutoffs is not None and rpl_cutoffs[0] < score <= rpl_cutoffs[1]:
                    if len(replay_q) < 128 and check_dedup(batch, i):
                        replay_q.append(self._slice_sample(batch, i))
                        self.accepted_seen += 1

        while True:
            active = self.active_band()
            if active is None:
                if self._active_phase is not None:
                    accepted.clear()
                    replay_q.clear()
                    self._active_phase = None
                try:
                    yield next(raw_it)
                except StopIteration:
                    return
                continue

            phase_name, band = active
            is_abs = self.mode == "h2e-bpb"
            use_replay = (
                phase_name == "easy"
                and self.replay_band is not None
                and self.replay_frac > 0.0
            )
            if phase_name != self._active_phase:
                accepted.clear()
                replay_q.clear()
                rpl_credit = 0.0
                self._active_phase = phase_name
                if self.log_transitions and (is_abs or len(self._history) >= self.min_history):
                    lo_q, hi_q = self._quantiles(band, force=True)
                    rpl_note = (
                        f" + {self.replay_frac*100:.1f}% replay ({self.replay_band[0]:.3f}, {self.replay_band[1]:.3f}]"
                        if use_replay
                        else ""
                    )
                    if is_abs:
                        print(
                            f"[DecayCurriculum] phase={phase_name} mode=h2e-bpb "
                            f"(BPB [{lo_q:.3f}, {hi_q:.3f}]{rpl_note})",
                            flush=True,
                        )
                    else:
                        print(
                            f"[DecayCurriculum] phase={phase_name} "
                            f"band=p{int(round(band[0] * 100))}-p{int(round(band[1] * 100))} "
                            f"(BPB [{lo_q:.3f}, {hi_q:.3f}]{rpl_note}, history={len(self._history)})",
                            flush=True,
                        )

            # Warm up quantile ring buffer once at decay entry (percentile mode only)
            announced_after_warmup = is_abs or len(self._history) >= self.min_history
            if not is_abs:
                while len(self._history) < self.min_history:
                    try:
                        cand = next(raw_it)
                    except StopIteration:
                        break
                    if target_bs is None:
                        target_bs = self._batch_size(cand)
                    bpbs = self._score_batch_bpb(cand)
                    for s in bpbs.tolist():
                        if math.isfinite(s):
                            self._history.append(s)
                    warmup_batches.append((cand, bpbs))

                if not self._history:
                    return

            lo_q, hi_q = self._quantiles(band, force=not announced_after_warmup)
            rpl_cutoffs = self._quantiles(self.replay_band, force=False) if use_replay else None
            if self.log_transitions and not announced_after_warmup:
                print(
                    f"[DecayCurriculum] phase={phase_name} "
                    f"band=p{int(round(band[0] * 100))}-p{int(round(band[1] * 100))} "
                    f"(BPB [{lo_q:.3f}, {hi_q:.3f}], history={len(self._history)})",
                    flush=True,
                )

            while warmup_batches:
                cand, bpbs = warmup_batches.popleft()
                ingest_scored_batch(cand, bpbs, lo_q, hi_q, rpl_cutoffs)

            if use_replay and target_bs is not None:
                rpl_credit += target_bs * self.replay_frac
                need_rpl = min(target_bs - 1, int(rpl_credit))
                rpl_credit -= need_rpl
                need_main = target_bs - need_rpl
            else:
                need_rpl = 0
                need_main = target_bs

            while target_bs is None or len(accepted) < need_main or len(replay_q) < need_rpl:
                try:
                    cand = next(raw_it)
                except StopIteration:
                    return
                if target_bs is None:
                    target_bs = self._batch_size(cand)
                    if use_replay:
                        rpl_credit += target_bs * self.replay_frac
                        need_rpl = min(target_bs - 1, int(rpl_credit))
                        rpl_credit -= need_rpl
                        need_main = target_bs - need_rpl
                    else:
                        need_rpl = 0
                        need_main = target_bs
                bpbs = self._score_batch_bpb(cand)
                for s in bpbs.tolist():
                    if math.isfinite(s):
                        self._history.append(s)
                lo_q, hi_q = self._quantiles(band)
                rpl_cutoffs = self._quantiles(self.replay_band) if use_replay else None
                ingest_scored_batch(cand, bpbs, lo_q, hi_q, rpl_cutoffs)

            emit = [accepted.popleft() for _ in range(need_main)] + [
                replay_q.popleft() for _ in range(need_rpl)
            ]
            yield self._stack_samples(emit)

    def __iter__(self):
        batches = self._raw_iter()
        dist = torch.distributed
        if (
            not self.synchronize_ddp
            or not dist.is_available()
            or not dist.is_initialized()
            or dist.get_world_size() == 1
        ):
            yield from batches
            return

        sync_device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl"
            else torch.device("cpu")
        )
        exhausted = object()
        while True:
            batch = next(batches, exhausted)
            has_batch = torch.tensor(batch is not exhausted, device=sync_device)
            dist.all_reduce(has_batch, op=dist.ReduceOp.MIN)
            if not has_batch.item():
                return
            yield batch


def _is_input_embedding(name: str, p: torch.Tensor) -> bool:
    return p.ndim == 2 and "embedding" in name and "unembed" not in name


def _is_unembedding(name: str, p: torch.Tensor) -> bool:
    return p.ndim == 2 and ("unembed" in name or "lm_head" in name)


def _default_embed_lr(embed_params: list[torch.Tensor]) -> float:
    """Target ~0.3 angular step per update relative to fan_in_init RMS (1/sqrt(D)) under RMSNorm."""
    hidden_size = max(1, int(embed_params[0].shape[-1]))
    return 0.3 / math.sqrt(hidden_size)


def _model_hidden_size(basem) -> int:
    emb = getattr(basem, "token_embedding", None)
    if emb is not None and hasattr(emb, "hidden_size"):
        return int(emb.hidden_size)
    for name, p in basem.named_parameters():
        if _is_input_embedding(name, p):
            return int(p.shape[-1])
    return 256


def default_lr_for_width(hidden_size: int) -> float:
    """Width-scaled AdamW LR: 3e-3 @ <=256d, ~2.0e-3 @ 512d, ~1.55e-3 @ 768d."""
    return 3e-3 * (256.0 / max(256, int(hidden_size))) ** 0.6


def default_muon_lr_for_width(hidden_size: int) -> float:
    """Width-scaled Muon LR (adjust_lr_fn='original'): 1.8e-2 @ <=256d, ~1.41e-2 @ 512d, ~1.22e-2 @ 768d."""
    return 1.8e-2 * (256.0 / max(256, int(hidden_size))) ** 0.35


def build_optimizer(
    basem,
    *,
    lr: float | None = None,
    lr_scale: float = 1.0,
    optimizer_name: str = "muon",
    muon_lr: float | None = None,
    muon_weight_decay: float | None = None,
    embed_lr: float | None = None,
    unembed_lr: float | None = None,
    weight_decay: float = 0.1,
    use_cuda: bool = False,
):
    """Build Muon+AdamW (default on CUDA) or AdamW optimizer with width-scaled defaults.

    ``lr_scale`` scales AdamW, Muon, and embedding LRs together so the width-scaled
    ``muon_lr / adam_lr`` ratio and ``eff_muon_wd`` remain invariant.
    """
    hidden_size = _model_hidden_size(basem)
    scale = float(lr_scale)
    base_adam = default_lr_for_width(hidden_size)
    base_muon = default_muon_lr_for_width(hidden_size)
    eff_lr = (base_adam * scale) if lr is None else (float(lr) * scale)
    if muon_lr is not None:
        eff_muon_lr = float(muon_lr) * scale
    elif lr is None:
        eff_muon_lr = base_muon * scale
    else:
        eff_muon_lr = base_muon * (eff_lr / max(base_adam, 1e-12))
    use_muon = (
        optimizer_name == "muon"
        and use_cuda
        and hasattr(torch.optim, "Muon")
    )
    if use_muon:
        muon_params, adam_decay, adam_nodecay, embed_params, unembed_params = [], [], [], [], []
        for name, p in basem.named_parameters():
            if not p.requires_grad:
                continue
            if _is_input_embedding(name, p):
                embed_params.append(p)
            elif _is_unembedding(name, p):
                unembed_params.append(p)
            elif (
                p.ndim == 2
                and "embedding" not in name
                and "unembed" not in name
                and "lm_head" not in name
                and min(p.shape) >= 32
            ):
                muon_params.append(p)
            elif p.ndim <= 1 or "embedding" in name or "dense_alphas" in name:
                adam_nodecay.append(p)
            else:
                adam_decay.append(p)

        if muon_params:
            adam_groups = []
            if adam_decay:
                adam_groups.append(
                    {"params": adam_decay, "lr": eff_lr, "weight_decay": weight_decay}
                )
            if adam_nodecay:
                adam_groups.append(
                    {"params": adam_nodecay, "lr": eff_lr, "weight_decay": 0.0}
                )
            if unembed_params:
                elr_unemb = eff_lr if unembed_lr is None else (float(unembed_lr) * scale)
                adam_groups.append(
                    {"params": unembed_params, "lr": elr_unemb, "weight_decay": 0.0}
                )
            if embed_params:
                elr_emb = (
                    float(embed_lr) * scale
                    if embed_lr is not None
                    else _default_embed_lr(embed_params) * scale
                )
                adam_groups.append(
                    {"params": embed_params, "lr": elr_emb, "weight_decay": 0.0}
                )
            opts = []
            if adam_groups:
                fused_adam = use_cuda and all(
                    p.is_cuda for g in adam_groups for p in g["params"]
                )
                opts.append(AdamW(adam_groups, betas=(0.9, 0.95), fused=fused_adam))
            eff_muon_wd = (
                float(muon_weight_decay)
                if muon_weight_decay is not None
                else 0.4 * float(weight_decay) * (eff_lr / max(eff_muon_lr, 1e-12))
            )
            opts.append(
                torch.optim.Muon(
                    muon_params,
                    lr=eff_muon_lr,
                    momentum=0.95,
                    weight_decay=eff_muon_wd,
                    adjust_lr_fn="original",
                )
            )
            return CompositeOptimizer(opts)

    embed_params = [
        p
        for name, p in basem.named_parameters()
        if p.requires_grad and _is_input_embedding(name, p)
    ]
    unembed_params = [
        p
        for name, p in basem.named_parameters()
        if p.requires_grad and _is_unembedding(name, p) and not _is_input_embedding(name, p)
    ]
    special_ids = {id(p) for p in embed_params} | {id(p) for p in unembed_params}
    adam_groups = []
    for (decayable, _fan_in), params in basem.mu_parametrization().items():
        filtered = [p for p in params if id(p) not in special_ids]
        if filtered:
            adam_groups.append(
                {
                    "params": filtered,
                    "lr": eff_lr,
                    "weight_decay": weight_decay if decayable else 0.0,
                }
            )
    if unembed_params:
        elr_unemb = eff_lr if unembed_lr is None else (float(unembed_lr) * scale)
        adam_groups.append(
            {"params": unembed_params, "lr": elr_unemb, "weight_decay": 0.0}
        )
    if embed_params:
        elr_emb = (
            float(embed_lr) * scale
            if embed_lr is not None
            else _default_embed_lr(embed_params) * scale
        )
        adam_groups.append(
            {"params": embed_params, "lr": elr_emb, "weight_decay": 0.0}
        )
    fused_adam = use_cuda and all(
        p.is_cuda for g in adam_groups for p in g["params"]
    )
    return AdamW(adam_groups, betas=(0.9, 0.95), fused=fused_adam)


def _load_multisource_eval_pt(path: str | None) -> dict[str, torch.Tensor] | None:
    """Return ``dict[str, Tensor]`` if ``path`` is a balanced multi-source eval ``.pt`` file."""
    if not path or not os.path.isfile(path) or not str(path).lower().endswith(".pt"):
        return None
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and obj and all(isinstance(v, torch.Tensor) and v.ndim == 2 for v in obj.values()):
        return obj
    return None


def train(
    *,
    datapath,
    lr=None,
    lr_scale=1.0,
    chinchilla_factor,
    model_size,
    pretrained,
    bpe_path,
    batch_size,
    global_batch_size,
    rank,
    world_size,
    experiment="base",
    max_steps=100,
    max_opt_steps=None,
    stop_at_budget=False,
    ctx=512,
    rope_base=None,
    test_dir="./test",
    output_dir=None,
    resume=None,
    optimizer_name="muon",
    muon_lr=None,
    embed_lr=None,
    clip_grad=1.0,
    min_lr_ratio=0.05,
    schedule="cosine",
    phase="ws",
    decay_iters=None,
    decay_shape="cosine",
    decay_warmup_iters=0,
    decay_start_frac=None,
    decay_floor_frac=None,
    warmup_ratio=0.01,
    decay_curriculum="none",
    curriculum_hard_band="0.40,0.80",
    curriculum_easy_band="0.10,0.40",
    curriculum_replay_band=None,
    curriculum_replay_frac=0.0,
    curriculum_split=0.5,
    shard_start_chunk=0,
    shard_end_chunk=None,
    z_loss=0.0,
    test_every=500,
    log_every=10,
    sample_eval=True,
    save_bf16=False,
    end_swa=0,
):
    device = (
        torch.device("cuda", rank) if torch.cuda.is_available() else torch.device("cpu")
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        torch.set_float32_matmul_precision("high")
    FULL_BS = global_batch_size
    LOCAL_BS = batch_size
    CTX = ctx
    ACCUMULATION = int(max(1, round(FULL_BS / (LOCAL_BS * CTX * world_size))))

    resume_ckpt = None
    checkpoint = None
    if resume is not None:
        if pretrained is not None:
            raise ValueError("Cannot specify both --resume and --pretrained")
        resume_ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        checkpoint = resume_ckpt
    elif pretrained is not None:
        checkpoint = torch.load(pretrained, map_location="cpu", weights_only=False)

    if bpe_path is not None:
        print(f"loading BPE from {bpe_path}")
        bpe = BPE.load(bpe_path)
    else:
        print("Using BPE from checkpoint")
        bpe = BPE()
        bpe.load_state_dict(checkpoint["bpe"])

    exp_cls = EXPERIMENTS[experiment]
    exp = exp_cls(bpe, CTX)
    bpe = exp.bpe
    token_bytes = torch.tensor(bpe.token_byte_lengths(), device=device)

    make_kwargs = {"rope_base": float(rope_base)} if rope_base is not None else {}
    if checkpoint is not None:
        make_kwargs["k_norm"] = checkpoint_has_k_norm(checkpoint)
    basem = make_transformer(
        model_size,
        len(bpe.vocab),
        CTX,
        **make_kwargs,
    ).to(device)

    print(
        f"{basem.num_parameters() / 1e6:.2f}M total params | "
        f"{basem.num_parameters_without_embeddings() / 1e6:.2f}M backbone params"
    )
    print(
        "computing chinchilla optimal training time:",
        (basem.num_parameters_without_embeddings() * 20) / 1e6,
        "M tokens",
    )

    if world_size > 1 and torch.cuda.is_available():
        m = basem  # torch.compile(basem)
        m = DDP(m, device_ids=[rank], output_device=rank)
        # m = FSDP(basem)
    else:
        m = torch.compile(basem)

    if pretrained is not None:
        if schedule == "wsd" and phase == "decay":
            print(
                "WARNING: running WSD decay with --pretrained resets optimizer state! "
                "Use --resume <ws_ckpt.pth> to preserve AdamW/Muon optimizer buffers."
            )
        raw_pre = checkpoint["model"] if "model" in checkpoint else checkpoint["state_dict"]
        tch.utils.load_state_dict_forgiving(m, raw_pre, fit_dst_size=True)
        prior_ctx = int(basem.context_size.item())
        basem.extend_context(CTX, rope_base=rope_base)
        if prior_ctx != CTX or rope_base is not None:
            print(
                f"Configured pretrained model for ctx={CTX} "
                f"(prior ctx={prior_ctx}, rope_base={rope_base or 'preserved'})"
            )
    using_train_shard = data.is_token_shard_path(datapath)
    if using_train_shard:
        if experiment in ("fim", "randomcase"):
            raise ValueError(
                f"Experiment {experiment!r} applies text/pre-chunk transforms and "
                f"cannot use pre-tokenized shard {datapath!r}"
            )
        sampler = data.TokenShardSampler(
            datapath,
            CTX + 1,
            to_input_and_target=exp.objective(),
            rank=rank,
            world_size=world_size,
            shuffle="after_first",
            start_chunk=shard_start_chunk,
            end_chunk=shard_end_chunk,
        )
    else:
        sampler = data.ChunkSampler(
            datapath,
            CTX + 1,
            "<|SOH|>",
            exp.transforms(),
            to_input_and_target=exp.objective(),
            rank=rank,
            world_size=world_size,
        )

    multisource_eval = _load_multisource_eval_pt(test_dir)
    if multisource_eval is not None:
        test_loader = None
    elif test_dir is not None and data.is_token_shard_path(test_dir):
        test_sampler = data.TokenShardSampler(
            test_dir,
            CTX + 1,
            to_input_and_target=data.NextTokenObjective(),
            shuffle=False,
        )
        test_loader = DataLoader(test_sampler, LOCAL_BS)
    else:
        test_sampler = data.ChunkSampler(
            test_dir or "./test",
            CTX + 1,
            "<|SOH|>",
            EXPERIMENTS["base"](bpe, CTX).transforms(),
            to_input_and_target=data.NextTokenObjective(),
        )
        if test_dir is None:
            if using_train_shard:
                raise ValueError(
                    "Please specify --test-dir when training from a pre-tokenized shard"
                )
            random.seed(42)
            random.shuffle(sampler.files)
            test_sampler.files = sampler.files[:10]
            sampler.files = sampler.files[10:]
        test_loader = DataLoader(test_sampler, LOCAL_BS)

    # Chinchilla budget in microbatches (or exact --max-opt-steps * ACCUMULATION)
    if max_opt_steps is not None:
        num_iters = max(1, int(max_opt_steps) * ACCUMULATION)
    else:
        num_iters = round(
            basem.num_parameters_without_embeddings()
            * 20
            * chinchilla_factor
            / (CTX * LOCAL_BS * world_size)
            + 1
        )
    print(
        f"#iter {num_iters:,} ({num_iters // ACCUMULATION:,} opt steps) | "
        f"bs {LOCAL_BS} x accum {ACCUMULATION} | "
        f"#tokens {num_iters * CTX * LOCAL_BS * world_size / 1e6:.2f}M"
    )

    eff_lr_scale = float(lr_scale)
    eff_min_lr_ratio = float(min_lr_ratio)
    if schedule == "wsd" and phase == "decay" and decay_start_frac is not None:
        eff_lr_scale *= float(decay_start_frac)
        if decay_floor_frac is not None:
            eff_min_lr_ratio = min(1.0, float(decay_floor_frac) / max(float(decay_start_frac), 1e-8))

    optimizer = build_optimizer(
        basem,
        lr=lr,
        lr_scale=eff_lr_scale,
        optimizer_name=optimizer_name,
        muon_lr=muon_lr,
        embed_lr=embed_lr,
        weight_decay=0.1,
        use_cuda=torch.cuda.is_available(),
    )

    explicit_lr_override = (
        lr is not None
        or muon_lr is not None
        or embed_lr is not None
        or eff_lr_scale != 1.0
    )
    initial_lrs_before_sched = [float(g["lr"]) for g in optimizer.param_groups]
    scheduler = build_scheduler(
        optimizer,
        schedule=schedule,
        total_iters=num_iters,
        phase=phase,
        warmup_ratio=warmup_ratio if pretrained is None else 0.0,
        min_lr_ratio=eff_min_lr_ratio,
        decay_iters=decay_iters,
        decay_shape=decay_shape,
        decay_warmup_iters=decay_warmup_iters,
    )

    loader_kw = (
        dict(num_workers=0, drop_last=True, pin_memory=True)
        if using_train_shard
        else dict(
            num_workers=2,
            drop_last=True,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=True,
        )
    )
    if decay_curriculum != "none":
        raw_train_loader = DataLoader(
            sampler,
            LOCAL_BS,
            **loader_kw,
        )
        is_abs_cur = decay_curriculum == "h2e-bpb"
        train_loader = DifficultyCurriculumLoader(
            raw_train_loader,
            basem,
            exp,
            token_bytes,
            scheduler,
            device,
            mode=decay_curriculum,
            hard_band=parse_difficulty_band(curriculum_hard_band, absolute=is_abs_cur),
            easy_band=parse_difficulty_band(curriculum_easy_band, absolute=is_abs_cur),
            replay_band=(
                parse_difficulty_band(curriculum_replay_band, absolute=is_abs_cur)
                if curriculum_replay_band is not None
                else None
            ),
            replay_frac=float(curriculum_replay_frac),
            split=curriculum_split,
            synchronize_ddp=True,
            log_transitions=(rank == 0),
        )
    else:
        train_loader = data.SynchronizedDataLoader(
            sampler,
            LOCAL_BS,
            **loader_kw,
        )

    loss_fn = exp.loss_weighting()

    def train_fun(batch):
        x, y = exp.prepare_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        cast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if torch.cuda.is_available()
            else nullcontext()
        )
        with _sdpa_ctx(basem, device), cast:
            if z_loss and z_loss > 0.0:
                token_loss = m(exp.model_inputs(x), output_ids=y, z_loss=z_loss).float()
            else:
                token_loss = m(exp.model_inputs(x), output_ids=y).float()
        mask = exp.loss_mask(x, y)
        loss = (
            loss_fn.from_loss(token_loss, mask) if loss_fn is not None else token_loss
        )
        loss_mean = (loss * mask).sum() / mask.sum().clamp_min(1)
        (loss_mean / ACCUMULATION).backward()
        with torch.no_grad():
            loss_per_byte = (
                (token_loss * mask).sum()
                / (token_bytes[y] * mask).sum().clamp_min(1)
            )
            if loss_per_byte.is_cuda:
                # Keep metrics as 0-d CUDA tensors so loggers only sync on log_every steps.
                metrics_dict = {
                    "loss": loss_per_byte / math.log(2),
                    "ppl": torch.exp(loss_per_byte),
                }
            else:
                lpb = loss_per_byte.item()
                metrics_dict = {
                    "loss": lpb / math.log(2),
                    "ppl": math.exp(lpb),
                }
            if loss_fn is not None:
                metrics_dict["pos_weight"] = LogCtxLoss(loss_fn.weight)
            metrics_dict.update(exp.metrics(x, y, loss.detach()))
            return metrics_dict

    @torch.no_grad()
    def test_fun():
        if not torch.cuda.is_available():
            return {}
        basem.eval()
        if sample_eval:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sample = default_sampler(basem, bpe, length=min(CTX, 256))
                if isinstance(sample, Sampler):
                    outs = sample.sample_batch(["<|SOH|>"] * 10)
                else:
                    outs = [sample.sample("<|SOH|>") for _ in range(10)]
        else:
            outs = None

        if multisource_eval is not None:
            ln2 = math.log(2.0)
            src_nats, src_bytes = {}, {}
            with _sdpa_ctx(basem, device):
                for src_name in sorted(multisource_eval.keys()):
                    t_src = multisource_eval[src_name]
                    sn, sb = 0.0, 0.0
                    for i0 in range(0, len(t_src), LOCAL_BS):
                        bt = t_src[i0 : i0 + LOCAL_BS].long().to(device, non_blocking=True)
                        xgpu, ygpu = bt[:, :-1], bt[:, 1:]
                        mask = exp.loss_mask(xgpu, ygpu)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            tl = basem(xgpu, output_ids=ygpu).float()
                        sn += float((tl * mask).sum().item())
                        sb += float((token_bytes[ygpu] * mask).sum().item())
                    src_nats[src_name] = sn
                    src_bytes[src_name] = sb

            def _agg(names):
                n = sum(src_nats[k] for k in names if k in src_nats)
                b = sum(src_bytes[k] for k in names if k in src_bytes)
                return n / max(b, 1.0) / ln2

            all_names = list(src_nats.keys())
            c3_names = [k for k in all_names if k != "epub_fantasy"] or all_names
            u2_names = [k for k in ("epub_classics", "raw_x") if k in src_nats] or c3_names
            c3_bpb = _agg(c3_names)
            res = {
                "loss": c3_bpb,
                "ppl": float(2.0 ** c3_bpb),
                "eval_clean3": c3_bpb,
                "eval_unique2": _agg(u2_names),
                "eval_all4": _agg(all_names),
            }
            for k in all_names:
                res[f"eval_{k}"] = src_nats[k] / max(src_bytes[k], 1.0) / ln2
            basem.train()
            torch.cuda.empty_cache()
            if outs is not None:
                res["outs"] = "<hr/>".join(outs).replace("\n", "<br/>")
            return res

        state = {"metrics": {}}
        test_loss = 0
        topk = tcb.TopkAccAvg(15, False, "running")
        num_bytes = 0
        use_chunked = bool(getattr(basem, "chunked_ce", False))
        topk_hits = 0.0
        topk_total = 0
        if not use_chunked:
            topk.on_epoch_start(state)
        for x, y in test_loader:
            xgpu = x.to(device, non_blocking=True)
            ygpu = y.to(device, non_blocking=True)
            mask = exp.loss_mask(xgpu, ygpu)
            if use_chunked:

                def _eval_chunk_ce(logits_bvt, targets_bt, reduction="none"):
                    nonlocal topk_hits, topk_total
                    k = min(15, logits_bvt.shape[1])
                    top_idx = torch.topk(logits_bvt, k, dim=1).indices
                    topk_hits += float(
                        top_idx.eq(targets_bt.unsqueeze(1)).any(dim=1).sum().item()
                    )
                    topk_total += int(targets_bt.numel())
                    return F.cross_entropy(logits_bvt, targets_bt, reduction=reduction)

                with _sdpa_ctx(basem, device), torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = basem(xgpu, output_ids=ygpu, loss_fn=_eval_chunk_ce) * mask
            else:
                with _sdpa_ctx(basem, device), torch.autocast("cuda", dtype=torch.bfloat16):
                    preds = m(xgpu).float()
                loss = (
                    F.cross_entropy(
                        preds.transpose(1, 2),
                        ygpu,
                        reduction="none",
                    )
                    * mask
                )
                state["pred"] = preds.transpose(1, 2)
                state["batch"] = (xgpu, ygpu)
                topk.on_batch_end(state)
                del preds
            test_loss += loss.sum().item()
            num_bytes += (token_bytes[ygpu] * mask).sum().item()
            del loss
            del xgpu
            del ygpu
        test_loss = torch.tensor(test_loss / max(num_bytes, 1))
        if use_chunked:
            state["metrics"]["topk15_acc"] = topk_hits / max(topk_total, 1)
        else:
            topk.on_epoch_end(state)
            state.pop("pred", None)
            state.pop("batch", None)

        basem.train()
        torch.cuda.empty_cache()
        res = {
            "loss": test_loss.item() / math.log(2),
            "ppl": metrics.perplexity(test_loss).item(),
            **state["metrics"],
        }
        if outs is not None:
            res["outs"] = "<hr/>".join(outs).replace("\n", "<br/>")
        return res

    out_dir_eff = output_dir or f"model_{model_size}"
    _orig_trackio_init = trackio.init
    if output_dir and rank == 0 and torch.cuda.is_available():
        _run_name = os.path.basename(output_dir.rstrip("/"))
        if _run_name.startswith("model_"):
            _run_name = _run_name[len("model_"):]
        _run_name = _run_name.replace("_", "-")

        def _named_trackio_init(*args, **kwargs):
            kwargs.setdefault("name", _run_name)
            return _orig_trackio_init(*args, **kwargs)

        trackio.init = _named_trackio_init
    try:
        recipe = tch.recipes.TrainAndCall(
            m,
            train_fun,
            test_fun,
            train_loader,
            log_every=int(log_every),
            test_every=int(test_every),
            checkpoint=out_dir_eff if rank == 0 else None,
            trackio_project=f"mylm-{experiment}"
            if rank == 0 and torch.cuda.is_available()
            else None,
        )
    finally:
        trackio.init = _orig_trackio_init

    install_atomic_checkpoints(recipe)

    opt_cb = FastOptimizerCallback(
        optimizer,
        log_lr=True,
        clip_grad_norm=clip_grad if clip_grad and clip_grad > 0 else None,
        accumulation=ACCUMULATION,
        grad_multiplier=ACCUMULATION,
    )
    callbacks = [
        tcb.LRSched(scheduler, metric=None, step_each_batch=True),
        opt_cb,
    ]
    budget_iters = (
        int(scheduler.decay_iters)
        if (schedule == "wsd" and phase == "decay")
        else int(num_iters)
    )
    endswa_cb = None
    if int(end_swa) > 1 and rank == 0:
        n_s = int(end_swa)
        stride = max(ACCUMULATION, (budget_iters // (4 * n_s) // ACCUMULATION) * ACCUMULATION)
        snap_iters = {max(1, budget_iters - k * stride) for k in range(n_s)}
        endswa_cb = EndSWACallback(basem, snap_iters, scheduler=scheduler)
        callbacks.append(endswa_cb)
    if stop_at_budget or max_opt_steps is not None:
        callbacks.append(BudgetStopCallback(budget_iters, scheduler=scheduler))

    if torch.cuda.is_available():
        callbacks.extend(
            [
                NumTokens(bpe.token_to_id("<|NUL|>")),
                tcb.Log("loss", "loss"),
                tcb.Log("ppl", "ppl"),
                tcb.Log("num_tokens", "num_tokens"),
            ]
        )
    recipe.callbacks.add_callbacks(callbacks)
    if torch.cuda.is_available():
        test_cbs = [tcb.Log("loss", "loss"), tcb.Log("ppl", "ppl")]
        if multisource_eval is not None:
            test_cbs.extend(
                [
                    tcb.Log("eval_clean3", "eval_clean3"),
                    tcb.Log("eval_unique2", "eval_unique2"),
                    tcb.Log("eval_all4", "eval_all4"),
                ]
            )
            for k in sorted(multisource_eval.keys()):
                test_cbs.append(tcb.Log(f"eval_{k}", f"eval_{k}"))
        else:
            test_cbs.append(tcb.Log("topk15_acc", "topk15_acc"))
        if sample_eval:
            test_cbs.insert(0, tcb.Log("outs", "outs"))
        recipe.test_loop.callbacks.add_callbacks(test_cbs)
    if loss_fn is not None:
        recipe.register("loss_fn", loss_fn)
    recipe.register("experiment", experiment)
    recipe.register("model_type", model_size)
    recipe.register("bpe", bpe)
    if using_train_shard:
        recipe.register("shard_cursor", sampler)
    try:
        recipe.to(device)
        if resume_ckpt is not None:
            ckpt_model_sd = resume_ckpt.get("model", {})
            ctx_key = next(
                (k for k in ckpt_model_sd if k == "context_size" or k.endswith(".context_size")),
                None,
            )
            prior_ctx = int(ckpt_model_sd[ctx_key]) if ctx_key is not None else CTX
            restore_training_state(
                recipe,
                resume_ckpt,
                opt_cb,
                scheduler,
                override_initial_lrs=(
                    initial_lrs_before_sched if explicit_lr_override else None
                ),
                model=basem,
                target_ctx=CTX,
                rope_base=rope_base,
            )
            if using_train_shard and shard_start_chunk > 0:
                sampler.cursor = max(sampler.start_chunk, min(int(shard_start_chunk), sampler.end_chunk))
                sampler._epoch = 0
                sampler._pos_in_epoch = 0
            if prior_ctx != CTX or rope_base is not None:
                print(
                    f"Extended context on resume: ctx={prior_ctx} -> {CTX} "
                    f"(rope_base={rope_base if rope_base is not None else 'preserved'})"
                )
            resumed_iters = int(
                resume_ckpt.get("callbacks", {}).get("state", {}).get("iters", 0)
            )
            resumed_toks = (
                resume_ckpt.get("callbacks", {})
                .get("state", {})
                .get("metrics", {})
                .get("num_tokens", 0)
            )
            cur_note = f", shard_cursor={sampler.cursor:,}" if using_train_shard else ""
            if isinstance(scheduler, WarmupStableDecay) and scheduler.transitioned_from_ws:
                print(
                    f"Transitioned WSD WS -> Decay from {resume} "
                    f"(preserved full optimizer state, decay_iters={scheduler.decay_iters}, "
                    f"shape={scheduler.decay_shape}, min_lr_ratio={scheduler.min_lr_ratio:.4f}, "
                    f"prior iters={resumed_iters}, num_tokens={resumed_toks / 1e6:.2f}M{cur_note})"
                )
            else:
                print(
                    f"Resumed full training state from {resume} "
                    f"(iters={resumed_iters}, num_tokens={resumed_toks / 1e6:.2f}M{cur_note})"
                )
        try:
            recipe.run(max_steps)
        except _TrainingBudgetReached:
            print(f"[DONE] Reached exact training budget ({budget_iters:,} microbatches).", flush=True)
            if rank == 0 and out_dir_eff:
                final_pth = Path(out_dir_eff) / "ckpt_final.pth"
                atomic_torch_save(recipe.state_dict(), final_pth)
                print(f"[SAVED FINAL] {final_pth}", flush=True)

        if rank == 0 and (save_bf16 or endswa_cb is not None):
            slug = model_size.replace("-", "_")
            if save_bf16:
                bf_path = Path(out_dir_eff) / f"{slug}_final_bf16.pt"
                save_bf16_snapshot(basem, model_size, bpe, bf_path)
                print(f"[SAVED BF16] {bf_path}", flush=True)
            if endswa_cb is not None:
                avg_sd = endswa_cb.averaged_bf16_state_dict()
                if avg_sd is not None:
                    swa_path = Path(out_dir_eff) / f"{slug}_endSWA{endswa_cb.count}_bf16.pt"
                    save_bf16_snapshot(basem, model_size, bpe, swa_path, state_dict=avg_sd)
                    print(f"[SAVED endSWA{endswa_cb.count} BF16] {swa_path}", flush=True)
    finally:
        if recipe.trackio_run is not None:
            trackio.finish()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Peak AdamW LR (default: auto width-scaled: 3e-3@<=256d, ~2e-3@512d, ~1.55e-3@768d)",
    )
    parser.add_argument(
        "--lr-scale",
        type=float,
        default=1.0,
        help="Global LR multiplier scaling AdamW, Muon, and embedding LRs together (keeps Muon/Adam ratio & wd invariant)",
    )
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--embed-lr", type=float, default=None)
    parser.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument(
        "--z-loss",
        type=float,
        default=0.0,
        help="Optional PaLM-style logit z-loss coefficient (e.g. 1e-4) to prevent pre-logit SwiGLU/logit explosion",
    )
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument(
        "--schedule",
        default="cosine",
        choices=["cosine", "wsd"],
        help="LR schedule: 'cosine' (default) or 'wsd' (Warmup-Stable-Decay)",
    )
    parser.add_argument(
        "--phase",
        default="ws",
        choices=["ws", "decay", "full"],
        help="WSD phase when --schedule wsd: 'ws' (warmup+stable), 'decay' (resume from WS keeping optimizer state), or 'full'",
    )
    parser.add_argument(
        "--decay-iters",
        type=int,
        default=None,
        help="Microbatch count for WSD decay phase (defaults to 20%% of total_iters if omitted)",
    )
    parser.add_argument(
        "--decay-shape",
        default="cosine",
        choices=["cosine", "linear", "sqrt"],
        help="Decay curve shape for WSD decay phase (default: cosine)",
    )
    parser.add_argument(
        "--decay-warmup-iters",
        type=int,
        default=0,
        help="Optional short linear warmup (in microbatches) at start of WSD decay (e.g. 400 when resuming from SWA v_only)",
    )
    parser.add_argument(
        "--decay-start-frac",
        type=float,
        default=None,
        help="Peak LR fraction at start of SWA decay (e.g. 0.16); paired with --decay-floor-frac for safe floor",
    )
    parser.add_argument(
        "--decay-floor-frac",
        type=float,
        default=None,
        help="Peak LR fraction at end of SWA decay (e.g. 0.05); auto-computes min_lr_ratio = floor/start",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.01,
        help="Warmup fraction of total_iters (default: 0.01)",
    )
    parser.add_argument(
        "--decay-curriculum",
        default="none",
        choices=["none", "h2e", "h2e-bpb"],
        help="Online self-scored difficulty curriculum during decay ('h2e': percentile bands, 'h2e-bpb': absolute BPB threshold bands)",
    )
    parser.add_argument(
        "--curriculum-hard-band",
        default="0.40,0.80",
        help="BPB band for first half of h2e decay (e.g. '0.40,0.80' or '1.00,1.35' for h2e-bpb)",
    )
    parser.add_argument(
        "--curriculum-easy-band",
        default="0.10,0.40",
        help="BPB band for second half of h2e decay (e.g. '0.10,0.40' or '0.88,1.08' for h2e-bpb)",
    )
    parser.add_argument(
        "--curriculum-replay-band",
        default=None,
        help="Optional Phase-2 ZPD replay band for replay-safe h2e v2 (e.g. '1.08,1.35')",
    )
    parser.add_argument(
        "--curriculum-replay-frac",
        type=float,
        default=0.0,
        help="Fraction of Phase-2 samples drawn from --curriculum-replay-band (e.g. 0.15625 for 5/32)",
    )
    parser.add_argument(
        "--curriculum-split",
        type=float,
        default=0.5,
        help="Decay progress fraction where h2e switches from hard_band to easy_band (default: 0.5)",
    )
    parser.add_argument(
        "--shard-start-chunk",
        type=int,
        default=0,
        help="Starting chunk offset in a .u16/.pt shard (overrides saved cursor on --resume when > 0)",
    )
    parser.add_argument(
        "--shard-end-chunk",
        type=int,
        default=None,
        help="Optional exclusive ending chunk offset in a .u16/.pt shard",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Checkpoint output directory (default: model_<model>)",
    )
    parser.add_argument("--chinchilla-factor", type=float, default=1.0)
    parser.add_argument("--model", default="fim-xxs")
    parser.add_argument("--pretrained")
    parser.add_argument(
        "--resume",
        help="Resume full training state (model, optimizer, LR scheduler, shard_cursor, iters, num_tokens) from a checkpoint",
    )
    parser.add_argument("--bpe")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--global-batch-size", type=int, default=16_384)
    parser.add_argument("--data", default="data/")
    parser.add_argument("--experiment", default="base", choices=EXPERIMENTS.keys())
    parser.add_argument("--max-steps", type=int, default=100, help="Maximum epochs over the dataset")
    parser.add_argument(
        "--max-opt-steps",
        type=int,
        default=None,
        help="Exact optimizer-step budget (stops cleanly once reached)",
    )
    parser.add_argument(
        "--no-stop-at-budget",
        action="store_true",
        help="Allow training past the Chinchilla/decay budget until --max-steps epochs finish",
    )
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument(
        "--rope-base",
        type=float,
        default=None,
        help="RoPE base frequency theta (default: 10000 from scratch, preserve checkpoint on --resume; e.g. 50000 for ABF context extension to ctx=2048)",
    )
    parser.add_argument(
        "--test-dir",
        help="Eval directory, .u16 shard, or balanced multi-source .pt dict (e.g. benchmarks/assets/eval512_balanced.pt)",
    )
    parser.add_argument(
        "--test-every",
        type=int,
        default=2000,
        help="Evaluation & checkpoint frequency in microbatches (default: 2000)",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=20,
        help="Training metric log frequency in microbatches (default: 20)",
    )
    parser.add_argument(
        "--sample-eval",
        action="store_true",
        help="Generate 10 autoregressive text samples during periodic evaluations (off by default for speed)",
    )
    parser.add_argument(
        "--no-sample-eval",
        action="store_true",
        help="Skip autoregressive text sampling during periodic evaluations (default)",
    )
    parser.add_argument(
        "--save-bf16",
        action="store_true",
        help="Save a compact _final_bf16.pt snapshot at completion",
    )
    parser.add_argument(
        "--end-swa",
        type=int,
        default=0,
        help="If >1, average the last N evenly spaced snapshots near budget end into *_endSWA<N>_bf16.pt",
    )
    args = parser.parse_args()

    if not args.bpe and not args.pretrained and not args.resume:
        raise ValueError("Either --bpe, --pretrained, or --resume must be specified")

    train_kwargs = dict(
        datapath=args.data,
        lr=args.lr,
        lr_scale=args.lr_scale,
        chinchilla_factor=args.chinchilla_factor,
        model_size=args.model,
        pretrained=args.pretrained,
        bpe_path=args.bpe,
        batch_size=args.batch_size,
        global_batch_size=args.global_batch_size,
        experiment=args.experiment,
        max_steps=args.max_steps,
        max_opt_steps=args.max_opt_steps,
        stop_at_budget=not args.no_stop_at_budget,
        ctx=args.ctx,
        rope_base=args.rope_base,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        resume=args.resume,
        optimizer_name=args.optimizer,
        muon_lr=args.muon_lr,
        embed_lr=args.embed_lr,
        clip_grad=args.clip_grad,
        min_lr_ratio=args.min_lr_ratio,
        schedule=args.schedule,
        phase=args.phase,
        decay_iters=args.decay_iters,
        decay_shape=args.decay_shape,
        decay_warmup_iters=args.decay_warmup_iters,
        decay_start_frac=args.decay_start_frac,
        decay_floor_frac=args.decay_floor_frac,
        warmup_ratio=args.warmup_ratio,
        decay_curriculum=args.decay_curriculum,
        curriculum_hard_band=args.curriculum_hard_band,
        curriculum_easy_band=args.curriculum_easy_band,
        curriculum_replay_band=args.curriculum_replay_band,
        curriculum_replay_frac=args.curriculum_replay_frac,
        curriculum_split=args.curriculum_split,
        shard_start_chunk=args.shard_start_chunk,
        shard_end_chunk=args.shard_end_chunk,
        z_loss=args.z_loss,
        test_every=args.test_every,
        log_every=args.log_every,
        sample_eval=bool(args.sample_eval and not args.no_sample_eval),
        save_bf16=args.save_bf16,
        end_swa=args.end_swa,
    )

    if torch.cuda.is_available():
        tch.utils.parallel_run(train, **train_kwargs)
    else:
        train(rank=0, world_size=1, **train_kwargs)
