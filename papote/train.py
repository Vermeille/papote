import html
import math
import torch
import torch.nn.functional as F
import random
import torchelie as tch
import trackio
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import torchelie.callbacks as tcb
from contextlib import nullcontext
from papote.sampler import default_sampler
from papote.model import make_transformer
import papote.data_utils as data
from papote.bpe import BPE
import papote.metrics as metrics
from papote.experiments import EXPERIMENTS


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


class LogCtxLoss:
    def __init__(self, loss):
        self.loss = loss

    def to_trackio(self):
        values = torch.as_tensor(self.loss).detach().cpu().tolist()
        return trackio.Table(
            columns=["position", "value"],
            data=[[position, value] for position, value in enumerate(values)],
        )

    def __pickle__(self):
        return self.loss

    def __unpickle__(self, loss):
        self.loss = loss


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

    def step(self):
        self.last_epoch += 1
        self._apply_schedule()

    def state_dict(self):
        return {"last_epoch": self.last_epoch}

    def load_state_dict(self, state_dict):
        self.last_epoch = state_dict.get("last_epoch", 0)
        self._apply_schedule()


def _is_input_embedding(name: str, p: torch.Tensor) -> bool:
    return p.ndim == 2 and "embedding" in name and "unembed" not in name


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
    optimizer_name: str = "muon",
    muon_lr: float | None = None,
    embed_lr: float | None = None,
    weight_decay: float = 0.1,
    use_cuda: bool = False,
):
    """Build Muon+AdamW (default on CUDA) or AdamW optimizer with width-scaled defaults."""
    hidden_size = _model_hidden_size(basem)
    eff_lr = default_lr_for_width(hidden_size) if lr is None else float(lr)
    eff_muon_lr = (
        float(muon_lr)
        if muon_lr is not None
        else (default_muon_lr_for_width(hidden_size) if lr is None else eff_lr * 6.0)
    )
    use_muon = (
        optimizer_name == "muon"
        and use_cuda
        and hasattr(torch.optim, "Muon")
    )
    if use_muon:
        muon_params, adam_decay, adam_nodecay, embed_params = [], [], [], []
        for name, p in basem.named_parameters():
            if not p.requires_grad:
                continue
            if _is_input_embedding(name, p):
                embed_params.append(p)
            elif (
                p.ndim == 2
                and "embedding" not in name
                and "unembed" not in name
                and min(p.shape) >= 32
            ):
                muon_params.append(p)
            elif p.ndim <= 1 or "embedding" in name:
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
            if embed_params:
                elr_emb = (
                    float(embed_lr)
                    if embed_lr is not None
                    else _default_embed_lr(embed_params)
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
            opts.append(
                torch.optim.Muon(
                    muon_params,
                    lr=eff_muon_lr,
                    momentum=0.95,
                    weight_decay=weight_decay,
                    adjust_lr_fn="original",
                )
            )
            return CompositeOptimizer(opts)

    embed_params = [
        p
        for name, p in basem.named_parameters()
        if p.requires_grad and _is_input_embedding(name, p)
    ]
    embed_ids = {id(p) for p in embed_params}
    adam_groups = []
    for (decayable, _fan_in), params in basem.mu_parametrization().items():
        filtered = [p for p in params if id(p) not in embed_ids]
        if filtered:
            adam_groups.append(
                {
                    "params": filtered,
                    "lr": eff_lr,
                    "weight_decay": weight_decay if decayable else 0.0,
                }
            )
    if embed_params:
        elr_emb = (
            float(embed_lr)
            if embed_lr is not None
            else _default_embed_lr(embed_params)
        )
        adam_groups.append(
            {"params": embed_params, "lr": elr_emb, "weight_decay": 0.0}
        )
    fused_adam = use_cuda and all(
        p.is_cuda for g in adam_groups for p in g["params"]
    )
    return AdamW(adam_groups, betas=(0.9, 0.95), fused=fused_adam)


def train(
    *,
    datapath,
    lr=None,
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
    ctx=512,
    test_dir="./test",
    output_dir=None,
    resume=None,
    optimizer_name="muon",
    muon_lr=None,
    embed_lr=None,
    clip_grad=1.0,
    min_lr_ratio=0.05,
):
    device = (
        torch.device("cuda", rank) if torch.cuda.is_available() else torch.device("cpu")
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
    FULL_BS = global_batch_size
    LOCAL_BS = batch_size
    CTX = ctx
    ACCUMULATION = int(max(1, round(FULL_BS / (LOCAL_BS * CTX * world_size))))

    resume_ckpt = None
    if resume is not None:
        if pretrained is not None:
            raise ValueError("Cannot specify both --resume and --pretrained")
        resume_ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        checkpoint = resume_ckpt
    elif pretrained is not None:
        checkpoint = torch.load(pretrained, map_location="cpu", weights_only=False)

    if bpe_path is not None:
        print("loading BPE from", bpe_path)
        bpe = BPE.load(bpe_path)
        print(bpe.vocab)
    else:
        print("Using BPE from checkpoint")
        bpe = BPE()
        bpe.load_state_dict(checkpoint["bpe"])

    exp_cls = EXPERIMENTS[experiment]
    exp = exp_cls(bpe, CTX)
    bpe = exp.bpe
    token_bytes = torch.tensor(bpe.token_byte_lengths(), device=device)

    basem = make_transformer(model_size, len(bpe.vocab), CTX).to(device)

    print(basem.num_parameters() / 1e6, "M params")
    print(
        basem.num_parameters_without_embeddings() / 1e6, "M params without embeddings"
    )

    print(
        "computing chinchilla optimal training time:",
        (basem.num_parameters() * 20) / 1e6,
        "M tokens",
    )

    if world_size > 1 and torch.cuda.is_available():
        m = basem  # torch.compile(basem)
        m = DDP(m, device_ids=[rank], output_device=rank)
        # m = FSDP(basem)
    else:
        m = torch.compile(basem)

    if pretrained is not None:
        tch.utils.load_state_dict_forgiving(m, checkpoint["model"], fit_dst_size=True)
    print(m)
    sampler = data.ChunkSampler(
        datapath,
        CTX + 1,
        "<|SOH|>",
        exp.transforms(),
        to_input_and_target=exp.objective(),
        rank=rank,
        world_size=world_size,
    )

    test_sampler = data.ChunkSampler(
        test_dir or "./test",
        CTX + 1,
        "<|SOH|>",
        EXPERIMENTS["base"](bpe, CTX).transforms(),
        to_input_and_target=data.NextTokenObjective(),
    )
    if test_dir is None:
        random.seed(42)
        random.shuffle(sampler.files)
        test_sampler.files = sampler.files[:10]
        sampler.files = sampler.files[10:]

    train_loader = data.SynchronizedDataLoader(
        sampler,
        LOCAL_BS,
        num_workers=4,
        drop_last=True,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    test_loader = DataLoader(test_sampler, LOCAL_BS)

    # chinchilla advises 20 tokens per parameter, without counting the
    # embeddings
    num_iters = round(
        basem.num_parameters_without_embeddings()
        * 20
        * chinchilla_factor
        / (CTX * LOCAL_BS * world_size)
        + 1
    )
    print(
        "#iter",
        num_iters,
        "bs",
        LOCAL_BS,
        "accum",
        ACCUMULATION,
        "#tokens",
        num_iters * CTX * LOCAL_BS * world_size / 1e6,
        "M",
    )
    print("bs", LOCAL_BS, "accum", ACCUMULATION)

    optimizer = build_optimizer(
        basem,
        lr=lr,
        optimizer_name=optimizer_name,
        muon_lr=muon_lr,
        embed_lr=embed_lr,
        weight_decay=0.1,
        use_cuda=torch.cuda.is_available(),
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
        with cast:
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
            metrics_dict = {
                "loss_at_pos": LogCtxLoss(
                    (loss * mask).sum(0) / mask.sum(0).clamp_min(1)
                ),
                "loss_per_sentence": (loss * mask).sum(dim=1)
                / mask.sum(dim=1).clamp_min(1),
                "loss": loss_per_byte.item() / math.log(2),
                "ppl": metrics.perplexity(loss_per_byte).item(),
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
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = []
            for _ in range(10):
                sample = default_sampler(basem, bpe, length=CTX)
                outs.append(sample.sample("<|SOH|>"))

        state = {"metrics": {}}
        test_loss = 0
        topk = tcb.TopkAccAvg(15, False, "running")
        num_bytes = 0
        topk.on_epoch_start(state)
        for x, y in test_loader:
            xgpu = x.to(device, non_blocking=True)
            ygpu = y.to(device, non_blocking=True)
            mask = exp.loss_mask(xgpu, ygpu)
            with torch.autocast("cuda", dtype=torch.bfloat16):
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
            test_loss += loss.sum().item()
            num_bytes += (token_bytes[ygpu] * mask).sum().item()
            del xgpu
            del ygpu
        test_loss = torch.tensor(test_loss / max(num_bytes, 1))
        topk.on_epoch_end(state)

        basem.train()
        torch.cuda.empty_cache()
        return {
            "outs": "<hr/>".join(outs).replace("\n", "<br/>"),
            "loss": test_loss.item() / math.log(2),
            "ppl": metrics.perplexity(test_loss).item(),
            **state["metrics"],
        }

    recipe = tch.recipes.TrainAndCall(
        m,
        train_fun,
        test_fun,
        train_loader,
        log_every=10,
        test_every=500,
        checkpoint=(output_dir or f"model_{model_size}") if rank == 0 else None,
        trackio_project=f"mylm-{experiment}"
        if rank == 0 and torch.cuda.is_available()
        else None,
    )
    callbacks = [
        tcb.Optimizer(
            optimizer,
            log_lr=True,
            clip_grad_norm=clip_grad if clip_grad and clip_grad > 0 else None,
            accumulation=ACCUMULATION,
            grad_multiplier=ACCUMULATION,
        ),
    ]
    if torch.cuda.is_available():
        callbacks.extend(
            [
                NumTokens(bpe.token_to_id("<|NUL|>")),
                tcb.Log("loss", "loss"),
                tcb.Log("ppl", "ppl"),
                # tcb.Log("loss_at_pos", "loss_at_pos"),
                # tcb.Log("pos_weight", "pos_weight"),
                tcb.Log("num_tokens", "num_tokens"),
                # BestAndWorst(bpe),
            ]
        )
        callbacks.insert(
            0,
            tcb.LRSched(
                CosineDecayWithFloor(
                    optimizer,
                    num_iters,
                    warmup_ratio=0.01 if pretrained is None else 0.0,
                    min_lr_ratio=min_lr_ratio,
                ),
                metric=None,
                step_each_batch=True,
            ),
        )
    recipe.callbacks.add_callbacks(callbacks)
    if torch.cuda.is_available():
        recipe.test_loop.callbacks.add_callbacks(
            [
                tcb.Log("outs", "outs"),
                tcb.Log("loss", "loss"),
                tcb.Log("ppl", "ppl"),
                tcb.Log("topk15_acc", "topk15_acc"),
            ]
        )
    if loss_fn is not None:
        recipe.register("loss_fn", loss_fn)
    recipe.register("experiment", experiment)
    recipe.register("model_type", model_size)
    recipe.register("bpe", bpe)
    try:
        recipe.to(device)
        if resume_ckpt is not None:
            recipe.load_state_dict(resume_ckpt)
            resumed_iters = int(
                resume_ckpt.get("callbacks", {}).get("state", {}).get("iters", 0)
            )
            resumed_toks = (
                resume_ckpt.get("callbacks", {})
                .get("state", {})
                .get("metrics", {})
                .get("num_tokens", 0)
            )
            print(
                f"Resumed full training state from {resume} "
                f"(iters={resumed_iters}, num_tokens={resumed_toks / 1e6:.2f}M)"
            )
        recipe.run(max_steps)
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
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--embed-lr", type=float, default=None)
    parser.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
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
        help="Resume full training state (model, optimizer, LR scheduler, iters, num_tokens) from a checkpoint",
    )
    parser.add_argument("--bpe")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--global-batch-size", type=int, default=500_000)
    parser.add_argument("--data", default="data/")
    parser.add_argument("--experiment", default="base", choices=EXPERIMENTS.keys())
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--test-dir")
    args = parser.parse_args()

    if not args.bpe and not args.pretrained and not args.resume:
        raise ValueError("Either --bpe, --pretrained, or --resume must be specified")

    train_kwargs = dict(
        datapath=args.data,
        lr=args.lr,
        chinchilla_factor=args.chinchilla_factor,
        model_size=args.model,
        pretrained=args.pretrained,
        bpe_path=args.bpe,
        batch_size=args.batch_size,
        global_batch_size=args.global_batch_size,
        experiment=args.experiment,
        max_steps=args.max_steps,
        ctx=args.ctx,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        resume=args.resume,
        optimizer_name=args.optimizer,
        muon_lr=args.muon_lr,
        embed_lr=args.embed_lr,
        clip_grad=args.clip_grad,
        min_lr_ratio=args.min_lr_ratio,
    )

    if torch.cuda.is_available():
        tch.utils.parallel_run(train, **train_kwargs)
    else:
        train(rank=0, world_size=1, **train_kwargs)
