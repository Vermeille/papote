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


def train(
    *,
    datapath,
    lr,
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

    if pretrained is not None:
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

    # weight decay from Cramming paper: 0.01
    # weight decay from LLaMA: 0.1
    # betas from LLaMA / nanoGPT
    optimizer = AdamW(
        [
            {"params": params, "lr": lr, "weight_decay": 0.1 if decayable else 0.0}
            for (decayable, fan_in), params in basem.mu_parametrization().items()
        ],
        betas=(0.95, 0.95),
    )  # transformer++ betas

    loss_fn = exp.loss_weighting()

    def train_fun(batch):
        x, y = exp.prepare_batch(batch)
        x, y = x.to(device), y.to(device)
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
            xgpu = x.to(device)
            ygpu = y.to(device)
            mask = exp.loss_mask(xgpu, ygpu)
            with torch.autocast("cuda"):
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
        checkpoint=f"model_{model_size}" if rank == 0 else None,
        trackio_project=f"mylm-{experiment}"
        if rank == 0 and torch.cuda.is_available()
        else None,
    )
    callbacks = [
        tcb.Optimizer(
            optimizer,
            log_lr=True,
            # clip_grad_norm=0.5,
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
                tch.lr_scheduler.CosineDecay(
                    optimizer,
                    num_iters,
                    warmup_ratio=0.01 if pretrained is None else 0.0,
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
        recipe.run(max_steps)
    finally:
        if recipe.trackio_run is not None:
            trackio.finish()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--chinchilla-factor", type=float, default=1.0)
    parser.add_argument("--model", default="fim-xxs")
    parser.add_argument("--pretrained")
    parser.add_argument("--bpe")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--global-batch-size", type=int, default=500_000)
    parser.add_argument("--data", default="data/")
    parser.add_argument("--experiment", default="base", choices=EXPERIMENTS.keys())
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--test-dir")
    args = parser.parse_args()

    if not args.bpe and not args.pretrained:
        raise ValueError("Either --bpe or --pretrained must be specified")

    if torch.cuda.is_available():
        tch.utils.parallel_run(
            train,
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
        )
    else:
        train(
            datapath=args.data,
            lr=args.lr,
            chinchilla_factor=args.chinchilla_factor,
            model_size=args.model,
            pretrained=args.pretrained,
            bpe_path=args.bpe,
            batch_size=args.batch_size,
            global_batch_size=args.global_batch_size,
            rank=0,
            world_size=1,
            experiment=args.experiment,
            max_steps=args.max_steps,
            ctx=args.ctx,
            test_dir=args.test_dir,
        )
