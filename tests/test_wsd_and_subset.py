"""Unit and integration tests for WSD scheduling, optimizer-preserving WS->Decay,
papote.select_subset, and papote.probe."""

from pathlib import Path
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torchelie as tch
import torchelie.callbacks as tcb

from papote.bpe import BPE
from papote.data_utils import ChunkSampler, NextTokenObjective, Tokenize
from papote.model import Transformer
from papote.probe import PROBE_SUITES, generate_continuation, run_probes
from papote.select_subset import (
    chunk_rep4_rate,
    collect_text_files,
    has_whitespace_junk,
    score_files_bpb,
    select_indices_by_bpb,
)
from papote.train import (
    WarmupStableDecay,
    build_optimizer,
    build_scheduler,
    restore_training_state,
)


def _tiny_model(vocab_size=64, hidden_size=32, num_heads=2, num_layers=1, ctx=16):
    return Transformer(
        num_tokens=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        head_size=hidden_size // num_heads,
        context_size=ctx,
    )


def test_wsd_ws_phase_warms_up_and_stays_stable_indefinitely():
    p = nn.Parameter(torch.zeros(4))
    opt = torch.optim.SGD([{"params": [p], "lr": 1.0, "momentum": 0.95}])
    sched = WarmupStableDecay(
        opt,
        total_iters=100,
        phase="ws",
        warmup_ratio=0.1,
        mom_warmup_iters=20,
        mom_start=0.85,
    )

    assert opt.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)
    assert opt.param_groups[0]["momentum"] == pytest.approx(0.85, abs=1e-12)

    for _ in range(10):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1.0, rel=1e-6)
    assert opt.param_groups[0]["momentum"] == pytest.approx(0.95, rel=1e-6)

    # Even far past total_iters, WS stays flat at peak LR
    for _ in range(500):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1.0, rel=1e-6)
    assert sched.state_dict() == {"last_epoch": 510, "phase": "ws"}


@pytest.mark.parametrize("shape", ["cosine", "linear", "sqrt"])
def test_wsd_decay_phase_shapes_and_endpoints(shape):
    p = nn.Parameter(torch.zeros(4))
    opt = torch.optim.SGD([{"params": [p], "lr": 2.0, "momentum": 0.95}])
    sched = WarmupStableDecay(
        opt,
        total_iters=1000,
        phase="decay",
        decay_iters=40,
        decay_shape=shape,
        min_lr_ratio=0.1,
        mom_start=0.85,
    )

    # Decay starts at peak LR with momentum already warmed up
    assert opt.param_groups[0]["lr"] == pytest.approx(2.0, rel=1e-6)
    assert opt.param_groups[0]["momentum"] == pytest.approx(0.95, rel=1e-6)

    prev = opt.param_groups[0]["lr"]
    for _ in range(40):
        sched.step()
        cur = opt.param_groups[0]["lr"]
        assert cur < prev
        prev = cur

    assert opt.param_groups[0]["lr"] == pytest.approx(0.2, rel=1e-6)
    # Extra steps clamp cleanly at min_lr_ratio
    sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.2, rel=1e-6)


def test_wsd_full_single_run_schedule():
    p = nn.Parameter(torch.zeros(4))
    opt = torch.optim.SGD([{"params": [p], "lr": 1.0}])
    sched = build_scheduler(
        opt,
        schedule="wsd",
        total_iters=100,
        phase="full",
        warmup_ratio=0.1,
        decay_iters=20,
        decay_shape="linear",
        min_lr_ratio=0.0,
    )
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)
    for _ in range(10):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1.0, rel=1e-6)
    for _ in range(70):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1.0, rel=1e-6)
    for _ in range(10):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.5, rel=1e-6)
    for _ in range(10):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)


def test_ws_to_decay_preserves_full_optimizer_state_and_mid_decay_resume():
    """Verify AdamW exp_avg / exp_avg_sq / step survive WS -> Decay untouched,
    new accumulation settings are not clobbered, decay starts at step 0, and
    resuming mid-decay continues from the saved decay step."""
    torch.manual_seed(0)
    chunks = torch.randint(1, 60, (16, 17), dtype=torch.long)

    def make_recipe(phase: str, accum: int, decay_iters: int = 8):
        model = _tiny_model(vocab_size=64, hidden_size=32, num_heads=2, num_layers=1, ctx=16)
        opt = build_optimizer(model, lr=1e-3, optimizer_name="adamw", use_cuda=False)
        sched = build_scheduler(
            opt,
            schedule="wsd",
            total_iters=16,
            phase=phase,
            warmup_ratio=0.25,
            decay_iters=decay_iters,
            decay_shape="linear",
            min_lr_ratio=0.0,
        )
        ds = TensorDataset(chunks[:, :-1], chunks[:, 1:])
        loader = DataLoader(ds, batch_size=2, drop_last=True)

        def train_fun(batch):
            x, y = batch
            loss = model(x, output_ids=y).mean()
            (loss / accum).backward()
            return {"loss": loss.item()}

        recipe = tch.recipes.TrainAndCall(
            model,
            train_fun,
            lambda: {},
            loader,
            log_every=100,
            test_every=1000,
            checkpoint=None,
            trackio_project=None,
        )
        opt_cb = tcb.Optimizer(
            opt, accumulation=accum, grad_multiplier=accum, clip_grad_norm=1.0
        )
        recipe.callbacks.add_callbacks(
            [tcb.LRSched(sched, metric=None, step_each_batch=True), opt_cb]
        )
        return recipe, model, opt, opt_cb, sched

    # Phase 1: run WS for 1 epoch (8 batches -> 4 optimizer steps with accum=2)
    r_ws, m_ws, opt_ws, _opt_cb_ws, sched_ws = make_recipe("ws", accum=2)
    r_ws.run(1)
    assert sched_ws.last_epoch == 8
    assert opt_ws.param_groups[0]["lr"] == pytest.approx(1e-3, rel=1e-6)
    assert len(opt_ws.state) > 0

    ws_ckpt = r_ws.state_dict()
    saved_moments = {
        idx: {
            k: v.clone() if torch.is_tensor(v) else v
            for k, v in st.items()
        }
        for idx, st in enumerate(opt_ws.state.values())
    }

    # Phase 2: transition WS -> Decay with a DIFFERENT accumulation=4
    r_d, m_d, opt_d, opt_cb_d, sched_d = make_recipe("decay", accum=4, decay_iters=8)
    restore_training_state(r_d, ws_ckpt, opt_cb_d, sched_d)

    # 1. Optimizer state tensors preserved bit-for-bit!
    assert len(opt_d.state) == len(saved_moments)
    for idx, st in enumerate(opt_d.state.values()):
        for k, expected in saved_moments[idx].items():
            if torch.is_tensor(expected):
                torch.testing.assert_close(st[k], expected, rtol=0, atol=0)
            else:
                assert st[k] == expected

    # 2. Model weights match WS checkpoint
    for p1, p2 in zip(m_ws.parameters(), m_d.parameters()):
        torch.testing.assert_close(p1, p2, rtol=0, atol=0)

    # 3. Phase-2 accumulation was NOT clobbered by WS checkpoint's AutoStateDict
    assert opt_cb_d.accumulation == 4
    assert opt_cb_d.grad_multiplier == 4

    # 4. Scheduler cleanly transitioned to decay step 0 at exact peak LR
    assert sched_d.transitioned_from_ws is True
    assert sched_d.last_epoch == 0
    assert opt_d.param_groups[0]["lr"] == pytest.approx(1e-3, rel=1e-6)

    # Step halfway through decay (4 of 8 batches) -> LR should be 0.5 * peak
    for _ in range(4):
        sched_d.step()
    assert opt_d.param_groups[0]["lr"] == pytest.approx(5e-4, rel=1e-6)
    mid_decay_ckpt = r_d.state_dict()

    # 5. Mid-decay resume restores last_epoch=4 without resetting to 0
    r_d2, _m2, opt_d2, opt_cb_d2, sched_d2 = make_recipe("decay", accum=4, decay_iters=8)
    restore_training_state(r_d2, mid_decay_ckpt, opt_cb_d2, sched_d2)
    assert sched_d2.transitioned_from_ws is False
    assert sched_d2.last_epoch == 4
    assert opt_d2.param_groups[0]["lr"] == pytest.approx(5e-4, rel=1e-6)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and hasattr(torch.optim, "Muon")),
    reason="CUDA Muon unavailable",
)
def test_ws_to_decay_preserves_muon_and_adamw_state_on_cuda():
    """Verify CompositeOptimizer (AdamW + Muon) keeps every momentum_buffer and
    AdamW moment tensor intact across a WS -> Decay checkpoint transition on CUDA."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    chunks = torch.randint(1, 60, (8, 17), dtype=torch.long)

    def make_cuda_recipe(phase: str):
        model = _tiny_model(vocab_size=64, hidden_size=64, num_heads=2, num_layers=2, ctx=16).to(device)
        opt = build_optimizer(model, lr=1e-3, optimizer_name="muon", use_cuda=True)
        sched = build_scheduler(
            opt,
            schedule="wsd",
            total_iters=8,
            phase=phase,
            warmup_ratio=0.25,
            decay_iters=4,
            decay_shape="cosine",
            min_lr_ratio=0.0,
        )
        ds = TensorDataset(chunks[:, :-1], chunks[:, 1:])
        loader = DataLoader(ds, batch_size=2, drop_last=True)

        def train_fun(batch):
            x, y = batch[0].to(device), batch[1].to(device)
            loss = model(x, output_ids=y).mean()
            loss.backward()
            return {"loss": loss.item()}

        recipe = tch.recipes.TrainAndCall(
            model, train_fun, lambda: {}, loader, log_every=100, test_every=1000, checkpoint=None, trackio_project=None
        )
        opt_cb = tcb.Optimizer(opt, accumulation=1, grad_multiplier=1, clip_grad_norm=1.0)
        recipe.callbacks.add_callbacks([tcb.LRSched(sched, metric=None, step_each_batch=True), opt_cb])
        recipe.to(device)
        return recipe, opt, opt_cb, sched

    r_ws, opt_ws, _cb_ws, _sched_ws = make_cuda_recipe("ws")
    r_ws.run(1)
    ws_ckpt = r_ws.state_dict()
    adam_ws, muon_ws = opt_ws.optimizers
    assert len(muon_ws.state) > 0 and len(adam_ws.state) > 0
    saved_muon = [
        {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in st.items()}
        for st in muon_ws.state.values()
    ]
    saved_adam = [
        {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in st.items()}
        for st in adam_ws.state.values()
    ]

    r_d, opt_d, cb_d, sched_d = make_cuda_recipe("decay")
    restore_training_state(r_d, ws_ckpt, cb_d, sched_d)
    adam_d, muon_d = opt_d.optimizers

    assert sched_d.transitioned_from_ws is True
    assert sched_d.last_epoch == 0
    for st_got, st_exp in zip(muon_d.state.values(), saved_muon):
        for k, v in st_exp.items():
            if torch.is_tensor(v):
                torch.testing.assert_close(st_got[k], v, rtol=0, atol=0)
    for st_got, st_exp in zip(adam_d.state.values(), saved_adam):
        for k, v in st_exp.items():
            if torch.is_tensor(v):
                torch.testing.assert_close(st_got[k], v, rtol=0, atol=0)
    # Muon momentum must already be at target_momentum (0.95), NOT reset to 0.85
    assert muon_d.param_groups[0]["momentum"] == pytest.approx(0.95, rel=1e-6)


def test_select_subset_filters_scoring_and_path_list_roundtrip(tmp_path):
    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    assert has_whitespace_junk("hello    world")
    assert has_whitespace_junk("a\n\n\n\nb")
    assert not has_whitespace_junk("hello world\n\nnext paragraph")

    assert chunk_rep4_rate([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]) > 0.5
    assert chunk_rep4_rate(list(range(20))) == pytest.approx(0.0)

    # Create a tiny synthetic corpus: 4 clean varied files + 1 duplicate + 1 ws-junk + 1 loop
    data_dir = tmp_path / "corpus"
    data_dir.mkdir()
    clean_words = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
        "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    ]
    for k in range(4):
        txt = " ".join(
            f"{clean_words[(i * 7 + j + k * 3) % len(clean_words)]}{i * 10 + j + k * 100}"
            for i in range(20)
            for j in range(4)
        )
        (data_dir / f"clean_{k}.txt").write_text(txt)
    # Exact duplicate of clean_0.txt (should be dropped)
    (data_dir / "clean_0_dup.txt").write_text((data_dir / "clean_0.txt").read_text())
    (data_dir / "ws_junk.txt").write_text("bonjour    " * 60)
    (data_dir / "loop.txt").write_text("ab cd " * 80)

    ctx = 16
    model = _tiny_model(vocab_size=len(bpe.vocab), hidden_size=32, num_heads=2, num_layers=1, ctx=ctx)
    files = collect_text_files(str(data_dir))
    kept_files, bpbs, dropped_files = score_files_bpb(
        model,
        files,
        bpe,
        ctx,
        batch_size=4,
        max_rep4=0.05,
        drop_ws_junk=True,
        dedup=True,
        min_tokens=16,
        device=torch.device("cpu"),
        show_progress=False,
    )
    assert len(kept_files) == 4
    assert len(dropped_files) == 3
    assert bpbs.shape == (4,)
    assert torch.isfinite(bpbs).all() and (bpbs > 0).all()

    sel = select_indices_by_bpb(bpbs, keep_pct=50.0)
    assert len(sel) == 2
    unsel_mask = torch.ones(len(kept_files), dtype=torch.bool)
    unsel_mask[sel] = False
    assert bpbs[sel].max().item() <= bpbs[unsel_mask].min().item() + 1e-6

    # Write selected file paths (one per line) and feed directly to ChunkSampler
    selected_paths = [kept_files[i] for i in sel.tolist()]
    list_file = tmp_path / "easy_files.txt"
    list_file.write_text("\n".join(selected_paths) + "\n")

    sampler = ChunkSampler(
        str(list_file),
        ctx + 1,
        "<|SOH|>",
        Tokenize(bpe),
        to_input_and_target=NextTokenObjective(),
    )
    assert sampler.files == selected_paths
    x, y = next(iter(sampler))
    assert x.shape == (ctx,) and y.shape == (ctx,)


def test_probe_suites_and_native_transformer_generation():
    assert set(PROBE_SUITES.keys()) == {
        "capabilities",
        "story",
        "vinyals",
        "erotica_qa",
        "psychology",
    }
    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _tiny_model(
        vocab_size=len(bpe.vocab), hidden_size=32, num_heads=2, num_layers=1, ctx=32
    )
    out = generate_continuation(
        model, bpe, "Bonjour", max_new_tokens=8, temperature=0.8, top_p=0.9, seed=7
    )
    assert isinstance(out, str)
    res = run_probes(model, bpe, ["psychology"], max_new_tokens=6, seed=7)
    assert len(res["psychology"]) == len(PROBE_SUITES["psychology"])
    assert all(isinstance(item["continuation"], str) for item in res["psychology"])

