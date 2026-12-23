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
from papote.model import (
    Rotary,
    Transformer,
    load_checkpoint,
    make_transformer,
    transformer_from_checkpoint,
)
from papote.probe import PROBE_SUITES, generate_continuation, run_probes
from papote.select_subset import (
    chunk_rep4_rate,
    collect_text_files,
    has_whitespace_junk,
    score_files_bpb,
    select_indices_by_bpb,
)
from papote.train import (
    AtomicCheckpoint,
    BudgetStopCallback,
    CosineDecayWithFloor,
    DifficultyCurriculumLoader,
    EndSWACallback,
    WarmupStableDecay,
    _TrainingBudgetReached,
    _load_multisource_eval_pt,
    atomic_torch_save,
    build_optimizer,
    build_scheduler,
    default_lr_for_width,
    default_muon_lr_for_width,
    install_atomic_checkpoints,
    parse_difficulty_band,
    restore_training_state,
    save_bf16_snapshot,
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
    chunks_out = list(sampler)
    assert chunks_out and any(x.shape == (ctx,) and y.shape == (ctx,) for x, y in chunks_out)


def test_probe_suites_and_native_transformer_generation():
    assert set(PROBE_SUITES.keys()) == {
        "psychology_depth",
        "living_dialogue",
        "plot_and_setup",
        "vinyals",
        "erotica_qa",
        "reality_check",
    }
    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _tiny_model(
        vocab_size=len(bpe.vocab), hidden_size=32, num_heads=2, num_layers=1, ctx=32
    )
    out = generate_continuation(
        model, bpe, "Bonjour", max_new_tokens=8, temperature=0.8, top_p=0.9, seed=7
    )
    assert isinstance(out, str)
    res = run_probes(model, bpe, ["psychology_depth"], max_new_tokens=6, seed=7)
    assert len(res["psychology_depth"]) == len(PROBE_SUITES["psychology_depth"])
    assert all(isinstance(item["continuation"], str) for item in res["psychology_depth"])


def test_scheduler_decay_progress():
    p = nn.Parameter(torch.zeros(4))
    opt_ws = torch.optim.SGD([{"params": [p], "lr": 1.0}])
    sched_ws = WarmupStableDecay(opt_ws, total_iters=20, phase="ws", warmup_ratio=0.2)
    assert sched_ws.decay_progress() is None
    for _ in range(30):
        sched_ws.step()
        assert sched_ws.decay_progress() is None

    opt_d = torch.optim.SGD([{"params": [p], "lr": 1.0}])
    sched_d = WarmupStableDecay(opt_d, total_iters=100, phase="decay", decay_iters=10)
    assert sched_d.decay_progress() == pytest.approx(0.0)
    for _ in range(5):
        sched_d.step()
    assert sched_d.decay_progress() == pytest.approx(0.5)
    for _ in range(10):
        sched_d.step()
    assert sched_d.decay_progress() == pytest.approx(1.0)

    opt_f = torch.optim.SGD([{"params": [p], "lr": 1.0}])
    sched_f = WarmupStableDecay(
        opt_f, total_iters=20, phase="full", warmup_ratio=0.1, decay_iters=10
    )
    for _ in range(10):
        assert sched_f.decay_progress() is None
        sched_f.step()
    assert sched_f.decay_progress() == pytest.approx(0.0)
    for _ in range(5):
        sched_f.step()
    assert sched_f.decay_progress() == pytest.approx(0.5)

    opt_c = torch.optim.SGD([{"params": [p], "lr": 1.0}])
    sched_c = CosineDecayWithFloor(opt_c, total_iters=20, warmup_ratio=0.25)
    for _ in range(5):
        assert sched_c.decay_progress() is None
        sched_c.step()
    assert sched_c.decay_progress() == pytest.approx(0.0)
    for _ in range(15):
        sched_c.step()
    assert sched_c.decay_progress() == pytest.approx(1.0)


def test_parse_difficulty_band_validation():
    assert parse_difficulty_band("0.40,0.80") == (0.40, 0.80)
    assert parse_difficulty_band(" 0.1 , 0.4 ") == (0.1, 0.4)
    assert parse_difficulty_band((0.2, 0.7)) == (0.2, 0.7)
    with pytest.raises(ValueError):
        parse_difficulty_band("0.50,0.50")
    with pytest.raises(ValueError):
        parse_difficulty_band("0.80,0.40")
    with pytest.raises(ValueError):
        parse_difficulty_band("-0.1,0.5")
    with pytest.raises(ValueError):
        parse_difficulty_band("0.40")


class _StubExp:
    def prepare_batch(self, batch):
        return batch

    def model_inputs(self, x):
        return x

    def loss_mask(self, x, y):
        return y.ne(0)


class _LinearScoreModel(nn.Module):
    """Deterministic model whose per-token loss equals x[:, 0] (the chunk's difficulty tag)."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x, output_ids=None):
        # Assign exact per-token nat loss proportional to first token id (1..100)
        vals = x[:, :1].float().expand_as(output_ids) * 0.05
        return vals + 0.0 * self.dummy


def test_difficulty_curriculum_loader_passthrough_and_h2e_transition():
    torch.manual_seed(0)
    # 400 unique chunks with exact known difficulty tags 1..100 (4 copies with distinct prefixes)
    rows = []
    for rep in range(4):
        for diff in range(1, 101):
            seq = torch.full((17,), diff, dtype=torch.long)
            seq[1] = rep + 1  # unique 16-token prefix
            rows.append(seq)
    chunks = torch.stack(rows, dim=0)
    perm = torch.randperm(len(chunks))
    chunks = chunks[perm]

    ds = TensorDataset(chunks[:, :-1], chunks[:, 1:])
    raw_loader = DataLoader(ds, batch_size=8, drop_last=True)

    model = _LinearScoreModel()
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    # Full WSD: 4 passthrough WS batches, then 8 decay batches (4 hard, 4 easy)
    sched = WarmupStableDecay(
        opt, total_iters=12, phase="full", warmup_ratio=0.0, decay_iters=8
    )
    token_bytes = torch.ones(128, dtype=torch.float32)

    cur_loader = DifficultyCurriculumLoader(
        raw_loader,
        model,
        _StubExp(),
        token_bytes,
        sched,
        torch.device("cpu"),
        mode="h2e",
        hard_band=(0.40, 0.80),
        easy_band=(0.10, 0.40),
        split=0.5,
        window=512,
        min_history=64,
        dedup_window=0,
        synchronize_ddp=False,
        log_transitions=False,
    )

    ws_tags, hard_tags, easy_tags = [], [], []
    it = iter(cur_loader)
    for step in range(12):
        x, _y = next(it)
        assert x.shape == (8, 16)
        assert model.training is True
        tags = x[:, 0].float().tolist()
        if step < 4:
            ws_tags.extend(tags)
            assert cur_loader.candidates_seen == 0  # zero overhead during WS
        elif step < 8:
            hard_tags.extend(tags)
        else:
            easy_tags.extend(tags)
        sched.step()

    assert cur_loader.candidates_seen > 0
    assert cur_loader.accepted_seen >= 64
    # Hard phase (p40-p80) must have strictly higher difficulty tags than Easy phase (p10-p40),
    # and Easy phase must drop bottom p00-p10 outliers (< 10) while staying below hard!
    mean_hard = sum(hard_tags) / len(hard_tags)
    mean_easy = sum(easy_tags) / len(easy_tags)
    assert 45.0 <= mean_hard <= 75.0
    assert 15.0 <= mean_easy <= 38.0
    assert mean_hard > mean_easy + 20.0
    assert min(easy_tags) >= 8.0
    assert max(hard_tags) <= 86.0


def test_difficulty_curriculum_loader_dedup_and_train_and_call_integration():
    torch.manual_seed(42)
    # Mix repeated boilerplate chunks (identical 16-token prefix) with unique chunks
    unique_chunks = torch.randint(2, 60, (128, 17), dtype=torch.long)
    dup_chunk = torch.full((1, 17), 5, dtype=torch.long).repeat(32, 1)
    all_chunks = torch.cat([dup_chunk, unique_chunks], dim=0)

    model = _tiny_model(vocab_size=64, hidden_size=32, num_heads=2, num_layers=1, ctx=16)
    opt = build_optimizer(model, lr=1e-3, optimizer_name="adamw", use_cuda=False)
    sched = WarmupStableDecay(
        opt, total_iters=10, phase="decay", decay_iters=4, decay_shape="cosine", min_lr_ratio=0.05
    )
    ds = TensorDataset(all_chunks[:, :-1], all_chunks[:, 1:])
    raw_loader = DataLoader(ds, batch_size=4, drop_last=True)
    token_bytes = torch.ones(64, dtype=torch.float32)

    cur_loader = DifficultyCurriculumLoader(
        raw_loader,
        model,
        _StubExp(),
        token_bytes,
        sched,
        torch.device("cpu"),
        mode="h2e",
        hard_band=(0.30, 0.85),
        easy_band=(0.10, 0.50),
        split=0.5,
        window=256,
        min_history=32,
        dedup_window=1024,
        synchronize_ddp=False,
        log_transitions=False,
    )

    seen_dup_prefixes = 0
    seen_phases = []

    def train_fun(batch):
        nonlocal seen_dup_prefixes
        x, y = batch
        seen_phases.append(cur_loader._active_phase)
        seen_dup_prefixes += int((x == 5).all(dim=1).sum().item())
        loss = model(x, output_ids=y).mean()
        loss.backward()
        return {"loss": loss.item()}

    recipe = tch.recipes.TrainAndCall(
        model,
        train_fun,
        lambda: {},
        cur_loader,
        log_every=100,
        test_every=1000,
        checkpoint=None,
        trackio_project=None,
    )
    opt_cb = tcb.Optimizer(opt, accumulation=1, grad_multiplier=1, clip_grad_norm=1.0)
    recipe.callbacks.add_callbacks(
        [tcb.LRSched(sched, metric=None, step_each_batch=True), opt_cb]
    )
    recipe.run(1)

    assert len(seen_phases) >= 4
    assert seen_phases[0] == "hard"
    assert "easy" in seen_phases
    # Exact duplicate boilerplate chunk can be accepted at most once per epoch!
    assert seen_dup_prefixes <= 1


def test_extend_context_and_abf_rope_checkpoint_roundtrip():
    torch.manual_seed(0)
    model = make_transformer("fim-xxs", vocab_size=64, context_len=16)
    rot0 = model.transformer_blocks[0].sa.rotary
    assert isinstance(rot0, Rotary)
    assert int(model.context_size.item()) == 16
    assert rot0.base == pytest.approx(10000.0)
    assert rot0.cos_cached.shape[0] == 16

    # Extend 4x to ctx=64 with ABF rope_base=50000
    model.extend_context(64, rope_base=50000.0)
    assert int(model.context_size.item()) == 64
    expected_inv = 1.0 / (50000.0 ** (torch.arange(0, rot0.dim, 2).float() / rot0.dim))
    for blk in model.transformer_blocks:
        rot = blk.sa.rotary
        assert rot.base == pytest.approx(50000.0)
        assert rot.cos_cached.shape == (64, rot.dim)
        assert rot.sin_cached.shape == (64, rot.dim)
        torch.testing.assert_close(rot.inv_freq, expected_inv, rtol=1e-6, atol=1e-7)

    x_long = torch.randint(1, 60, (2, 64), dtype=torch.long)
    model.eval()
    with torch.no_grad():
        ref_logits = model(x_long)
    assert torch.isfinite(ref_logits).all()

    # Roundtrip through checkpoint with _orig_mod. prefix (simulating torch.compile save)
    compiled_sd = {f"_orig_mod.{k}": v.clone() for k, v in model.state_dict().items()}
    ckpt = {"model": compiled_sd, "model_type": "fim-xxs"}
    rebuilt = transformer_from_checkpoint(ckpt)
    assert int(rebuilt.context_size.item()) == 64
    rebuilt.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in compiled_sd.items()}, strict=True)
    rebuilt.eval()

    # Post-load hook must rebuild cos_cached/sin_cached from loaded 50k inv_freq (not stale 10k!)
    assert rebuilt.transformer_blocks[0].sa.rotary.base == pytest.approx(50000.0, rel=1e-4)
    with torch.no_grad():
        got_logits = rebuilt(x_long)
    torch.testing.assert_close(got_logits, ref_logits, rtol=1e-5, atol=1e-5)


def test_ws_to_decay_resume_with_context_extension_and_abf():
    torch.manual_seed(11)
    chunks_16 = torch.randint(1, 60, (8, 17), dtype=torch.long)
    chunks_32 = torch.randint(1, 60, (8, 33), dtype=torch.long)

    def make_recipe(phase: str, ctx: int, chunks: torch.Tensor):
        model = _tiny_model(vocab_size=64, hidden_size=32, num_heads=2, num_layers=1, ctx=ctx)
        opt = build_optimizer(model, lr=1e-3, optimizer_name="adamw", use_cuda=False)
        sched = build_scheduler(
            opt, schedule="wsd", total_iters=8, phase=phase, warmup_ratio=0.0, decay_iters=4
        )
        loader = DataLoader(TensorDataset(chunks[:, :-1], chunks[:, 1:]), batch_size=2, drop_last=True)

        def train_fun(batch):
            x, y = batch
            loss = model(x, output_ids=y).mean()
            loss.backward()
            return {"loss": loss.item()}

        recipe = tch.recipes.TrainAndCall(
            model, train_fun, lambda: {}, loader, log_every=100, test_every=1000, checkpoint=None, trackio_project=None
        )
        opt_cb = tcb.Optimizer(opt, accumulation=1, grad_multiplier=1, clip_grad_norm=1.0)
        recipe.callbacks.add_callbacks([tcb.LRSched(sched, metric=None, step_each_batch=True), opt_cb])
        return recipe, model, opt, opt_cb, sched

    # Phase 1: WS at ctx=16 (base=10k)
    r_ws, _m_ws, opt_ws, _cb_ws, _s_ws = make_recipe("ws", ctx=16, chunks=chunks_16)
    r_ws.run(1)
    ws_ckpt = r_ws.state_dict()
    saved_states = len(opt_ws.state)
    assert saved_states > 0

    # Phase 2: Decay at ctx=32 with ABF rope_base=50000
    r_d, m_d, opt_d, cb_d, s_d = make_recipe("decay", ctx=32, chunks=chunks_32)
    restore_training_state(r_d, ws_ckpt, cb_d, s_d, model=m_d, target_ctx=32, rope_base=50000.0)

    assert len(opt_d.state) == saved_states
    assert int(m_d.context_size.item()) == 32
    assert m_d.transformer_blocks[0].sa.rotary.base == pytest.approx(50000.0)
    assert m_d.transformer_blocks[0].sa.rotary.cos_cached.shape[0] == 32
    r_d.run(1)

    # Mid-decay resume WITHOUT --rope-base must preserve base=50000 (not reset to 10k!)
    mid_ckpt = r_d.state_dict()
    r_d2, m_d2, _opt_d2, cb_d2, s_d2 = make_recipe("decay", ctx=32, chunks=chunks_32)
    restore_training_state(r_d2, mid_ckpt, cb_d2, s_d2, model=m_d2, target_ctx=32, rope_base=None)
    assert int(m_d2.context_size.item()) == 32
    assert m_d2.transformer_blocks[0].sa.rotary.base == pytest.approx(50000.0, rel=1e-4)
    assert m_d2.transformer_blocks[0].sa.rotary.cos_cached.shape[0] == 32


def test_num_parameters_without_embeddings_excludes_both_tables():
    model = make_transformer("santa-mini", vocab_size=1024, context_len=32)
    emb_w = model.token_embedding.token_embedding.weight.numel()
    unemb_w = model.token_embedding.unembed.weight.numel()
    unemb_b = (
        model.token_embedding.unembed.bias.numel()
        if model.token_embedding.unembed.bias is not None
        else 0
    )
    assert model.num_parameters() - model.num_parameters_without_embeddings() == emb_w + unemb_w + unemb_b


def test_lr_scale_and_wsd_decay_warmup_safe_floor():
    # 1. WarmupStableDecay decay_warmup_iters ramps 0.05 -> 1.0 then decays to floor
    p = nn.Parameter(torch.zeros(4))
    start_frac, floor_frac = 0.16, 0.05
    min_ratio = floor_frac / start_frac
    opt = torch.optim.SGD([{"params": [p], "lr": 1.0 * start_frac, "momentum": 0.95}])
    sched = WarmupStableDecay(
        opt,
        total_iters=100,
        phase="decay",
        decay_iters=40,
        decay_warmup_iters=10,
        decay_shape="cosine",
        min_lr_ratio=min_ratio,
        mom_start=0.85,
    )
    # Step 0 starts at 0.05 * start_frac (NOT 1.0 * start_frac) with momentum already 0.95
    assert opt.param_groups[0]["lr"] == pytest.approx(0.05 * start_frac, rel=1e-6)
    assert opt.param_groups[0]["momentum"] == pytest.approx(0.95, rel=1e-6)
    for _ in range(10):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(start_frac, rel=1e-6)
    for _ in range(30):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(floor_frac, rel=1e-6)

    # 2. build_optimizer lr_scale scales all groups while keeping ratio + eff_muon_wd invariant
    model = _tiny_model(vocab_size=64, hidden_size=512, num_heads=8, num_layers=1, ctx=16)
    opt_1 = build_optimizer(model, lr=None, lr_scale=1.0, optimizer_name="adamw", use_cuda=False)
    opt_s = build_optimizer(model, lr=None, lr_scale=0.85, optimizer_name="adamw", use_cuda=False)
    for g1, gs in zip(opt_1.param_groups, opt_s.param_groups):
        assert gs["lr"] == pytest.approx(0.85 * g1["lr"], rel=1e-6)

    if torch.cuda.is_available() and hasattr(torch.optim, "Muon"):
        mc = _tiny_model(vocab_size=64, hidden_size=512, num_heads=8, num_layers=1, ctx=16).cuda()
        om = build_optimizer(mc, lr=None, lr_scale=0.85, optimizer_name="muon", use_cuda=True)
        adam_o, muon_o = om.optimizers
        assert adam_o.param_groups[0]["lr"] == pytest.approx(0.85 * default_lr_for_width(512), rel=1e-6)
        assert muon_o.param_groups[0]["lr"] == pytest.approx(0.85 * default_muon_lr_for_width(512), rel=1e-6)
        expected_wd = 0.4 * 0.1 * (default_lr_for_width(512) / default_muon_lr_for_width(512))
        assert muon_o.param_groups[0]["weight_decay"] == pytest.approx(expected_wd, rel=1e-6)


def test_difficulty_curriculum_loader_h2e_bpb_replay_mix():
    import math

    torch.manual_seed(0)
    # _LinearScoreModel outputs nats = 0.05 * x[:, 0]; with token_bytes=1, BPB = 0.05 * tag / ln(2)
    # Tags 12..14 -> BPB ~0.866..1.010 (fluency [0.85, 1.05]); tags 16..18 -> BPB ~1.154..1.298 (replay (1.05, 1.35])
    rows = []
    for rep in range(25):
        for tag in (6, 12, 13, 14, 16, 17, 18, 25):
            seq = torch.full((17,), tag, dtype=torch.long)
            seq[1] = rep + 1
            rows.append(seq)
    chunks = torch.stack(rows, dim=0)
    chunks = chunks[torch.randperm(len(chunks))]

    raw_loader = DataLoader(TensorDataset(chunks[:, :-1], chunks[:, 1:]), batch_size=8, drop_last=True)
    model = _LinearScoreModel()
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    sched = WarmupStableDecay(opt, total_iters=6, phase="decay", decay_iters=6)
    token_bytes = torch.ones(64, dtype=torch.float32)

    cur = DifficultyCurriculumLoader(
        raw_loader,
        model,
        _StubExp(),
        token_bytes,
        sched,
        torch.device("cpu"),
        mode="h2e-bpb",
        hard_band=(1.00, 1.35),
        easy_band=(0.85, 1.05),
        replay_band=(1.05, 1.35),
        replay_frac=0.25,  # exact 2 replay + 6 fluency per batch of 8
        split=0.5,
        dedup_window=0,
        synchronize_ddp=False,
        log_transitions=False,
    )
    it = iter(cur)
    for step in range(6):
        x, _y = next(it)
        bpbs = [float(t) * 0.05 / math.log(2.0) for t in x[:, 0].tolist()]
        if step < 3:
            assert all(1.00 <= b <= 1.35 for b in bpbs)
        else:
            fluency = [b for b in bpbs if 0.85 <= b <= 1.05]
            replay = [b for b in bpbs if 1.05 < b <= 1.35]
            assert len(fluency) == 6
            assert len(replay) == 2
        sched.step()


def test_budget_stop_endswa_atomic_checkpoint_and_bf16_roundtrip(tmp_path):
    torch.manual_seed(3)
    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    vocab = bpe.vocab_size()
    chunks = torch.randint(1, vocab - 1, (24, 17), dtype=torch.long)

    def make_recipe(phase: str, ckpt_dir: Path, budget: int):
        model = make_transformer("santa-mini", vocab_size=vocab, context_len=16)
        opt = build_optimizer(model, lr=1e-3, optimizer_name="adamw", use_cuda=False)
        sched = WarmupStableDecay(
            opt, total_iters=budget, phase=phase, warmup_ratio=0.0, decay_iters=budget
        )
        loader = DataLoader(TensorDataset(chunks[:, :-1], chunks[:, 1:]), batch_size=2, drop_last=True)

        def train_fun(batch):
            x, y = batch
            loss = model(x, output_ids=y).mean()
            loss.backward()
            return {"loss": loss.item()}

        recipe = tch.recipes.TrainAndCall(
            model,
            train_fun,
            lambda: {},
            loader,
            log_every=100,
            test_every=2,
            checkpoint=str(ckpt_dir),
            trackio_project=None,
        )
        install_atomic_checkpoints(recipe)
        opt_cb = tcb.Optimizer(opt, accumulation=1, grad_multiplier=1, clip_grad_norm=1.0)
        endswa = EndSWACallback(model, {budget - 1, budget}, scheduler=sched)
        stopper = BudgetStopCallback(budget, scheduler=sched)
        recipe.callbacks.add_callbacks(
            [tcb.LRSched(sched, metric=None, step_each_batch=True), opt_cb, endswa, stopper]
        )
        return recipe, model, opt_cb, sched, endswa

    # Verify AtomicCheckpoint upgrade + exact budget stop on WS
    ws_dir = tmp_path / "ws"
    r_ws, m_ws, cb_ws, s_ws, swa_ws = make_recipe("ws", ws_dir, budget=4)
    chk_cbs = [
        cb
        for bucket in r_ws.test_loop.callbacks.cbs
        for cb in bucket
        if isinstance(cb, AtomicCheckpoint)
    ]
    assert len(chk_cbs) == 1

    with pytest.raises(_TrainingBudgetReached):
        r_ws.run(10)
    assert s_ws.last_epoch == 4
    assert swa_ws.count == 2
    assert not list(ws_dir.glob("*.tmp"))

    ws_ckpt_path = ws_dir / "ckpt_final.pth"
    atomic_torch_save(r_ws.state_dict(), ws_ckpt_path)
    ws_ckpt = torch.load(ws_ckpt_path, map_location="cpu", weights_only=False)

    # Verify WS -> Decay runs ALL 4 decay microbatches (does NOT stop early on global iters >= 4!)
    dec_dir = tmp_path / "decay"
    r_d, m_d, cb_d, s_d, swa_d = make_recipe("decay", dec_dir, budget=4)
    restore_training_state(r_d, ws_ckpt, cb_d, s_d, model=m_d)
    assert s_d.transitioned_from_ws is True
    assert s_d.last_epoch == 0

    with pytest.raises(_TrainingBudgetReached):
        r_d.run(10)
    assert s_d.last_epoch == 4
    assert swa_d.count == 2

    # Verify save_bf16_snapshot (both raw & averaged endSWA) round-trips via load_checkpoint
    bf_path = dec_dir / "santa_mini_endSWA2_bf16.pt"
    avg_sd = swa_d.averaged_bf16_state_dict()
    assert avg_sd is not None
    save_bf16_snapshot(m_d, "santa-mini", bpe, bf_path, state_dict=avg_sd)
    loaded_model, loaded_bpe, meta = load_checkpoint(bf_path, device="cpu", return_ckpt=True)
    assert meta["model_spec"] == "santa-mini"
    assert loaded_bpe.vocab_size() == bpe.vocab_size()
    assert int(loaded_model.context_size.item()) == 16
    x_probe = torch.randint(1, vocab - 1, (1, 16), dtype=torch.long)
    with torch.no_grad():
        assert torch.isfinite(loaded_model(x_probe)).all()


def test_load_multisource_eval_pt(tmp_path):
    ms_path = tmp_path / "eval_bal.pt"
    payload = {
        "epub_classics": torch.ones((4, 17), dtype=torch.int32),
        "raw_x": torch.ones((4, 17), dtype=torch.int32),
        "raw_fanfic": torch.ones((4, 17), dtype=torch.int32),
        "epub_fantasy": torch.ones((4, 17), dtype=torch.int32),
    }
    torch.save(payload, ms_path)
    loaded = _load_multisource_eval_pt(str(ms_path))
    assert loaded is not None and set(loaded.keys()) == set(payload.keys())

    # Single-tensor .pt or directory should return None (handled by TokenShardSampler / ChunkSampler)
    single_path = tmp_path / "single.pt"
    torch.save(torch.ones((4, 17), dtype=torch.long), single_path)
    assert _load_multisource_eval_pt(str(single_path)) is None
    assert _load_multisource_eval_pt(str(tmp_path)) is None




