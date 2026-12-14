import torch

from papote.model import make_transformer
from papote.swa import (
    average_checkpoints,
    compute_weights,
    discover_checkpoints,
    main as swa_main,
    zero_first_moments,
)
from papote.train import build_optimizer


def _make_fake_ckpt(model, optimizer=None, *, step=0, saved_fnames=None):
    ckpt = {
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "model_type": "tiny-1M",
        "experiment": "base",
        "bpe": {"vocab": ["a", "b"]},
    }
    if optimizer is not None:
        ckpt["callbacks"] = {
            "state": {"iters": step},
            "callbacks": {
                "FastOptimizerCallback_middle_0": {
                    "opt": optimizer.state_dict(),
                }
            },
        }
    if saved_fnames is not None:
        ckpt["test_loop"] = {
            "callbacks": {
                "callbacks": {
                    "Checkpoint_epilogue_0": {
                        "saved_fnames": list(saved_fnames),
                        "last_best_name": saved_fnames[-1] if saved_fnames else None,
                    }
                }
            }
        }
    return ckpt


def test_discover_checkpoints_numeric_sort_skips_best_and_output(tmp_path):
    for name in ("ckpt_900.pth", "ckpt_1000.pth", "ckpt_500.pth", "ckpt_1000_best.pth"):
        (tmp_path / name).write_bytes(b"stub")
    out = tmp_path / "ckpt_swa.pth"
    out.write_bytes(b"stub")

    found = discover_checkpoints([tmp_path], exclude=out)
    assert [p.name for p in found] == ["ckpt_500.pth", "ckpt_900.pth", "ckpt_1000.pth"]

    last2 = discover_checkpoints([tmp_path], last_n=2, exclude=out)
    assert [p.name for p in last2] == ["ckpt_900.pth", "ckpt_1000.pth"]


def test_compute_weights_uniform_and_ema():
    w_unif = compute_weights(4)
    assert w_unif == [0.25, 0.25, 0.25, 0.25]

    w_ema = compute_weights(3, ema_decay=0.5)
    assert abs(sum(w_ema) - 1.0) < 1e-9
    # Oldest -> newest: 0.25, 0.5, 1.0 normalized by 1.75
    assert abs(w_ema[0] - 0.25 / 1.75) < 1e-9
    assert abs(w_ema[2] - 1.0 / 1.75) < 1e-9


def test_average_checkpoints_v_only_averages_weights_and_zeroes_first_moments(tmp_path):
    m1 = make_transformer("tiny-1M", 32, 16)
    m2 = make_transformer("tiny-1M", 32, 16)
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(1.0)
        for p in m2.parameters():
            p.fill_(3.0)

    opt = build_optimizer(m2, optimizer_name="muon", use_cuda=False)
    x = torch.randint(0, 32, (2, 16))
    y = torch.randint(0, 32, (2, 16))
    loss = m2(x, output_ids=y).mean()
    loss.backward()
    opt.step()

    # Re-pin m2 weights to 3.0 so expected uniform average is exact 2.0
    with torch.no_grad():
        for p in m2.parameters():
            p.fill_(3.0)

    p1 = tmp_path / "ckpt_500.pth"
    p2 = tmp_path / "ckpt_1000.pth"
    torch.save(_make_fake_ckpt(m1, opt, step=500), p1)
    torch.save(
        _make_fake_ckpt(
            m2,
            opt,
            step=1000,
            saved_fnames=[str(p1), str(p2)],
        ),
        p2,
    )

    out_path = tmp_path / "swa_v_only.pth"
    summary = average_checkpoints([p1, p2], out_path, mode="v_only")

    assert summary["num_checkpoints"] == 2
    assert summary["first_moments_zeroed"] > 0
    assert summary["second_moments_preserved"] > 0

    saved = torch.load(out_path, map_location="cpu", weights_only=False)
    for k, v in saved["model"].items():
        if v.is_floating_point() and k in dict(m2.named_parameters()):
            assert torch.allclose(v, torch.full_like(v, 2.0), atol=1e-6)

    # First moments zeroed, second moments preserved non-zero
    opt_sd = saved["callbacks"]["callbacks"]["FastOptimizerCallback_middle_0"]["opt"]
    sub_opts = opt_sd.get("optimizers", [opt_sd])
    found_nonzero_v = False
    for sub in sub_opts:
        for pstate in sub.get("state", {}).values():
            if "exp_avg" in pstate:
                assert torch.equal(pstate["exp_avg"], torch.zeros_like(pstate["exp_avg"]))
            if "momentum_buffer" in pstate:
                assert torch.equal(
                    pstate["momentum_buffer"], torch.zeros_like(pstate["momentum_buffer"])
                )
            if "exp_avg_sq" in pstate and pstate["exp_avg_sq"].abs().sum().item() > 0:
                found_nonzero_v = True
    assert found_nonzero_v

    # Checkpoint.saved_fnames sanitized so resuming won't prune source checkpoints
    ckpt_cb = saved["test_loop"]["callbacks"]["callbacks"]["Checkpoint_epilogue_0"]
    assert ckpt_cb["saved_fnames"] == []
    assert ckpt_cb["last_best_name"] is None


def test_average_checkpoints_weights_only_and_cli(tmp_path):
    m1 = make_transformer("tiny-1M", 32, 16)
    m2 = make_transformer("tiny-1M", 32, 16)
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(2.0)
        for p in m2.parameters():
            p.fill_(6.0)

    # Mix compiled `_orig_mod.` prefix on ckpt 1 with uncompiled keys on ckpt 2
    ck1 = _make_fake_ckpt(m1, step=500)
    ck1["model"] = {f"_orig_mod.{k}": v for k, v in ck1["model"].items()}
    ck2 = _make_fake_ckpt(m2, step=1000)

    torch.save(ck1, tmp_path / "ckpt_500.pth")
    torch.save(ck2, tmp_path / "ckpt_1000.pth")

    out_path = tmp_path / "swa_w.pth"
    rc = swa_main([str(tmp_path), "-o", str(out_path), "--mode", "weights_only"])
    assert rc == 0

    saved = torch.load(out_path, map_location="cpu", weights_only=False)
    assert "callbacks" not in saved
    assert saved["swa_mode"] == "weights_only"
    # Preserves latest checkpoint's key naming (uncompiled here)
    assert not any(k.startswith("_orig_mod.") for k in saved["model"])
    for k, v in saved["model"].items():
        if v.is_floating_point() and k in dict(m2.named_parameters()):
            assert torch.allclose(v, torch.full_like(v, 4.0), atol=1e-6)


def test_zero_first_moments_does_not_mutate_input():
    opt_state = {
        "state": {
            0: {
                "exp_avg": torch.ones(4),
                "exp_avg_sq": torch.full((4,), 2.0),
                "momentum_buffer": torch.full((4,), 3.0),
            }
        }
    }
    cleaned, nz, nv = zero_first_moments(opt_state)
    assert nz == 2
    assert nv == 1
    assert opt_state["state"][0]["exp_avg"].sum().item() == 4.0
    assert cleaned["state"][0]["exp_avg"].sum().item() == 0.0
    assert cleaned["state"][0]["momentum_buffer"].sum().item() == 0.0
    assert cleaned["state"][0]["exp_avg_sq"].sum().item() == 8.0
