"""Unit tests for canonical papote.eval, papote.probe (Soul Probes v2), and papote.mech."""

from pathlib import Path

import numpy as np
import pytest
import torch

from papote.bpe import BPE
from papote.eval import (
    DEFAULT_BPE,
    DEFAULT_REFS,
    difficulty_band_breakdown,
    eval_papote_calibration,
    load_reference_scores,
    paired_bootstrap_mbpb,
)
from papote.mech import (
    analyze_dla,
    analyze_gates,
    analyze_norms_and_positions,
    analyze_rope_phantom,
)
from papote.model import Transformer
from papote.probe import (
    CHAR_AXES_ORDER,
    CHAR_PAIRS,
    CHAR_STAGES,
    DIALOGUE_SCENES,
    MINIMAL_PAIRS,
    PROBE_SUITES,
    VIBE_PROMPTS,
    DialogueScene,
    analyze_dialogue_rollout,
    assess_chat_readiness,
    audit_prompts,
    format_char_pairs_line,
    paired_bootstrap_delta,
    run_char_pairs,
    run_dialogue_rollouts,
    run_minimal_pairs,
    run_vibe_check,
    text_metrics,
)


def _tiny_santa(vocab_size: int, *, dense_residual: bool = True, post_gate: str = "feat64") -> Transformer:
    torch.manual_seed(17)
    m = Transformer(
        num_tokens=vocab_size,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        head_size=8,
        context_size=64,
        unembed_init="xavier",
        dense_residual=dense_residual,
        gate_mode="elementwise",
        post_gate=post_gate,
        post_gate_mul=True,
        post_gate_act="sigmoid",
        post_gate_norm=False,
    )
    with torch.no_grad():
        for blk in m.transformer_blocks:
            blk.sa.fc.weight.normal_(0, 0.05)
            blk.feed_forward[2].weight.normal_(0, 0.05)
            if blk.sa.w_go is not None:
                blk.sa.w_go.normal_(0, 0.1)
    return m.eval()


def test_reference_scores_and_eval_calibration_and_bootstrap():
    refs = load_reference_scores(DEFAULT_REFS)
    assert len(refs) >= 6
    names = [r["name"] for r in refs]
    assert any("santa-m-wide" in n for n in names)
    assert any("Qwen3.5" in n for n in names)

    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _tiny_santa(len(bpe.vocab))
    torch.manual_seed(0)
    ev = {
        "epub_classics": torch.randint(1, len(bpe.vocab), (4, 17)),
        "epub_fantasy": torch.randint(1, len(bpe.vocab), (4, 17)),
        "raw_fanfic": torch.randint(1, len(bpe.vocab), (4, 17)),
        "raw_x": torch.randint(1, len(bpe.vocab), (4, 17)),
    }
    res_a = eval_papote_calibration(model, ev, bpe, torch.device("cpu"), batch_size=4, temps=(0.9, 1.0, 1.1))
    assert res_a["clean3"]["bpb"] > 0
    assert res_a["unique2"]["bpb"] > 0
    assert res_a["all4"]["bpb"] > 0
    assert set(res_a["per_src"].keys()) == set(ev.keys())
    assert len(res_a["chunk_nats"]) == 16

    # Paired bootstrap against itself must be exact 0.0
    pt, lo, hi = paired_bootstrap_mbpb(
        res_a["chunk_nats"], res_a["chunk_nats"], res_a["chunk_bytes"], np.arange(16), n_boot=200
    )
    assert pt == pytest.approx(0.0, abs=1e-9)
    assert lo == pytest.approx(0.0, abs=1e-9)
    assert hi == pytest.approx(0.0, abs=1e-9)

    bands = difficulty_band_breakdown({"a": res_a, "b": res_a}, "a")
    assert len(bands) >= 1


def test_probe_v2_audit_lexicon_and_minimal_pairs():
    assert len(MINIMAL_PAIRS) == 40
    assert sum(len(v) for v in PROBE_SUITES.values()) == 60
    assert len(VIBE_PROMPTS) == 8

    # Audit against real canonical 16k BPE when present (zero OOD em-dashes or trailing spaces)
    bpe_canon = BPE.load(str(DEFAULT_BPE)) if DEFAULT_BPE.is_file() else None
    audit_prompts(bpe_canon)

    # Verify corrected len>=4 French non-word metric ignores 1..3-letter words like 'les', 'pas', 'une'
    lex = {"bonjour", "monde", "maison"}
    tm = text_metrics("les pas une bonjour monde zzzzz", [1, 2, 3, 4, 5, 6], lex)
    assert tm["nw4_pct"] == pytest.approx(33.33, abs=0.1)

    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _tiny_santa(len(bpe.vocab))
    mp = run_minimal_pairs(model, bpe, torch.device("cpu"), is_hf=False)
    assert mp["n_tot"] == 40
    assert mp["soul_n_tot"] == 24
    assert 0.0 <= mp["overall_acc_pct"] <= 100.0

    vsum, vtxt = run_vibe_check(
        model, bpe, torch.device("cpu"), is_hf=False, max_new_tokens=6, greedy_tokens=6, lexicon=lex
    )
    assert "mean_rep4_pct" in vsum and "greedy_mean_rep4_pct" in vsum
    assert "GREEDY" in vtxt


def test_probe_v2_char_turn_tracking_and_dialogue_rollouts():
    assert len(CHAR_PAIRS) == 80
    assert len(DIALOGUE_SCENES) == 8
    stage_axes = [ax for axes in CHAR_STAGES.values() for ax in axes]
    assert set(stage_axes) == set(CHAR_AXES_ORDER) and len(stage_axes) == len(CHAR_AXES_ORDER)
    assert sum(1 for p in CHAR_PAIRS if p.same_gender) >= 65

    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _tiny_santa(len(bpe.vocab))
    cp = run_char_pairs(model, bpe, torch.device("cpu"), is_hf=False, n_boot=200)
    assert cp["n_pairs"] == 80 and cp["n_queries"] == 160
    assert set(cp["by_axis"].keys()) == set(CHAR_AXES_ORDER)
    assert set(cp["by_stage"].keys()) == set(CHAR_STAGES.keys())
    assert cp["readiness"]["verdict"] in ("PRE_TURN", "SYNTAX_ONLY", "CHAT_READY", "PLOT_COT_READY")
    assert "[CHAR ]" in format_char_pairs_line("tiny", cp)

    d, lo, hi = paired_bootstrap_delta(cp["pair_margin_vec"], cp["pair_margin_vec"], n_boot=200)
    assert d == pytest.approx(0.0, abs=1e-9)
    assert lo == pytest.approx(0.0, abs=1e-9)
    assert hi == pytest.approx(0.0, abs=1e-9)

    def _fake(s1, s2, s3, per_ax):
        return {
            "by_stage": {
                "stage1_turn": {"strict_pair_pct": s1[0], "track_margin": s1[1]},
                "stage2_binding": {"strict_pair_pct": s2[0], "track_margin": s2[1]},
                "stage3_perspective": {"strict_pair_pct": s3[0], "track_margin": s3[1]},
            },
            "by_axis": {ax: {"strict_pair_pct": per_ax[ax]} for ax in CHAR_AXES_ORDER},
        }

    assert assess_chat_readiness(_fake((90.0, 2.5), (83.0, 1.9), (77.0, 1.5), {ax: 80.0 for ax in CHAR_AXES_ORDER}))["verdict"] == "PLOT_COT_READY"
    assert assess_chat_readiness(
        _fake((80.0, 1.8), (70.0, 1.1), (40.0, 0.3), {
            "turn_mechanics": 80.0, "attr_binding": 70.0, "role_agency": 70.0,
            "script_dialogue": 70.0, "prose_attribution": 70.0,
            "turn_parity": 40.0, "deixis_flip": 40.0, "epistemic_split": 40.0,
        })
    )["verdict"] == "CHAT_READY"
    assert assess_chat_readiness(_fake((60.0, 1.1), (10.0, 0.05), (10.0, 0.05), {ax: 60.0 if ax == "turn_mechanics" else 10.0 for ax in CHAR_AXES_ORDER}))["verdict"] == "SYNTAX_ONLY"
    assert assess_chat_readiness(_fake((20.0, 0.1), (5.0, -0.05), (5.0, -0.05), {ax: 10.0 for ax in CHAR_AXES_ORDER}))["verdict"] == "PRE_TURN"

    scene = DialogueScene(tag="t", char_a="Claire", char_b="Julien", prompt="Claire : Bonjour.\nJulien : Salut.\nClaire :")
    m_clean = analyze_dialogue_rollout(
        scene,
        " Tu es venu finalement, Julien.\nJulien : Bien sûr, Claire.\nClaire : Merci.\nJulien : Partons.",
        list(range(20)),
        lexicon={"bonjour", "merci"},
    )
    assert m_clean["n_gen_turns"] == 3 and m_clean["clean_alt_pct"] == 100.0
    assert m_clean["vocative_self"] == 0 and m_clean["vocative_other"] == 2

    m_broken = analyze_dialogue_rollout(
        scene,
        " Écoute-moi bien, Claire !\nClaire : Je parle seule.\nBob : Qui suis-je ?\nJulien : Enfin.",
        list(range(20)),
        lexicon=None,
    )
    assert m_broken["clean_alt_pct"] == 0.0 and m_broken["vocative_self"] == 1

    dsum, dtxt = run_dialogue_rollouts(model, bpe, torch.device("cpu"), is_hf=False, max_new_tokens=10, lexicon=set())
    assert dsum["n_scenes"] == 8 and "reunion_cafe" in dtxt


@pytest.mark.parametrize("dense_residual", [True, False])
def test_mech_suite_gates_rope_norms_and_exact_dla(dense_residual):
    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _tiny_santa(len(bpe.vocab), dense_residual=dense_residual)
    device = torch.device("cpu")

    gates = analyze_gates(model)
    assert gates["num_layers"] == 2
    assert len(gates["layers"]) == 2
    assert "qwen_gate" in gates["layers"][0]
    assert "post_gate" in gates["layers"][0]
    assert (gates["dense_routing"] is not None) == dense_residual

    torch.manual_seed(5)
    chunks = torch.randint(1, len(bpe.vocab), (4, 17))
    rope = analyze_rope_phantom(model, chunks, bpe, device, max_chunks=4, batch_size=2)
    assert len(rope["layers"]) == 2
    assert all(0.0 <= row["rot_pct"] <= 100.0 for row in rope["layers"])
    assert len(rope["octaves"]) >= 1

    norms = analyze_norms_and_positions(model, chunks, bpe, device, max_chunks=4, batch_size=2)
    assert norms["mean_h_norm"] > 0
    assert len(norms["layers"]) == 2
    assert len(norms["positional_bpb"]) >= 1

    dla = analyze_dla(model, bpe, "Bonjour tout le monde", " le", " la", device=device)
    assert dla["recon_err"] < 1e-4
    assert len(dla["sublayers"]) == 1 + 2 * 2
    assert len(dla["top_boosters"]) == 5
    # Verify exact additivity: sum of sublayer DLA + bias == total_logit_metric
    sub_sum = sum(row["dla"] for row in dla["sublayers"]) + dla["bias_contrib"]
    assert sub_sum == pytest.approx(dla["total_logit_metric"], abs=1e-2)
