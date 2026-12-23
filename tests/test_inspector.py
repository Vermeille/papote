"""End-to-end tests for the Papote Model Inspector backend and Flask REST/SSE API."""

import json
from pathlib import Path

import pytest
import torch

from papote.bpe import BPE
from papote.inspector import (
    dense_routing_matrix,
    discover_checkpoints,
    model_summary,
    stream_generate_rich,
    trace_prompt_xray,
)
from papote.model import Transformer
import papote.server as server


def _make_tiny_santa(bpe: BPE) -> Transformer:
    torch.manual_seed(42)
    m = Transformer(
        num_tokens=bpe.vocab_size(),
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        head_size=8,
        context_size=64,
        unembed_init="xavier",
        dense_residual=True,
        gate_mode="elementwise",
        post_gate="feat64",
        post_gate_mul=True,
        post_gate_act="sigmoid",
        post_gate_norm=False,
    )
    with torch.no_grad():
        for blk in m.transformer_blocks:
            blk.sa.fc.weight.normal_(0, 0.05)
            blk.feed_forward[2].weight.normal_(0, 0.05)
            blk.sa.w_go.normal_(0, 0.1)
    return m.eval()


@pytest.fixture
def inspector_client(tmp_path, monkeypatch):
    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _make_tiny_santa(bpe)

    # Save a compact BF16 checkpoint in tmp_path/generated so discovery & /api/load are tested too
    ckpt_dir = tmp_path / "generated" / "demo_run"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "santa_tiny_endSWA4_bf16.pt"
    torch.save(
        {
            "model_spec": "custom-tiny",
            "cfg": {
                "hidden_size": 32,
                "num_layers": 2,
                "num_heads": 4,
                "head_size": 8,
                "dense_residual": True,
                "gate_mode": "elementwise",
                "post_gate": "feat64",
                "post_gate_mul": True,
                "post_gate_act": "sigmoid",
                "post_gate_norm": False,
            },
            "vocab_size": bpe.vocab_size(),
            "context_size": 64,
            "bpe": bpe.state_dict(),
            "state_dict": {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    monkeypatch.chdir(tmp_path)
    prev_m, prev_b, prev_p, prev_meta = (
        server.STATE.model,
        server.STATE.bpe,
        server.STATE.ckpt_path,
        server.STATE.ckpt_meta,
    )
    server.STATE.set_model(model, bpe, ckpt_path=str(ckpt_path), ckpt_meta={"model_spec": "santa-tiny"})
    try:
        yield server.app.test_client(), model, bpe, ckpt_path
    finally:
        server.STATE.model = prev_m
        server.STATE.bpe = prev_b
        server.STATE.ckpt_path = prev_p
        server.STATE.ckpt_meta = prev_meta
        server.STATE.gates_cache = None
        server.STATE.dense_cache = None
        server.STATE.pairs_cache = None


def test_inspector_tracing_streaming_and_dense_matrix(inspector_client):
    _client, model, bpe, ckpt_path = inspector_client

    summary = model_summary(model, bpe, str(ckpt_path), {"model_spec": "santa-tiny"})
    assert summary["loaded"] is True
    assert summary["num_layers"] == 2
    assert summary["num_heads"] == 4
    assert summary["post_gate"] == "feat64"

    dm = dense_routing_matrix(model)
    assert dm is not None
    assert len(dm["rows"]) == 1 + 2 * 2
    assert len(dm["src_labels"]) == 1 + 2 * 2

    events = list(
        stream_generate_rich(
            model,
            bpe,
            "Bonjour tout le monde",
            max_new_tokens=6,
            temperature=0.8,
            top_p=0.9,
            seed=123,
            prepend_soh=True,
        )
    )
    assert events[0]["type"] == "prompt"
    tok_events = [e for e in events if e["type"] == "token"]
    assert 1 <= len(tok_events) <= 6
    assert len(tok_events[0]["token"]["topk"]) >= 5
    assert events[-1]["type"] == "done"
    assert events[-1]["stats"]["n_tokens"] == len(tok_events)

    tr = trace_prompt_xray(model, bpe, "Bonjour tout le monde", prepend_soh=True)
    assert tr["num_layers"] == 2
    assert tr["num_heads"] == 4
    assert len(tr["attn_weights"]) == 2
    assert len(tr["attn_matrix"]) == 2
    assert len(tr["attn_matrix"][0]) == 4
    assert len(tr["attn_matrix"][0][0]) == tr["seq_len"]
    # Causal lower-triangular check: row r has length r+1 and sums to ~1.0
    for r, row in enumerate(tr["attn_matrix"][0][0]):
        assert len(row) == r + 1
        assert sum(row) == pytest.approx(1.0, abs=1e-2)
    assert len(tr["head_stats"]) == 2 and len(tr["head_stats"][0]) == 4
    assert "role" in tr["head_stats"][0][0] and "long_pct" in tr["head_stats"][0][0]
    assert len(tr["head_out_norms"]) == 2 and len(tr["head_out_norms"][0]) == 4
    assert len(tr["qwen_gates"]) == 2
    assert len(tr["post_gates"]) == 2
    assert len(tr["logit_lens"]) == 1 + 2 * 2
    assert len(tr["next_topk"]) >= 5


def test_server_api_endpoints_end_to_end(inspector_client):
    client, _model, _bpe, ckpt_path = inspector_client

    # 1. HTML & static assets
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "PAPOTE" in r_home.get_data(as_text=True)

    # 2. Status + checkpoint discovery
    r_st = client.get("/api/status")
    assert r_st.status_code == 200
    st = r_st.get_json()
    assert st["model"]["loaded"] is True
    assert any("santa_tiny_endSWA4_bf16.pt" in c["name"] for c in st["checkpoints"])

    # 3. Hot-reload via /api/load
    r_load = client.post("/api/load", json={"path": str(ckpt_path), "device": "cpu"})
    assert r_load.status_code == 200
    assert r_load.get_json()["ok"] is True

    # 4. SSE streaming generation + save
    r_gen = client.post(
        "/api/generate/stream",
        json={
            "prompt": "Bonjour",
            "max_new_tokens": 5,
            "temperature": 0.0,
            "seed": 7,
            "save": True,
        },
    )
    assert r_gen.status_code == 200
    assert "text/event-stream" in r_gen.content_type
    lines = [ln for ln in r_gen.get_data(as_text=True).splitlines() if ln.startswith("data: ")]
    payloads = [json.loads(ln[6:]) for ln in lines]
    assert payloads[0]["type"] == "prompt"
    assert payloads[-1]["type"] == "done"
    assert "saved_file" in payloads[-1]

    # 5. Prompt X-Ray trace
    r_tr = client.post("/api/trace", json={"text": "Bonjour tout le monde"})
    assert r_tr.status_code == 200
    tr = r_tr.get_json()
    assert len(tr["logit_lens"]) == 5
    assert len(tr["qwen_gates"]) == 2

    # 6. Direct Logit Attribution (exact reconstruction)
    r_dla = client.post(
        "/api/mech/dla",
        json={"prompt": "Bonjour tout", "target_good": " le", "target_bad": " la"},
    )
    assert r_dla.status_code == 200
    dla = r_dla.get_json()
    assert dla["recon_err"] < 1e-4
    assert len(dla["sublayers"]) == 5

    # 7. Weight-space gates & dense matrix
    r_g = client.get("/api/mech/gates")
    assert r_g.status_code == 200
    gd = r_g.get_json()
    assert len(gd["gates"]["layers"]) == 2
    assert gd["dense_matrix"] is not None

    # 8. Probes catalog, minimal pairs, open probe, vibe check
    r_cat = client.get("/api/probes/catalog")
    assert r_cat.status_code == 200
    assert len(r_cat.get_json()["minimal_pairs"]) == 40

    r_pairs = client.post("/api/probes/pairs", json={"force": True})
    assert r_pairs.status_code == 200
    assert r_pairs.get_json()["n_tot"] == 40

    r_open = client.post("/api/probes/open", json={"suite": "psychology_depth", "idx": 0, "max_new_tokens": 8})
    assert r_open.status_code == 200
    assert len(r_open.get_json()["items"]) == 1

    r_vibe = client.post("/api/probes/vibe", json={"indices": [0], "max_new_tokens": 10, "include_greedy": True})
    assert r_vibe.status_code == 200
    vd = r_vibe.get_json()
    assert len(vd["scenes"]) == 1
    assert len(vd["greedy"]) == 1

    # 9. Stop endpoint
    r_stop = client.post("/api/generate/stop")
    assert r_stop.status_code == 200
    assert r_stop.get_json()["ok"] is True
