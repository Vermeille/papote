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

    # 8. Probes catalog, minimal pairs, chat/turn pairs, open probe, vibe check, dialogue rollout
    r_cat = client.get("/api/probes/catalog")
    assert r_cat.status_code == 200
    cat_d = r_cat.get_json()
    assert len(cat_d["minimal_pairs"]) == 40
    assert len(cat_d["char_pairs"]) == 80
    assert len(cat_d["dialogue_scenes"]) == 8

    r_pairs = client.post("/api/probes/pairs", json={"force": True})
    assert r_pairs.status_code == 200
    assert r_pairs.get_json()["n_tot"] == 40

    r_char = client.post("/api/probes/char", json={"force": True, "n_boot": 200})
    assert r_char.status_code == 200
    cd = r_char.get_json()
    assert cd["n_pairs"] == 80 and cd["n_queries"] == 160
    assert cd["readiness"]["verdict"] in ("PRE_TURN", "SYNTAX_ONLY", "CHAT_READY", "PLOT_COT_READY")
    assert len(cd["by_axis"]) == 8 and len(cd["by_stage"]) == 3

    r_open = client.post("/api/probes/open", json={"suite": "psychology_depth", "idx": 0, "max_new_tokens": 8})
    assert r_open.status_code == 200
    assert len(r_open.get_json()["items"]) == 1

    r_vibe = client.post("/api/probes/vibe", json={"indices": [0], "max_new_tokens": 10, "include_greedy": True})
    assert r_vibe.status_code == 200
    vd = r_vibe.get_json()
    assert len(vd["scenes"]) == 1
    assert len(vd["greedy"]) == 1

    r_dlg = client.post("/api/probes/dialogue", json={"indices": [0], "max_new_tokens": 10})
    assert r_dlg.status_code == 200
    dd = r_dlg.get_json()
    assert len(dd["scenes"]) == 1
    assert "mean_clean_alt_pct" in dd["summary"] and "mean_cast_fidelity_pct" in dd["summary"]

    # 9. Stop endpoint
    r_stop = client.post("/api/generate/stop")
    assert r_stop.status_code == 200
    assert r_stop.get_json()["ok"] is True

    # 10. Low-RAM cpu-bf16 hot-reload keeps weights in bfloat16 and RoPE inv_freq in float32
    import papote.server as srv

    r_bf = client.post("/api/load", json={"path": str(ckpt_path), "device": "cpu-bf16"})
    assert r_bf.status_code == 200
    bf_info = r_bf.get_json()["model"]
    assert bf_info["dtype"] == "bfloat16"
    for blk in srv.STATE.model.transformer_blocks:
        assert blk.sa.qkv.weight.dtype == torch.bfloat16
        assert blk.sa.rotary.inv_freq.dtype == torch.float32
    r_tr_bf = client.post("/api/trace", json={"text": "Bonjour tout le monde"})
    assert r_tr_bf.status_code == 200


def test_server_import_does_not_pull_torchelie():
    import subprocess
    import sys

    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import sys, papote.model, papote.server; print('torchelie' in sys.modules)",
        ],
        text=True,
    ).strip()
    assert out == "False"


def test_safetensors_roundtrip_self_contained_and_pickle_safe(tmp_path):
    from papote.model import (
        load_checkpoint,
        peek_safetensors_metadata,
        save_safetensors,
        validate_checkpoint_file,
    )

    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _make_tiny_santa(bpe)
    st_path = tmp_path / "tiny_santa.safetensors"
    save_safetensors(
        model,
        st_path,
        bpe=bpe,
        model_spec="custom-tiny",
        meta={"stage": "unit_test", "opt_step": 42},
        dtype=torch.bfloat16,
    )

    meta = peek_safetensors_metadata(st_path)
    assert meta["has_bpe"] is True
    assert meta["model_spec"] == "custom-tiny"
    assert meta["context_size"] == 64
    assert meta["dtype"] == "bf16"
    assert meta["params_total"] > 0

    val = validate_checkpoint_file(st_path, allow_pickle=False)
    assert val["valid"] is True and val["format"] == "safetensors"

    # Load from a directory with NO benchmarks/assets/ present (100% self-contained)
    loaded_m, loaded_bpe = load_checkpoint(st_path, device="cpu", dtype=torch.bfloat16, allow_pickle=False)
    assert loaded_bpe.vocab_size() == bpe.vocab_size()
    for blk in loaded_m.transformer_blocks:
        assert blk.sa.qkv.weight.dtype == torch.bfloat16
        assert blk.sa.rotary.inv_freq.dtype == torch.float32

    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        y1 = loaded_m(x).float()
        y2 = model.to(torch.bfloat16)(x).float()
    assert torch.allclose(y1, y2, atol=1e-4)


def test_weights_manager_auth_idle_unload_autowake_and_assets(tmp_path, monkeypatch):
    import io
    import time
    from papote.model import save_safetensors

    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _make_tiny_santa(bpe)
    st_src = tmp_path / "src_tiny.safetensors"
    save_safetensors(model, st_src, bpe=bpe, model_spec="custom-tiny", dtype=torch.bfloat16)

    data_root = tmp_path / "persistent_data"
    monkeypatch.setenv("PAPOTE_DATA_DIR", str(data_root))
    monkeypatch.setenv("PAPOTE_ADMIN_TOKEN", "s3cr3t-token")
    monkeypatch.setenv("PAPOTE_ALLOW_PICKLE", "0")
    monkeypatch.setenv("PAPOTE_DTYPE", "bf16")
    monkeypatch.chdir(tmp_path)

    # Isolate global server state cleanly
    prev = (
        server.STATE.model,
        server.STATE.bpe,
        server.STATE.ckpt_path,
        server.STATE.ckpt_meta,
        server.STATE.standby_ckpt_path,
        server.STATE.idle_timeout_s,
    )
    server.STATE.unload(reason="test_reset", clear_standby=True)
    server.STATE.idle_timeout_s = 600
    client = server.app.test_client()

    try:
        # 1. Zero-data-dependency empty startup works cleanly
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.get_json()["state"] == "empty"

        r_st = client.get("/api/status")
        st = r_st.get_json()
        assert st["auth"]["required"] is True
        assert st["auth"]["unlocked"] is False
        assert st["auth"]["allow_pickle"] is False
        assert st["checkpoints"] == []
        assert st["assets"]["ev512"]["present"] is False

        # 2. Mutating endpoints reject unauthenticated requests
        r_unauth = client.post(
            "/api/weights/upload?filename=tiny.safetensors",
            data=st_src.read_bytes(),
            content_type="application/octet-stream",
        )
        assert r_unauth.status_code == 401
        assert client.post("/api/unload").status_code == 401
        assert client.post("/api/settings/idle", json={"idle_timeout_s": 60}).status_code == 401

        # 3. Invalid login rejected; valid login sets cookie
        assert client.post("/api/auth/login", json={"token": "wrong"}).status_code == 401
        r_login = client.post("/api/auth/login", json={"token": "s3cr3t-token"})
        assert r_login.status_code == 200 and r_login.get_json()["unlocked"] is True

        # 4. Reject pickled/corrupt upload when PAPOTE_ALLOW_PICKLE=0
        r_bad = client.post(
            "/api/weights/upload?filename=evil.pth",
            data=b"not a real checkpoint",
            content_type="application/octet-stream",
        )
        assert r_bad.status_code == 400
        assert "disabled" in r_bad.get_json()["error"].lower()

        r_corrupt = client.post(
            "/api/weights/upload?filename=corrupt.safetensors",
            data=b"corrupt bytes",
            content_type="application/octet-stream",
        )
        assert r_corrupt.status_code == 400

        # 5. Streaming raw-body safetensors upload with autoload=1
        r_up = client.post(
            "/api/weights/upload?filename=tiny_santa.safetensors&autoload=1",
            data=st_src.read_bytes(),
            content_type="application/octet-stream",
        )
        assert r_up.status_code == 200, r_up.get_data(as_text=True)
        up = r_up.get_json()
        assert up["ok"] is True
        assert up["model"]["loaded"] is True
        assert up["model"]["dtype"] == "bfloat16"

        # 6. Manual unload puts model in standby sleeping state, then /api/trace auto-wakes seamlessly!
        r_un = client.post("/api/unload")
        assert r_un.status_code == 200 and r_un.get_json()["unloaded"] is True
        assert server.STATE.model is None
        st_sleep = client.get("/api/status").get_json()
        assert st_sleep["memory"]["state"] == "sleeping"
        assert st_sleep["model"]["standby_ckpt_name"] == "tiny_santa.safetensors"

        r_tr = client.post("/api/trace", json={"text": "Bonjour le monde"})
        assert r_tr.status_code == 200
        assert server.STATE.model is not None

        # 7. Background watchdog auto-unloads after idle timeout
        server.STATE.idle_timeout_s = 1
        server.STATE.last_activity_mono = time.monotonic() - 5.0
        server.STATE.start_watchdog(poll_interval_s=0.05)
        deadline = time.time() + 3.0
        while server.STATE.runtime_status()["state"] == "loaded" and time.time() < deadline:
            time.sleep(0.05)
        assert server.STATE.model is None
        assert server.STATE.runtime_status()["state"] == "sleeping"
        assert server.STATE.last_unload_reason == "idle"
        server.STATE.stop_watchdog()

        # 8. Graceful error when ev512 not uploaded, then works immediately after uploading ev512 asset!
        r_ev_missing = client.post("/api/eval", json={"split": "ev512"})
        assert r_ev_missing.status_code == 400
        assert "eval512_balanced.pt" in r_ev_missing.get_json()["error"]

        ev_buf = io.BytesIO()
        torch.save(
            {
                "epub_classics": torch.randint(1, 50, (2, 16), dtype=torch.long),
                "raw_x": torch.randint(1, 50, (2, 16), dtype=torch.long),
            },
            ev_buf,
        )
        r_aup = client.post(
            "/api/assets/upload?key=ev512",
            data=ev_buf.getvalue(),
            content_type="application/octet-stream",
        )
        assert r_aup.status_code == 200, r_aup.get_data(as_text=True)
        assert r_aup.get_json()["assets"]["ev512"]["present"] is True

        r_ev_ok = client.post("/api/eval", json={"split": "ev512"})
        assert r_ev_ok.status_code == 200
        assert "clean3" in r_ev_ok.get_json()

        # 9. Rename + Delete managed checkpoint (also unloads cleanly!)
        r_ren = client.post(
            "/api/weights/rename",
            json={"old_name": "tiny_santa.safetensors", "new_name": "tiny_renamed"},
        )
        assert r_ren.status_code == 200
        assert r_ren.get_json()["new_name"] == "tiny_renamed.safetensors"

        r_del = client.delete("/api/weights/tiny_renamed.safetensors")
        assert r_del.status_code == 200
        assert server.STATE.model is None
        assert client.get("/api/status").get_json()["checkpoints"] == []

        # 10. Delete managed asset & logout
        assert client.delete("/api/assets/ev512").status_code == 200
        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/status").get_json()["auth"]["unlocked"] is False

        # 11. Bearer header auth still works even when logged out of browser cookie
        r_bearer = client.post(
            "/api/settings/idle",
            json={"idle_timeout_s": 300},
            headers={"Authorization": "Bearer s3cr3t-token"},
        )
        assert r_bearer.status_code == 200 and r_bearer.get_json()["idle_timeout_s"] == 300
    finally:
        server.STATE.stop_watchdog()
        server.STATE.unload(reason="test_cleanup", clear_standby=True)
        (
            server.STATE.model,
            server.STATE.bpe,
            server.STATE.ckpt_path,
            server.STATE.ckpt_meta,
            server.STATE.standby_ckpt_path,
            server.STATE.idle_timeout_s,
        ) = prev
        server.STATE._refresh_snapshot_locked()


def test_complete_interface_raw_chat_and_thinking_end_to_end(inspector_client):
    import threading
    from papote.chatml import ETX_TOKEN, STX_TOKEN, get_chatml_token_ids
    from papote.inspector import stream_chat_complete, stream_complete_raw

    client, model, bpe, _ckpt_path = inspector_client

    # 1. Main UI renders Tab 1 "Complete & Chat" active by default
    html_body = client.get("/").get_data(as_text=True)
    assert 'data-tab="complete"' in html_body
    assert 'id="tab-complete" class="tab-panel active"' in html_body
    assert 'id="btn-play-think"' in html_body

    # 2. Catalog exposes chat system presets and starters
    cat = client.get("/api/probes/catalog").get_json()
    assert len(cat["chat_system_presets"]) >= 4
    assert len(cat["chat_starters"]) >= 3

    # 3. Capability detection reflects chatml / supports_think metadata
    base_sum = model_summary(model, bpe, "santa_base.pt", {"model_spec": "santa-tiny"})
    assert base_sum["has_chatml_tokens"] is True
    assert base_sum["supports_chat"] is False
    assert base_sum["supports_think"] is False

    post_sum = model_summary(
        model,
        bpe,
        "santa-L8-d1024-v3-1.97Btoks-post.pt",
        {"model_spec": "santa-l-wide", "chatml": True, "supports_think": True, "stage": "post"},
    )
    assert post_sum["supports_chat"] is True
    assert post_sum["supports_think"] is True

    # 4. Raw completion via /api/complete/stream (thinking=False and thinking=True)
    def _parse_sse(resp):
        lines = [ln for ln in resp.get_data(as_text=True).splitlines() if ln.startswith("data: ")]
        return [json.loads(ln[6:]) for ln in lines]

    r_raw = client.post(
        "/api/complete/stream",
        json={
            "mode": "raw",
            "prompt": "Bonjour",
            "thinking": False,
            "max_new_tokens": 6,
            "temperature": 0.0,
            "seed": 11,
            "save": True,
        },
    )
    assert r_raw.status_code == 200
    evs_raw = _parse_sse(r_raw)
    assert evs_raw[0]["type"] == "start" and evs_raw[0]["mode"] == "raw"
    assert evs_raw[-1]["type"] == "done" and "saved_file" in evs_raw[-1]
    assert evs_raw[-1]["full_text"].startswith("Bonjour")

    r_raw_th = client.post(
        "/api/complete/stream",
        json={
            "mode": "raw",
            "prompt": "Bonjour",
            "thinking": True,
            "max_thought_tokens": 4,
            "max_new_tokens": 5,
            "temperature": 0.7,
            "seed": 13,
        },
    )
    assert r_raw_th.status_code == 200
    evs_raw_th = _parse_sse(r_raw_th)
    phases = [e["phase"] for e in evs_raw_th if e["type"] == "phase"]
    assert phases == ["thought", "text"]
    assert any(e["type"] == "phase_done" and e["phase"] == "thought" for e in evs_raw_th)
    assert evs_raw_th[-1]["type"] == "done"
    assert STX_TOKEN in evs_raw_th[-1]["wire_prompt"] and "thought\n" in evs_raw_th[-1]["wire_prompt"]

    # 5. Chat mode via /api/complete/stream and /api/chat/stream (thinking=False & thinking=True)
    chat_msgs = [
        {"role": "system", "content": "Un café à Paris."},
        {"role": "user", "content": "Salut !"},
    ]
    r_chat = client.post(
        "/api/chat/stream",
        json={
            "messages": chat_msgs,
            "thinking": False,
            "max_new_tokens": 5,
            "temperature": 0.7,
            "seed": 17,
        },
    )
    assert r_chat.status_code == 200
    evs_chat = _parse_sse(r_chat)
    assert evs_chat[0]["type"] == "start" and evs_chat[0]["mode"] == "chat"
    assert evs_chat[-1]["type"] == "done"
    assert f"{STX_TOKEN}system\nUn café à Paris.{ETX_TOKEN}\n" in evs_chat[-1]["wire_prompt"]

    r_chat_th = client.post(
        "/api/complete/stream",
        json={
            "mode": "chat",
            "messages": chat_msgs + [
                {"role": "assistant", "thought": "Je dois répondre poliment.", "content": "Bonsoir !"},
                {"role": "user", "content": "Tu vas bien ?"},
            ],
            "thinking": True,
            "keep_thoughts": True,
            "max_thought_tokens": 5,
            "max_new_tokens": 6,
            "temperature": 0.7,
            "repeat_penalty": 1.08,
            "seed": 19,
            "save": True,
        },
    )
    assert r_chat_th.status_code == 200
    evs_cth = _parse_sse(r_chat_th)
    assert [e["phase"] for e in evs_cth if e["type"] == "phase"] == ["thought", "text"]
    assert evs_cth[-1]["type"] == "done" and "saved_file" in evs_cth[-1]
    assert f"{STX_TOKEN}thought\nJe dois répondre poliment.{ETX_TOKEN}\n" in evs_cth[-1]["wire_prompt"]

    # 6. Stop-event cancellation during thinking skips reply phase cleanly
    stop_ev = threading.Event()
    stop_ev.set()
    stopped_evs = list(
        stream_chat_complete(
            model,
            bpe,
            chat_msgs,
            thinking=True,
            max_thought_tokens=8,
            max_new_tokens=8,
            stop_event=stop_ev,
        )
    )
    assert [e["phase"] for e in stopped_evs if e["type"] == "phase"] == ["thought"]
    assert stopped_evs[-1]["type"] == "done" and stopped_evs[-1]["stopped_reason"] == "stopped"

    # 7. Forced <|ETX|> stops cleanly in both thought & assistant phases even with repeat_penalty > 1
    tids = get_chatml_token_ids(bpe)
    orig_bias = model.token_embedding.unembed.bias.detach().clone()
    try:
        with torch.no_grad():
            model.token_embedding.unembed.bias.fill_(-10.0)
            model.token_embedding.unembed.bias[tids["etx"]] = 20.0
        etx_evs = list(
            stream_chat_complete(
                model,
                bpe,
                chat_msgs,
                thinking=True,
                max_thought_tokens=8,
                max_new_tokens=8,
                temperature=0.0,
                repeat_penalty=1.30,
            )
        )
        th_done = next(e for e in etx_evs if e["type"] == "phase_done")
        assert th_done["stopped_reason"] == "etx" and th_done["n_tokens"] == 0
        assert etx_evs[-1]["stopped_etx"] is True and etx_evs[-1]["stats"]["n_tokens"] == 0
    finally:
        with torch.no_grad():
            model.token_embedding.unembed.bias.copy_(orig_bias)

    # 8. Raw stop_sequences truncates cleanly without leaking the stop sequence
    first_evs = list(
        stream_complete_raw(
            model, bpe, "Bonjour", thinking=False, max_new_tokens=6, temperature=0.0, seed=5
        )
    )
    gen_sample = first_evs[-1]["text"]
    if len(gen_sample) >= 2:
        stop_s = gen_sample[1:2]
        trunc_evs = list(
            stream_complete_raw(
                model,
                bpe,
                "Bonjour",
                thinking=False,
                max_new_tokens=6,
                temperature=0.0,
                seed=5,
                stop_sequences=[stop_s],
            )
        )
        assert trunc_evs[-1]["stopped_reason"] == "stop_sequence"
        assert stop_s not in trunc_evs[-1]["text"]
        streamed_concat = "".join(e["text"] for e in trunc_evs if e["type"] == "delta")
        assert streamed_concat == trunc_evs[-1]["text"]


def test_safetensors_preserves_chat_and_think_metadata(tmp_path):
    from papote.model import convert_checkpoint_to_safetensors, load_checkpoint, peek_safetensors_metadata

    bpe = BPE.load(str(Path(__file__).with_name("bpe.json")))
    model = _make_tiny_santa(bpe)
    pt_path = tmp_path / "tiny_post.pt"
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
            "chatml": True,
            "supports_think": True,
            "stage": "post",
            "state_dict": {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()},
        },
        pt_path,
    )
    st_path = tmp_path / "tiny_post.safetensors"
    peek = convert_checkpoint_to_safetensors(pt_path, st_path, dtype=torch.bfloat16)
    assert peek["chatml"] is True
    assert peek["supports_think"] is True
    assert peek["stage"] == "post"

    peek2 = peek_safetensors_metadata(st_path)
    assert peek2["chatml"] is True and peek2["supports_think"] is True

    _m, _b, ck = load_checkpoint(st_path, device="cpu", dtype=torch.bfloat16, return_ckpt=True, allow_pickle=False)
    assert ck["chatml"] is True and ck["supports_think"] is True
