"""Papote Model Inspector web server (Flask + SSE streaming + legacy SocketIO).

Launch with a specific checkpoint or let it auto-discover the best local checkpoint:

  uv run python -m papote.server generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt
  uv run python -m papote.server --port 5000 --device cuda
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import html
import json
import os
from pathlib import Path
import threading
import time
from typing import Optional

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from flask_socketio import SocketIO
import torch

from papote.bpe import BPE
from papote.eval import load_reference_scores
from papote.inspector import (
    dense_routing_matrix,
    discover_checkpoints,
    model_summary,
    probes_catalog,
    run_eval_split,
    run_mech_on_eval,
    run_single_open_probe,
    run_vibe_subset,
    stream_generate_rich,
    trace_prompt_xray,
)
from papote.mech import analyze_dla, analyze_gates
from papote.model import Transformer, load_checkpoint, transformer_from_checkpoint
from papote.probe import run_minimal_pairs
import papote.sampler as S
from papote.train import LogCtxLoss  # noqa: F401 (needed for legacy .pth unpickling)
from papote.utils import OptionsBase

app = Flask(__name__, template_folder="templates", static_folder="static")
socketio = SocketIO(app, logger=False, engineio_logger=False)


# ---------------------------------------------------------------------------
# Legacy Printer / Options / build_sampler (preserved for backwards compat)
# ---------------------------------------------------------------------------


class Printer:
    colors = [
        "DarkRed",
        "Crimson",
        "OrangeRed",
        "Coral",
        "LimeGreen",
        "DarkGreen",
    ]

    def __init__(self, send, bpe, separator="", print_prompt=True):
        self.bpe = bpe
        self.separator = separator
        self.print_prompt = print_prompt
        self.send = send
        self.num_sent = 0

    def __call__(self, prompt, next_token, prob, logit):
        if next_token is None:
            if self.print_prompt:
                self.send("<b>" + self.bpe.decode_text(prompt, self.separator) + "</b>")
            self.num_sent += len(prompt)
            return
        color = self.colors[int(min(float(prob), 0.99) * len(self.colors))]
        self.send(
            '<span style="color: '
            + color
            + '">'
            + self.bpe.decode_text([int(next_token)])
            + "</span>"
        )
        socketio.sleep(0.01)
        self.num_sent += 1


class Options(OptionsBase):
    sep: Optional[str] = ""
    temperature: float = 0.9
    top_k: int = 30
    top_p: float = 0.95
    typical_p: Optional[float] = None
    cfg: Optional[float] = 3
    repeat_penalty: float = 1
    repeat_window: int = 16
    length: int

    def __init__(self, length):
        super().__init__()
        self.length = length


def build_sampler(model, bpe, send, **kwargs):
    sep = kwargs.pop("sep", "")
    sampler = S.default_sampler(model, bpe, **kwargs)
    sampler.event_handler = Printer(send, bpe, sep)
    return sampler


# ---------------------------------------------------------------------------
# Inspector Server State (thread-safe hot checkpoint switching & caching)
# ---------------------------------------------------------------------------


class InspectorState:
    def __init__(self):
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.model: Transformer | None = None
        self.bpe: BPE | None = None
        self.ckpt_path: str | None = None
        self.ckpt_meta: dict | None = None
        self.gates_cache: dict | None = None
        self.dense_cache: dict | None = None
        self.pairs_cache: dict | None = None

    def set_model(
        self,
        new_model: Transformer,
        new_bpe: BPE,
        ckpt_path: str | None = None,
        ckpt_meta: dict | None = None,
    ):
        global model, bpe
        with self.lock:
            self.stop_event.set()
            old_model = self.model
            self.model = new_model
            self.bpe = new_bpe
            self.ckpt_path = ckpt_path
            self.ckpt_meta = ckpt_meta
            self.gates_cache = None
            self.dense_cache = None
            self.pairs_cache = None
            model = new_model
            bpe = new_bpe
            del old_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load_from_path(self, path: str, device_str: str = "auto", bpe_path: str | None = None) -> dict:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        if device_str == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device_str)
        # Release old model first so we don't double-allocate VRAM on an 8 GiB GPU
        with self.lock:
            self.stop_event.set()
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            loaded_m, loaded_bpe, ck = load_checkpoint(
                str(p), bpe_path=bpe_path, device=dev, return_ckpt=True
            )
            meta = {
                k: ck[k]
                for k in ("model_spec", "model_type", "opt_step", "tokens", "stage")
                if isinstance(ck, dict) and k in ck
            }
            self.set_model(loaded_m, loaded_bpe, ckpt_path=str(path), ckpt_meta=meta)
            return self.summary()

    def summary(self) -> dict:
        return model_summary(self.model, self.bpe, self.ckpt_path, self.ckpt_meta)


STATE = InspectorState()
model: Transformer | None = None
bpe: BPE | None = None

thread = None
thread_lock = threading.Lock()
current_story = ""


def _list_saved_generations() -> list[str]:
    if not os.path.isdir("generated"):
        return []
    return sorted(
        (
            f
            for f in os.listdir("generated")
            if os.path.isfile(os.path.join("generated", f))
        ),
        reverse=True,
    )


def _require_model():
    if STATE.model is None or STATE.bpe is None:
        return None, None, (jsonify({"error": "No checkpoint loaded. Select a checkpoint in the top bar."}), 400)
    return STATE.model, STATE.bpe, None


# ---------------------------------------------------------------------------
# Legacy SocketIO Handlers (preserved)
# ---------------------------------------------------------------------------


def start_background_thread(req):
    global thread
    global current_story
    m, tok = STATE.model, STATE.bpe
    if m is None or tok is None:
        socketio.emit("end", None)
        thread = None
        return
    opts = Options(int(m.context_size.item()))
    prompt = req["prompt"]
    opts.cfg = float(req.get("cfg", opts.cfg))

    def ontoken(token):
        global current_story
        socketio.emit("token_generated", token)
        current_story += token

    sampler = build_sampler(m, tok, ontoken, **vars(opts))
    current_story = ""
    socketio.emit("start", None)
    use_cuda = next(m.parameters()).is_cuda
    cast = torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()
    with STATE.lock, torch.inference_mode(), cast:
        sampler.sample(prompt)
    socketio.emit("token_generated", " EOF")
    socketio.emit("end", None)
    os.makedirs("generated", exist_ok=True)
    filename = str(int(time.time())) + "".join(c for c in prompt if c.isalnum() or c in " _-")[:64]
    with open(f"generated/{filename}.txt", "w", encoding="utf-8") as f:
        f.write(current_story)
    thread = None


@socketio.on("connect")
def test_connect():
    if thread is None:
        socketio.emit("end", None)
    else:
        socketio.emit("start", None)
    socketio.emit("token_generated", current_story)


@socketio.on("request")
def start(prompt):
    global thread
    with thread_lock:
        if thread is None:
            thread = socketio.start_background_task(target=start_background_thread, req=prompt)


# ---------------------------------------------------------------------------
# Pages & Saved Generations
# ---------------------------------------------------------------------------


@app.route("/generated/<path:filename>")
def generated(filename):
    # Prevent directory traversal; serve flat files from generated/
    safe_name = os.path.basename(filename)
    target = Path("generated") / safe_name
    if not target.is_file():
        return ("Not found", 404)
    text = target.read_text(encoding="utf-8", errors="replace")
    if request.args.get("raw") == "1":
        return Response(text, mimetype="text/plain; charset=utf-8")
    body = html.escape(text).replace("\n", "<br/>")
    return f'<!doctype html><html lang="fr"><body style="font-family:system-ui;max-width:860px;margin:2rem auto;line-height:1.6">{body}</body></html>'


@app.route("/")
def index():
    return render_template("inspector.html", saved_files=_list_saved_generations())


# ---------------------------------------------------------------------------
# Inspector REST + SSE API
# ---------------------------------------------------------------------------


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(
        {
            "model": STATE.summary(),
            "checkpoints": discover_checkpoints("."),
            "saved_files": _list_saved_generations(),
            "references": load_reference_scores(),
            "cuda_available": torch.cuda.is_available(),
        }
    )


@app.route("/api/load", methods=["POST"])
def api_load():
    data = request.get_json(silent=True) or {}
    path = (data.get("path") or "").strip()
    device_str = (data.get("device") or "auto").strip()
    bpe_path = data.get("bpe_path") or None
    if not path:
        return jsonify({"error": "Missing checkpoint 'path'."}), 400
    try:
        info = STATE.load_from_path(path, device_str=device_str, bpe_path=bpe_path)
        return jsonify({"ok": True, "model": info})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/generate/stop", methods=["POST"])
def api_generate_stop():
    STATE.stop_event.set()
    return jsonify({"ok": True})


@app.route("/api/generate/stream", methods=["POST"])
def api_generate_stream():
    m, tok, err = _require_model()
    if err is not None:
        return err

    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", ""))
    max_new_tokens = max(1, min(1024, int(data.get("max_new_tokens", 160))))
    temperature = max(0.0, min(3.0, float(data.get("temperature", 0.80))))
    top_p = max(0.01, min(1.0, float(data.get("top_p", 0.92))))
    top_k = max(0, min(16384, int(data.get("top_k", 50))))
    typical_raw = data.get("typical_p")
    typical_p = float(typical_raw) if typical_raw not in (None, "", 0, "0", 1, "1") else None
    repeat_penalty = max(1.0, min(2.5, float(data.get("repeat_penalty", 1.0))))
    repeat_window = max(1, min(512, int(data.get("repeat_window", 32))))
    cfg = max(0.0, min(10.0, float(data.get("cfg", 1.0))))
    seed_raw = data.get("seed")
    seed = int(seed_raw) if seed_raw not in (None, "") else None
    prepend_soh = bool(data.get("prepend_soh", True))
    save_story = bool(data.get("save", False))

    STATE.stop_event.clear()

    def event_stream():
        full_text_saved = None
        try:
            with STATE.lock:
                for ev in stream_generate_rich(
                    m,
                    tok,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    typical_p=typical_p,
                    repeat_penalty=repeat_penalty,
                    repeat_window=repeat_window,
                    cfg=cfg,
                    seed=seed,
                    prepend_soh=prepend_soh,
                    stop_event=STATE.stop_event,
                ):
                    if ev.get("type") == "done" and save_story:
                        full_text_saved = ev.get("full_text", "")
                        os.makedirs("generated", exist_ok=True)
                        slug = "".join(c for c in prompt[:48] if c.isalnum() or c in " _-").strip().replace(" ", "_")
                        fname = f"{int(time.time())}_{slug or 'sample'}.txt"
                        (Path("generated") / fname).write_text(full_text_saved, encoding="utf-8")
                        ev["saved_file"] = fname
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/trace", methods=["POST"])
def api_trace():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", ""))
    if not text:
        return jsonify({"error": "Empty prompt text."}), 400
    q_pos = data.get("query_pos")
    query_pos = int(q_pos) if q_pos not in (None, "") else None
    prepend_soh = bool(data.get("prepend_soh", True))
    with STATE.lock:
        res = trace_prompt_xray(m, tok, text, query_pos=query_pos, prepend_soh=prepend_soh)
    return jsonify(res)


@app.route("/api/mech/dla", methods=["POST"])
def api_mech_dla():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    target_good = str(data.get("target_good", ""))
    target_bad_raw = data.get("target_bad")
    target_bad = None if target_bad_raw in (None, "", "none") else str(target_bad_raw)
    prepend_soh = bool(data.get("prepend_soh", True))
    if not prompt or not target_good:
        return jsonify({"error": "Provide both 'prompt' and 'target_good'."}), 400
    full_prompt = f"<|SOH|>{prompt}" if (prepend_soh and not prompt.startswith("<|SOH|>")) else prompt
    try:
        with STATE.lock:
            res = analyze_dla(m, tok, full_prompt, target_good, target_bad, device=next(m.parameters()).device)
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/mech/gates", methods=["GET"])
def api_mech_gates():
    m, _tok, err = _require_model()
    if err is not None:
        return err
    with STATE.lock:
        if STATE.gates_cache is None:
            STATE.gates_cache = analyze_gates(m)
            STATE.dense_cache = dense_routing_matrix(m)
        return jsonify({"gates": STATE.gates_cache, "dense_matrix": STATE.dense_cache})


@app.route("/api/mech/norms", methods=["POST"])
def api_mech_norms():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    max_chunks = max(4, min(64, int(data.get("max_chunks", 16))))
    try:
        with STATE.lock:
            res = run_mech_on_eval(m, tok, "norms", max_chunks=max_chunks)
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/mech/rope", methods=["POST"])
def api_mech_rope():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    max_chunks = max(4, min(32, int(data.get("max_chunks", 8))))
    try:
        with STATE.lock:
            res = run_mech_on_eval(m, tok, "rope", max_chunks=max_chunks)
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/eval", methods=["POST"])
def api_eval():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    split = "ev2048" if data.get("split") == "ev2048" else "ev512"
    try:
        t0 = time.time()
        with STATE.lock:
            res = run_eval_split(m, tok, split=split)
        res["split"] = split
        res["elapsed_s"] = round(time.time() - t0, 2)
        res["references"] = load_reference_scores()
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/probes/catalog", methods=["GET"])
def api_probes_catalog():
    return jsonify(probes_catalog())


@app.route("/api/probes/pairs", methods=["POST"])
def api_probes_pairs():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    force = bool(data.get("force", False))
    t0 = time.time()
    with STATE.lock:
        if STATE.pairs_cache is None or force:
            STATE.pairs_cache = run_minimal_pairs(m, tok, next(m.parameters()).device, is_hf=False)
        out = dict(STATE.pairs_cache)
    out["elapsed_s"] = round(time.time() - t0, 2)
    out["references"] = load_reference_scores()
    return jsonify(out)


@app.route("/api/probes/open", methods=["POST"])
def api_probes_open():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    suite = str(data.get("suite", "psychology_depth"))
    idx_raw = data.get("idx")
    idx = int(idx_raw) if idx_raw not in (None, "") else None
    max_new = max(16, min(320, int(data.get("max_new_tokens", 104))))
    temp = max(0.0, min(2.0, float(data.get("temperature", 0.78))))
    top_p = max(0.05, min(1.0, float(data.get("top_p", 0.90))))
    seed = int(data.get("seed", 2026))
    try:
        t0 = time.time()
        with STATE.lock:
            items = run_single_open_probe(
                m, tok, suite, idx=idx, max_new_tokens=max_new, temperature=temp, top_p=top_p, seed=seed
            )
        return jsonify({"suite": suite, "items": items, "elapsed_s": round(time.time() - t0, 2)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/probes/vibe", methods=["POST"])
def api_probes_vibe():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    indices = data.get("indices")
    max_new = max(32, min(400, int(data.get("max_new_tokens", 200))))
    include_greedy = bool(data.get("include_greedy", True))
    t0 = time.time()
    with STATE.lock:
        res = run_vibe_subset(m, tok, indices=indices, max_new_tokens=max_new, include_greedy=include_greedy)
    res["elapsed_s"] = round(time.time() - t0, 2)
    return jsonify(res)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Papote Model Inspector web workbench.")
    ap.add_argument("ckpt", nargs="?", default=None, help="Optional checkpoint path (.pth or _bf16.pt)")
    ap.add_argument("--ckpt", dest="ckpt_flag", default=None, help="Optional checkpoint path flag")
    ap.add_argument("--bpe", default=None, help="Optional BPE path override")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    ckpt_path = args.ckpt_flag or args.ckpt
    if ckpt_path is None:
        found = discover_checkpoints(".")
        if found:
            ckpt_path = found[0]["path"]
            print(f"[Papote Inspector] Auto-selected checkpoint: {ckpt_path}", flush=True)

    if ckpt_path is not None:
        info = STATE.load_from_path(ckpt_path, device_str=args.device, bpe_path=args.bpe)
        print(
            f"[Papote Inspector] Loaded {info['ckpt_name']} ({info['model_spec']}, "
            f"{info['params_total_m']}M tot / {info['params_backbone_m']}M bb) on {info['device']}",
            flush=True,
        )
    else:
        print("[Papote Inspector] Started with no checkpoint loaded (select one in the UI).", flush=True)

    print(f"[Papote Inspector] Open http://localhost:{args.port}", flush=True)
    socketio.run(app, debug=args.debug, host=args.host, port=args.port, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
