"""Papote Model Inspector web server (Flask + SSE streaming + Weights Manager).

Launch with a specific checkpoint or let it auto-discover checkpoints:

  uv run python -m papote.server generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt
  uv run python -m papote.server --port 5000 --device cuda

Production / container environment variables:
  - ``PAPOTE_DATA_DIR``: persistent root for ``weights/``, ``assets/``, ``generations/``
  - ``PAPOTE_DTYPE``: default weight dtype (``auto``, ``bf16``, ``fp32``)
  - ``PAPOTE_IDLE_UNLOAD_SECONDS``: auto-unload model after N idle seconds (default 600, 0 disables)
  - ``PAPOTE_AUTOLOAD``: ``1`` loads top checkpoint at startup; ``0`` starts cold in standby (auto-wakes on demand)
  - ``PAPOTE_ADMIN_TOKEN``: protects weights/assets upload, deletion, rename, unload, and idle settings
  - ``PAPOTE_ALLOW_PICKLE``: ``0`` blocks legacy pickled ``.pth`` files (only ``.safetensors`` & weights-only ``.pt``)
  - ``PAPOTE_MAX_UPLOAD_MB``: maximum upload size in MiB (default 2048)
  - ``PAPOTE_CPU_THREADS``: optional PyTorch CPU thread cap
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import ctypes
import gc
import hashlib
import hmac
import html
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Optional
import uuid

from flask import Flask, Response, jsonify, make_response, render_template, request, stream_with_context
from flask_socketio import SocketIO
import torch
from werkzeug.middleware.proxy_fix import ProxyFix

from papote.bpe import BPE
from papote.eval import load_reference_scores
from papote.inspector import (
    dense_routing_matrix,
    discover_checkpoints,
    model_summary,
    probes_catalog,
    run_dialogue_subset,
    run_eval_split,
    run_mech_on_eval,
    run_single_open_probe,
    run_vibe_subset,
    stream_chat_complete,
    stream_complete_raw,
    stream_generate_rich,
    trace_prompt_xray,
)
from papote.mech import analyze_dla, analyze_gates
from papote.model import (
    Transformer,
    load_checkpoint,
    peek_safetensors_metadata,
    transformer_from_checkpoint,
    validate_checkpoint_file,
)
from papote.paths import (
    ASSET_SPECS,
    assets_dir,
    assets_status,
    data_dir,
    generations_dir,
    weights_dir,
)
from papote.probe import run_char_pairs, run_minimal_pairs
import papote.sampler as S
from papote.utils import LogCtxLoss, OptionsBase  # noqa: F401 (legacy .pth unpickling)

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,180}$")
ALLOWED_WEIGHT_EXTS = (".safetensors", ".pt", ".pth")
ADMIN_COOKIE_NAME = "papote_admin"
ADMIN_COOKIE_TTL_S = 7 * 24 * 3600
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks (never buffer whole file in RAM)


def _trim_cpu_memory() -> None:
    """Return freed Python/glibc heap pages to the OS on Linux hosts."""
    gc.collect()
    gc.collect()
    if os.name == "posix":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _allow_pickle() -> bool:
    return _env_bool("PAPOTE_ALLOW_PICKLE", True)


def _max_upload_mb() -> int:
    return max(16, _env_int("PAPOTE_MAX_UPLOAD_MB", 2048))


def _admin_token() -> str:
    return os.environ.get("PAPOTE_ADMIN_TOKEN", "").strip()


def _resolve_load_dtype(dtype_str: str | None) -> torch.dtype:
    raw = (dtype_str or os.environ.get("PAPOTE_DTYPE") or "auto").strip().lower()
    if raw in ("bf16", "bfloat16", "native"):
        return torch.bfloat16
    if raw in ("fp32", "float32", "auto"):
        return torch.float32
    raise ValueError(f"Unknown dtype {dtype_str!r}; expected 'auto', 'fp32', or 'bf16'")


def _default_dtype_label() -> str:
    raw = (os.environ.get("PAPOTE_DTYPE") or "auto").strip().lower()
    return "bf16" if raw in ("bf16", "bfloat16", "native") else "fp32"


def _process_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def _process_memory_info() -> dict:
    rss_mb = 0.0
    peak_rss_mb = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_mb = round(int(line.split()[1]) / 1024.0, 1)
                elif line.startswith("VmHWM:"):
                    peak_rss_mb = round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass

    cgroup_mb = None
    limit_mb = None
    try:
        cur = Path("/sys/fs/cgroup/memory.current")
        mx = Path("/sys/fs/cgroup/memory.max")
        if cur.is_file():
            cgroup_mb = round(int(cur.read_text().strip()) / (1024 ** 2), 1)
        if mx.is_file():
            raw_mx = mx.read_text().strip()
            if raw_mx.isdigit():
                val_mb = int(raw_mx) / (1024 ** 2)
                if val_mb < 1024 * 1024:  # ignore sentinel near 2^63
                    limit_mb = round(val_mb, 1)
    except (OSError, ValueError):
        pass

    host_total_mb = None
    host_avail_mb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    host_total_mb = round(int(line.split()[1]) / 1024.0, 1)
                elif line.startswith("MemAvailable:"):
                    host_avail_mb = round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass

    return {
        "rss_mb": rss_mb,
        "peak_rss_mb": peak_rss_mb,
        "cgroup_mb": cgroup_mb,
        "limit_mb": limit_mb,
        "host_total_mb": host_total_mb,
        "host_avail_mb": host_avail_mb,
    }


def _storage_info() -> dict:
    wdir = weights_dir()
    wdir.mkdir(parents=True, exist_ok=True)
    disk_free_gb = None
    disk_total_gb = None
    try:
        du = shutil.disk_usage(wdir)
        disk_free_gb = round(du.free / (1024 ** 3), 2)
        disk_total_gb = round(du.total / (1024 ** 3), 2)
    except OSError:
        pass
    weights_bytes = 0
    for p in wdir.glob("*"):
        if p.is_file() and not p.name.startswith("."):
            weights_bytes += p.stat().st_size
    return {
        "weights_dir": str(wdir),
        "managed_weights_mb": round(weights_bytes / (1024 ** 2), 1),
        "disk_free_gb": disk_free_gb,
        "disk_total_gb": disk_total_gb,
    }


def _cookie_sign(exp_ts: int, token: str) -> str:
    key = hashlib.sha256(f"papote-admin-cookie-v1:{token}".encode("utf-8")).digest()
    sig = hmac.new(key, str(exp_ts).encode("ascii"), hashlib.sha256).hexdigest()
    return f"{exp_ts}.{sig}"


def _cookie_verify(raw_val: str | None, token: str) -> bool:
    if not raw_val or "." not in raw_val:
        return False
    exp_s, sig = raw_val.split(".", 1)
    if not exp_s.isdigit():
        return False
    exp_ts = int(exp_s)
    if exp_ts < int(time.time()):
        return False
    expected = _cookie_sign(exp_ts, token)
    return hmac.compare_digest(raw_val, expected)


def _is_admin_request() -> bool:
    token = _admin_token()
    if not token:
        return True
    auth_hdr = request.headers.get("Authorization", "")
    if auth_hdr.startswith("Bearer "):
        cand = auth_hdr[7:].strip()
        if hmac.compare_digest(cand, token):
            return True
    hdr_tok = request.headers.get("X-Admin-Token", "").strip()
    if hdr_tok and hmac.compare_digest(hdr_tok, token):
        return True
    if _cookie_verify(request.cookies.get(ADMIN_COOKIE_NAME), token):
        return True
    return False


def _require_admin():
    if _is_admin_request():
        return None
    return (
        jsonify(
            {
                "error": "Admin unlock required. Unlock the Weights Manager with your admin token or pass 'Authorization: Bearer <token>'.",
                "auth_required": True,
            }
        ),
        401,
    )


def _sanitize_filename(name: str) -> str:
    base = Path(name).name.strip()
    base = re.sub(r"\s+", "_", base)
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    base = base.lstrip(".")
    if not base or not SAFE_FILENAME_RE.match(base):
        raise ValueError(f"Invalid filename {name!r}. Use letters, digits, '.', '_' or '-'.")
    return base


app = Flask(__name__, template_folder="templates", static_folder="static")
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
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
# Inspector Server State (thread-safe hot switching, idle auto-unload & wake)
# ---------------------------------------------------------------------------


class InspectorState:
    def __init__(self):
        self.lock = threading.RLock()
        self._meta_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.model: Transformer | None = None
        self.bpe: BPE | None = None
        self.ckpt_path: str | None = None
        self.ckpt_meta: dict | None = None
        self.gates_cache: dict | None = None
        self.dense_cache: dict | None = None
        self.pairs_cache: dict | None = None
        self.char_pairs_cache: dict | None = None

        # RAM-mindful idle unload + transparent auto-wake state
        self.standby_ckpt_path: str | None = None
        self.standby_device_str: str = "auto"
        self.standby_dtype_str: str | None = None
        self.standby_bpe_path: str | None = None
        self.idle_timeout_s: int = max(0, _env_int("PAPOTE_IDLE_UNLOAD_SECONDS", 600))
        self.last_activity_mono: float = time.monotonic()
        self.last_unload_reason: str | None = None
        self.last_unload_at: float | None = None
        self.active_ops: int = 0
        self.waking: bool = False
        self._summary_snapshot: dict = {"loaded": False, "ckpt_path": None}
        self._watchdog_thread: threading.Thread | None = None
        self._watchdog_stop = threading.Event()

    def touch(self) -> None:
        with self._meta_lock:
            self.last_activity_mono = time.monotonic()

    @contextmanager
    def busy(self):
        with self._meta_lock:
            self.active_ops += 1
            self.last_activity_mono = time.monotonic()
        try:
            yield
        finally:
            with self._meta_lock:
                self.active_ops = max(0, self.active_ops - 1)
                self.last_activity_mono = time.monotonic()

    def _refresh_snapshot_locked(self) -> dict:
        if self.model is not None and self.bpe is not None:
            snap = model_summary(self.model, self.bpe, self.ckpt_path, self.ckpt_meta)
            snap["sleeping"] = False
            snap["waking"] = False
            snap["standby_ckpt_path"] = self.ckpt_path
            snap["standby_ckpt_name"] = Path(self.ckpt_path).name if self.ckpt_path else None
        else:
            has_standby = bool(self.standby_ckpt_path and Path(self.standby_ckpt_path).is_file())
            snap = {
                "loaded": False,
                "sleeping": has_standby,
                "waking": self.waking,
                "ckpt_path": self.standby_ckpt_path if has_standby else None,
                "ckpt_name": Path(self.standby_ckpt_path).name if has_standby else None,
                "standby_ckpt_path": self.standby_ckpt_path if has_standby else None,
                "standby_ckpt_name": Path(self.standby_ckpt_path).name if has_standby else None,
            }
        with self._meta_lock:
            self._summary_snapshot = snap
        return snap

    def set_standby(
        self,
        ckpt_path: str | None,
        *,
        device_str: str = "auto",
        dtype_str: str | None = None,
        bpe_path: str | None = None,
    ) -> None:
        with self.lock:
            self.standby_ckpt_path = ckpt_path
            self.standby_device_str = device_str
            self.standby_dtype_str = dtype_str
            self.standby_bpe_path = bpe_path
            self._refresh_snapshot_locked()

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
            if ckpt_path is not None:
                self.standby_ckpt_path = ckpt_path
            self.gates_cache = None
            self.dense_cache = None
            self.pairs_cache = None
            self.char_pairs_cache = None
            model = new_model
            bpe = new_bpe
            del old_model
            _trim_cpu_memory()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.touch()
            self._refresh_snapshot_locked()

    def unload(self, *, reason: str = "manual", clear_standby: bool = False, blocking: bool = True) -> dict:
        """Unload model weights from RAM/VRAM while optionally remembering standby path for auto-wake."""
        global model, bpe
        acquired = self.lock.acquire(blocking=blocking)
        if not acquired:
            return {"unloaded": False, "busy": True}
        try:
            with self._meta_lock:
                if self.active_ops > 0:
                    return {"unloaded": False, "busy": True}
            if self.model is None and self.bpe is None:
                if clear_standby:
                    self.standby_ckpt_path = None
                    self._refresh_snapshot_locked()
                return {"unloaded": False, "already_unloaded": True, "rss_mb": _process_rss_mb()}

            rss_before = _process_rss_mb()
            prev_path = self.ckpt_path
            self.stop_event.set()
            old_m = self.model
            old_b = self.bpe
            self.model = None
            self.bpe = None
            self.ckpt_path = None
            self.ckpt_meta = None
            self.gates_cache = None
            self.dense_cache = None
            self.pairs_cache = None
            self.char_pairs_cache = None
            model = None
            bpe = None
            if clear_standby:
                self.standby_ckpt_path = None
            elif prev_path is not None:
                self.standby_ckpt_path = prev_path
            with self._meta_lock:
                self.last_unload_reason = reason
                self.last_unload_at = time.time()

            del old_m, old_b
            _trim_cpu_memory()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            rss_after = _process_rss_mb()
            self._refresh_snapshot_locked()
            freed = round(max(0.0, rss_before - rss_after), 1)
            print(
                f"[Papote Inspector] Unloaded model ({reason}): RSS {rss_before:.1f} MB -> {rss_after:.1f} MB (freed {freed:.1f} MB)",
                flush=True,
            )
            return {
                "unloaded": True,
                "reason": reason,
                "rss_before_mb": rss_before,
                "rss_after_mb": rss_after,
                "freed_mb": freed,
                "standby_ckpt_path": self.standby_ckpt_path,
            }
        finally:
            self.lock.release()

    def load_from_path(
        self,
        path: str,
        device_str: str = "auto",
        bpe_path: str | None = None,
        dtype_str: str | None = None,
    ) -> dict:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        if device_str == "cpu-bf16":
            dev = torch.device("cpu")
            eff_dtype = torch.bfloat16
        elif device_str == "cpu-fp32":
            dev = torch.device("cpu")
            eff_dtype = torch.float32
        elif device_str == "cuda-bf16":
            dev = torch.device("cuda")
            eff_dtype = torch.bfloat16
        elif device_str == "cuda-fp32":
            dev = torch.device("cuda")
            eff_dtype = torch.float32
        elif device_str == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            eff_dtype = _resolve_load_dtype(dtype_str)
        else:
            dev = torch.device(device_str)
            eff_dtype = _resolve_load_dtype(dtype_str)

        with self.lock:
            self.stop_event.set()
            self.waking = True
            self._refresh_snapshot_locked()
            try:
                # Release old model first so we don't double-allocate RAM/VRAM
                self.model = None
                self.bpe = None
                self.gates_cache = None
                self.dense_cache = None
                self.pairs_cache = None
                self.char_pairs_cache = None
                _trim_cpu_memory()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                loaded_m, loaded_bpe, ck = load_checkpoint(
                    str(p),
                    bpe_path=bpe_path,
                    device=dev,
                    dtype=eff_dtype,
                    return_ckpt=True,
                    allow_pickle=_allow_pickle(),
                )
                meta = {
                    k: ck[k]
                    for k in (
                        "model_spec",
                        "model_type",
                        "opt_step",
                        "tokens",
                        "stage",
                        "post_stage",
                        "chatml",
                        "chat_format",
                        "supports_think",
                        "recipe",
                    )
                    if isinstance(ck, dict) and k in ck
                }
                del ck
                self.standby_device_str = device_str
                self.standby_dtype_str = dtype_str
                self.standby_bpe_path = bpe_path
                self.waking = False
                self.set_model(loaded_m, loaded_bpe, ckpt_path=str(path), ckpt_meta=meta)
                return self.summary()
            except Exception:
                self.waking = False
                self._refresh_snapshot_locked()
                raise

    def ensure_loaded(self) -> tuple[Transformer | None, BPE | None, str | None]:
        """Return the loaded model, auto-waking from standby/sleep seamlessly if possible."""
        if self.model is not None and self.bpe is not None:
            self.touch()
            return self.model, self.bpe, None

        with self.lock:
            if self.model is not None and self.bpe is not None:
                self.touch()
                return self.model, self.bpe, None

            target = self.standby_ckpt_path
            if not target or not Path(target).is_file():
                found = discover_checkpoints(".")
                if found:
                    target = found[0]["path"]
            if not target or not Path(target).is_file():
                return (
                    None,
                    None,
                    "No checkpoint installed yet. Open the Weights Manager to upload a .safetensors or .pt checkpoint.",
                )

            try:
                self.load_from_path(
                    target,
                    device_str=self.standby_device_str,
                    bpe_path=self.standby_bpe_path,
                    dtype_str=self.standby_dtype_str,
                )
            except Exception as exc:
                return None, None, f"Failed to wake checkpoint '{Path(target).name}': {exc}"
            return self.model, self.bpe, None

    def set_idle_timeout(self, seconds: int) -> int:
        val = 0 if seconds <= 0 else max(10, min(86400, int(seconds)))
        with self._meta_lock:
            self.idle_timeout_s = val
            self.last_activity_mono = time.monotonic()
        return val

    def summary(self) -> dict:
        with self._meta_lock:
            snap = dict(self._summary_snapshot)
        return snap

    def runtime_status(self) -> dict:
        with self._meta_lock:
            loaded = bool(self._summary_snapshot.get("loaded"))
            sleeping = bool(self._summary_snapshot.get("sleeping"))
            waking = bool(self.waking)
            idle_timeout_s = self.idle_timeout_s
            active_ops = self.active_ops
            idle_s = max(0.0, time.monotonic() - self.last_activity_mono)
            last_reason = self.last_unload_reason
            last_at = self.last_unload_at

        if waking:
            state = "waking"
        elif loaded:
            state = "loaded"
        elif sleeping:
            state = "sleeping"
        else:
            state = "empty"

        sec_left = None
        if loaded and idle_timeout_s > 0:
            sec_left = idle_timeout_s if active_ops > 0 else max(0, int(round(idle_timeout_s - idle_s)))

        return {
            **_process_memory_info(),
            "state": state,
            "active_ops": active_ops,
            "idle_timeout_s": idle_timeout_s,
            "idle_seconds": int(round(idle_s)) if loaded else 0,
            "seconds_until_unload": sec_left,
            "last_unload_reason": last_reason,
            "last_unload_at": last_at,
        }

    def start_watchdog(self, poll_interval_s: float = 5.0) -> None:
        with self._meta_lock:
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                return
            self._watchdog_stop.clear()

            def _loop():
                while not self._watchdog_stop.wait(poll_interval_s):
                    with self._meta_lock:
                        timeout = self.idle_timeout_s
                        loaded = bool(self._summary_snapshot.get("loaded"))
                        busy = self.active_ops > 0
                        idle_for = time.monotonic() - self.last_activity_mono
                    if timeout > 0 and loaded and not busy and idle_for >= timeout:
                        self.unload(reason="idle", blocking=False)

            t = threading.Thread(target=_loop, name="papote-idle-watchdog", daemon=True)
            self._watchdog_thread = t
            t.start()

    def stop_watchdog(self) -> None:
        self._watchdog_stop.set()


STATE = InspectorState()
model: Transformer | None = None
bpe: BPE | None = None

thread = None
thread_lock = threading.Lock()
current_story = ""


def _list_saved_generations() -> list[str]:
    gdir = generations_dir()
    if not gdir.is_dir():
        return []
    return sorted(
        (
            f.name
            for f in gdir.iterdir()
            if f.is_file() and f.suffix.lower() in (".txt", ".md") and not f.name.startswith(".")
        ),
        reverse=True,
    )


def _require_model():
    m, tok, err = STATE.ensure_loaded()
    if err is not None or m is None or tok is None:
        return None, None, (jsonify({"error": err or "No checkpoint loaded."}), 400)
    return m, tok, None


def _stream_upload_to_tmp(dst_dir: Path, max_bytes: int) -> tuple[Path, str, int]:
    """Stream raw body or multipart upload in 1 MiB chunks straight to disk (constant ~1 MiB RAM)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_dir / f".upload_{uuid.uuid4().hex}.tmp"
    ct = (request.content_type or "").lower()
    total = 0
    try:
        if ct.startswith("multipart/form-data"):
            if "file" not in request.files:
                raise ValueError("Missing 'file' field in multipart upload.")
            fobj = request.files["file"]
            orig_name = fobj.filename or request.args.get("filename") or ""
            with open(tmp_path, "wb") as out:
                while True:
                    chunk = fobj.stream.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Upload exceeds limit of {max_bytes // (1024 ** 2)} MB.")
                    out.write(chunk)
        else:
            orig_name = (
                request.args.get("filename")
                or request.headers.get("X-Filename")
                or ""
            )
            with open(tmp_path, "wb") as out:
                while True:
                    chunk = request.stream.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Upload exceeds limit of {max_bytes // (1024 ** 2)} MB.")
                    out.write(chunk)
        if total == 0:
            raise ValueError("Uploaded file is empty.")
        return tmp_path, orig_name, total
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _validate_asset_file(asset_key: str, path: Path) -> dict:
    if asset_key not in ASSET_SPECS:
        raise ValueError(f"Unknown asset key {asset_key!r}. Expected one of {sorted(ASSET_SPECS)}.")
    if asset_key == "bpe":
        tok = BPE.load(str(path))
        vs = tok.vocab_size()
        if vs <= 0:
            raise ValueError("Tokenizer has empty vocabulary.")
        return {"vocab_size": vs}
    if asset_key == "lexicon":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data or not isinstance(data[0], str):
            raise ValueError("Lexicon JSON must be a non-empty list of French words.")
        return {"word_count": len(data)}
    # ev512 / ev2048
    ev = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ev, dict) or not ev:
        raise ValueError("Eval file must be a dict mapping source names to 2D token tensors.")
    shapes = {}
    for k, v in ev.items():
        if not isinstance(v, torch.Tensor) or v.ndim != 2:
            raise ValueError(f"Eval split '{k}' must be a 2D tensor.")
        shapes[str(k)] = list(v.shape)
    del ev
    return {"sources": shapes}


# ---------------------------------------------------------------------------
# Legacy SocketIO Handlers (preserved)
# ---------------------------------------------------------------------------


def start_background_thread(req):
    global thread
    global current_story
    m, tok, err = STATE.ensure_loaded()
    if err is not None or m is None or tok is None:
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
    with STATE.busy(), STATE.lock, torch.inference_mode(), cast:
        sampler.sample(prompt)
    socketio.emit("token_generated", " EOF")
    socketio.emit("end", None)
    gdir = generations_dir()
    gdir.mkdir(parents=True, exist_ok=True)
    filename = str(int(time.time())) + "".join(c for c in prompt if c.isalnum() or c in " _-")[:64]
    (gdir / f"{filename}.txt").write_text(current_story, encoding="utf-8")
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
    safe_name = os.path.basename(filename)
    target = generations_dir() / safe_name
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
# Health, Auth & Runtime / Weights / Assets Management API
# ---------------------------------------------------------------------------


@app.route("/api/health", methods=["GET"])
def api_health():
    rt = STATE.runtime_status()
    return jsonify({"ok": True, "state": rt["state"], "rss_mb": rt["rss_mb"]})


@app.route("/api/auth/login", methods=["POST"])
def api_auth_login():
    token = _admin_token()
    if not token:
        return jsonify({"ok": True, "unlocked": True, "required": False})
    data = request.get_json(silent=True) or {}
    cand = str(data.get("token", "")).strip()
    if not cand or not hmac.compare_digest(cand, token):
        return jsonify({"error": "Invalid admin token."}), 401
    exp = int(time.time()) + ADMIN_COOKIE_TTL_S
    resp = make_response(jsonify({"ok": True, "unlocked": True, "required": True}))
    resp.set_cookie(
        ADMIN_COOKIE_NAME,
        _cookie_sign(exp, token),
        max_age=ADMIN_COOKIE_TTL_S,
        httponly=True,
        samesite="Lax",
        secure=request.is_secure,
    )
    return resp


@app.route("/api/auth/logout", methods=["POST"])
def api_auth_logout():
    resp = make_response(jsonify({"ok": True, "unlocked": not bool(_admin_token())}))
    resp.delete_cookie(ADMIN_COOKIE_NAME)
    return resp


@app.route("/api/status", methods=["GET"])
def api_status():
    token_set = bool(_admin_token())
    include_local = data_dir() is None
    return jsonify(
        {
            "model": STATE.summary(),
            "memory": STATE.runtime_status(),
            "storage": _storage_info(),
            "checkpoints": discover_checkpoints(".", include_local_dirs=include_local),
            "assets": assets_status(),
            "saved_files": _list_saved_generations(),
            "references": load_reference_scores(),
            "cuda_available": torch.cuda.is_available(),
            "auth": {
                "required": token_set,
                "unlocked": _is_admin_request(),
                "allow_pickle": _allow_pickle(),
                "max_upload_mb": _max_upload_mb(),
                "default_dtype": _default_dtype_label(),
                "managed_only": data_dir() is not None,
            },
        }
    )


@app.route("/api/load", methods=["POST"])
def api_load():
    data = request.get_json(silent=True) or {}
    path = (data.get("path") or "").strip()
    device_str = (data.get("device") or "auto").strip()
    dtype_str = data.get("dtype") or None
    bpe_path = data.get("bpe_path") or None
    if not path:
        return jsonify({"error": "Missing checkpoint 'path'."}), 400

    # In token-protected or managed-only deployments, restrict non-admins to discovered checkpoints
    if (_admin_token() and not _is_admin_request()) or data_dir() is not None:
        discovered = discover_checkpoints(".", include_local_dirs=(data_dir() is None))
        allowed_map = {c["path"]: c["path"] for c in discovered}
        allowed_by_name = {c["name"]: c["path"] for c in discovered}
        if path in allowed_map:
            path = allowed_map[path]
        elif path in allowed_by_name:
            path = allowed_by_name[path]
        elif not _is_admin_request():
            return jsonify({"error": "Custom filesystem paths require admin unlock."}), 403
        elif data_dir() is not None:
            return jsonify({"error": f"Unknown checkpoint '{path}'. Upload it via the Weights Manager first."}), 404

    try:
        with STATE.busy():
            info = STATE.load_from_path(path, device_str=device_str, bpe_path=bpe_path, dtype_str=dtype_str)
        return jsonify({"ok": True, "model": info, "memory": STATE.runtime_status()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/unload", methods=["POST"])
def api_unload():
    auth_err = _require_admin()
    if auth_err is not None:
        return auth_err
    res = STATE.unload(reason="manual", clear_standby=False)
    return jsonify({"ok": True, **res, "model": STATE.summary(), "memory": STATE.runtime_status()})


@app.route("/api/settings/idle", methods=["POST"])
def api_settings_idle():
    auth_err = _require_admin()
    if auth_err is not None:
        return auth_err
    data = request.get_json(silent=True) or {}
    if "idle_timeout_s" not in data:
        return jsonify({"error": "Missing 'idle_timeout_s'."}), 400
    try:
        secs = int(data["idle_timeout_s"])
    except (TypeError, ValueError):
        return jsonify({"error": "'idle_timeout_s' must be an integer."}), 400
    applied = STATE.set_idle_timeout(secs)
    return jsonify({"ok": True, "idle_timeout_s": applied, "memory": STATE.runtime_status()})


@app.route("/api/weights/upload", methods=["POST"])
def api_weights_upload():
    auth_err = _require_admin()
    if auth_err is not None:
        return auth_err

    wdir = weights_dir()
    max_bytes = _max_upload_mb() * 1024 * 1024
    overwrite = request.args.get("overwrite", "1") in ("1", "true", "yes")
    autoload = request.args.get("autoload", "0") in ("1", "true", "yes")

    tmp_path: Path | None = None
    try:
        tmp_path, orig_name, size_bytes = _stream_upload_to_tmp(wdir, max_bytes)
        if not orig_name:
            raise ValueError("Missing filename (pass ?filename=model.safetensors or multipart 'file').")
        safe_name = _sanitize_filename(orig_name)
        low = safe_name.lower()
        if not any(low.endswith(ext) for ext in ALLOWED_WEIGHT_EXTS):
            raise ValueError("Unsupported file type. Upload a .safetensors or .pt checkpoint.")
        dst = wdir / safe_name
        if dst.exists() and not overwrite:
            raise ValueError(f"Checkpoint '{safe_name}' already exists.")

        # Validate safely BEFORE committing to final destination (zero-weight-RAM for .safetensors)
        val_path = tmp_path.with_name(f".validate_{uuid.uuid4().hex}{Path(safe_name).suffix}")
        os.replace(tmp_path, val_path)
        tmp_path = val_path
        validation = validate_checkpoint_file(tmp_path, allow_pickle=_allow_pickle())

        # If replacing currently loaded checkpoint, unload first so mmap/file handles release cleanly
        was_active = False
        if STATE.ckpt_path is not None:
            try:
                was_active = Path(STATE.ckpt_path).resolve() == dst.resolve()
            except OSError:
                was_active = False
        if was_active:
            STATE.unload(reason="replaced", clear_standby=False)

        os.replace(tmp_path, dst)
        tmp_path = None
        _trim_cpu_memory()

        # Make freshly uploaded checkpoint the standby default if nothing is loaded/standby yet
        if STATE.model is None and STATE.standby_ckpt_path is None:
            STATE.set_standby(str(dst))

        loaded_info = None
        if autoload or was_active:
            with STATE.busy():
                loaded_info = STATE.load_from_path(str(dst), device_str=STATE.standby_device_str)

        return jsonify(
            {
                "ok": True,
                "name": safe_name,
                "path": str(dst),
                "size_mb": round(size_bytes / (1024 ** 2), 1),
                "validation": validation,
                "model": loaded_info or STATE.summary(),
                "memory": STATE.runtime_status(),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@app.route("/api/weights/rename", methods=["POST"])
def api_weights_rename():
    auth_err = _require_admin()
    if auth_err is not None:
        return auth_err
    data = request.get_json(silent=True) or {}
    old_raw = str(data.get("old_name") or "").strip()
    new_raw = str(data.get("new_name") or "").strip()
    try:
        old_name = _sanitize_filename(old_raw)
        new_name = _sanitize_filename(new_raw)
        old_ext = Path(old_name).suffix.lower()
        if not new_name.lower().endswith(old_ext):
            new_name = f"{Path(new_name).stem}{old_ext}"
        wdir = weights_dir().resolve()
        src = (wdir / old_name).resolve()
        dst = (wdir / new_name).resolve()
        if not src.is_relative_to(wdir) or not dst.is_relative_to(wdir):
            raise ValueError("Invalid path.")
        if not src.is_file():
            return jsonify({"error": f"Managed checkpoint not found: {old_name}"}), 404
        if dst.exists():
            return jsonify({"error": f"A checkpoint named '{new_name}' already exists."}), 409

        with STATE.lock:
            os.replace(src, dst)
            if STATE.ckpt_path and Path(STATE.ckpt_path).resolve() == src:
                STATE.ckpt_path = str(dst)
                STATE._refresh_snapshot_locked()
            if STATE.standby_ckpt_path and Path(STATE.standby_ckpt_path).resolve() == src:
                STATE.standby_ckpt_path = str(dst)
                STATE._refresh_snapshot_locked()
        return jsonify({"ok": True, "old_name": old_name, "new_name": new_name, "model": STATE.summary()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/weights/<path:name>", methods=["DELETE"])
def api_weights_delete(name: str):
    auth_err = _require_admin()
    if auth_err is not None:
        return auth_err
    try:
        safe_name = _sanitize_filename(name)
        wdir = weights_dir().resolve()
        target = (wdir / safe_name).resolve()
        if not target.is_relative_to(wdir):
            return jsonify({"error": "Invalid checkpoint path."}), 400
        if not target.is_file():
            return jsonify({"error": f"Managed checkpoint not found: {safe_name}"}), 404

        is_loaded = STATE.ckpt_path is not None and Path(STATE.ckpt_path).resolve() == target
        is_standby = STATE.standby_ckpt_path is not None and Path(STATE.standby_ckpt_path).resolve() == target
        if is_loaded:
            STATE.unload(reason="deleted", clear_standby=True)
        elif is_standby:
            STATE.set_standby(None)

        target.unlink()
        _trim_cpu_memory()
        return jsonify(
            {
                "ok": True,
                "deleted": safe_name,
                "model": STATE.summary(),
                "memory": STATE.runtime_status(),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/assets/upload", methods=["POST"])
def api_assets_upload():
    auth_err = _require_admin()
    if auth_err is not None:
        return auth_err

    asset_key = (request.args.get("key") or request.form.get("key") or "").strip().lower()
    if asset_key not in ASSET_SPECS:
        return jsonify({"error": f"Invalid asset key {asset_key!r}. Use one of {sorted(ASSET_SPECS)}."}), 400

    adir = assets_dir()
    max_bytes = 256 * 1024 * 1024  # 256 MB cap for benchmark/tokenizer assets
    tmp_path: Path | None = None
    try:
        tmp_path, _orig_name, size_bytes = _stream_upload_to_tmp(adir, max_bytes)
        validation = _validate_asset_file(asset_key, tmp_path)
        dst = adir / ASSET_SPECS[asset_key]["filename"]
        os.replace(tmp_path, dst)
        tmp_path = None
        _trim_cpu_memory()
        return jsonify(
            {
                "ok": True,
                "key": asset_key,
                "filename": dst.name,
                "size_mb": round(size_bytes / (1024 ** 2), 2),
                "validation": validation,
                "assets": assets_status(),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@app.route("/api/assets/<asset_key>", methods=["DELETE"])
def api_assets_delete(asset_key: str):
    auth_err = _require_admin()
    if auth_err is not None:
        return auth_err
    key = asset_key.strip().lower()
    if key not in ASSET_SPECS:
        return jsonify({"error": f"Unknown asset key {asset_key!r}."}), 400
    target = assets_dir() / ASSET_SPECS[key]["filename"]
    if not target.is_file():
        return jsonify({"error": f"Managed asset '{target.name}' is not installed."}), 404
    target.unlink()
    return jsonify({"ok": True, "deleted": target.name, "assets": assets_status()})


# ---------------------------------------------------------------------------
# Inspector Inference, Tracing, DLA, Eval & Probes API
# ---------------------------------------------------------------------------


@app.route("/api/generate/stop", methods=["POST"])
def api_generate_stop():
    STATE.stop_event.set()
    return jsonify({"ok": True})


def _handle_complete_stream(forced_mode: str | None = None):
    m, tok, err = _require_model()
    if err is not None:
        return err

    data = request.get_json(silent=True) or {}
    mode = (forced_mode or str(data.get("mode", "raw"))).strip().lower()
    if mode not in ("raw", "chat"):
        return jsonify({"error": f"Unknown mode {mode!r}; expected 'raw' or 'chat'."}), 400

    thinking = bool(data.get("thinking", False))
    max_new_tokens = max(1, min(1024, int(data.get("max_new_tokens", 200))))
    max_thought_tokens = max(1, min(512, int(data.get("max_thought_tokens", 128))))
    temperature = max(0.0, min(3.0, float(data.get("temperature", 0.75 if mode == "raw" else 0.72))))
    top_p = max(0.01, min(1.0, float(data.get("top_p", 0.90))))
    top_k = max(0, min(16384, int(data.get("top_k", 50))))
    typical_raw = data.get("typical_p")
    typical_p = float(typical_raw) if typical_raw not in (None, "", 0, "0", 1, "1") else None
    repeat_penalty = max(1.0, min(2.5, float(data.get("repeat_penalty", 1.06 if mode == "raw" else 1.08))))
    repeat_window = max(1, min(512, int(data.get("repeat_window", 48))))
    cfg = max(0.0, min(10.0, float(data.get("cfg", 1.0))))
    seed_raw = data.get("seed")
    seed = int(seed_raw) if seed_raw not in (None, "") else None
    prepend_soh = bool(data.get("prepend_soh", True))
    save_story = bool(data.get("save", False))

    if mode == "raw":
        prompt = str(data.get("prompt", ""))
        raw_stops = data.get("stop_sequences") or []
        if isinstance(raw_stops, str):
            stop_sequences = [s for s in raw_stops.split(",") if s]
        elif isinstance(raw_stops, list):
            stop_sequences = [str(s) for s in raw_stops if s]
        else:
            stop_sequences = []
        if not prompt and not prepend_soh:
            return jsonify({"error": "Enter a prompt or enable Prepend <|SOH|>."}), 400
    else:
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            return jsonify({"error": "Provide a non-empty 'messages' list for chat mode."}), 400
        assistant_role = str(data.get("assistant_role", "assistant")).strip() or "assistant"
        keep_thoughts = bool(data.get("keep_thoughts", True))

    STATE.stop_event.clear()

    def event_stream():
        try:
            with STATE.busy(), STATE.lock:
                if mode == "raw":
                    stream = stream_complete_raw(
                        m,
                        tok,
                        prompt,
                        thinking=thinking,
                        max_new_tokens=max_new_tokens,
                        max_thought_tokens=max_thought_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        typical_p=typical_p,
                        repeat_penalty=repeat_penalty,
                        repeat_window=repeat_window,
                        cfg=cfg,
                        seed=seed,
                        prepend_soh=prepend_soh,
                        stop_sequences=stop_sequences,
                        stop_event=STATE.stop_event,
                    )
                else:
                    stream = stream_chat_complete(
                        m,
                        tok,
                        messages,
                        thinking=thinking,
                        max_new_tokens=max_new_tokens,
                        max_thought_tokens=max_thought_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        typical_p=typical_p,
                        repeat_penalty=repeat_penalty,
                        repeat_window=repeat_window,
                        assistant_role=assistant_role,
                        keep_thoughts=keep_thoughts,
                        seed=seed,
                        stop_event=STATE.stop_event,
                    )

                for ev in stream:
                    if ev.get("type") == "done" and save_story:
                        gdir = generations_dir()
                        gdir.mkdir(parents=True, exist_ok=True)
                        if mode == "raw":
                            txt_to_save = ev.get("full_text", "")
                            seed_lbl = prompt[:48]
                        else:
                            txt_to_save = ev.get("wire_prompt", "") or ev.get("text", "")
                            last_user = ""
                            for msg in reversed(messages):
                                if isinstance(msg, dict) and msg.get("role") == "user":
                                    last_user = str(msg.get("content", ""))[:48]
                                    break
                            seed_lbl = f"chat_{last_user}"
                        slug = "".join(c for c in seed_lbl if c.isalnum() or c in " _-").strip().replace(" ", "_")
                        fname = f"{int(time.time())}_{slug or mode}.txt"
                        (gdir / fname).write_text(txt_to_save, encoding="utf-8")
                        ev["saved_file"] = fname
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/complete/stream", methods=["POST"])
def api_complete_stream():
    return _handle_complete_stream(forced_mode=None)


@app.route("/api/chat/stream", methods=["POST"])
def api_chat_stream():
    return _handle_complete_stream(forced_mode="chat")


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
        try:
            with STATE.busy(), STATE.lock:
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
                        gdir = generations_dir()
                        gdir.mkdir(parents=True, exist_ok=True)
                        slug = "".join(c for c in prompt[:48] if c.isalnum() or c in " _-").strip().replace(" ", "_")
                        fname = f"{int(time.time())}_{slug or 'sample'}.txt"
                        (gdir / fname).write_text(full_text_saved, encoding="utf-8")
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
    with STATE.busy(), STATE.lock:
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
        with STATE.busy(), STATE.lock:
            res = analyze_dla(m, tok, full_prompt, target_good, target_bad, device=next(m.parameters()).device)
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/mech/gates", methods=["GET"])
def api_mech_gates():
    m, _tok, err = _require_model()
    if err is not None:
        return err
    with STATE.busy(), STATE.lock:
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
        with STATE.busy(), STATE.lock:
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
        with STATE.busy(), STATE.lock:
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
        with STATE.busy(), STATE.lock:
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
    with STATE.busy(), STATE.lock:
        if STATE.pairs_cache is None or force:
            STATE.pairs_cache = run_minimal_pairs(m, tok, next(m.parameters()).device, is_hf=False)
        out = dict(STATE.pairs_cache)
    out["elapsed_s"] = round(time.time() - t0, 2)
    out["references"] = load_reference_scores()
    return jsonify(out)


@app.route("/api/probes/char", methods=["POST"])
def api_probes_char():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    force = bool(data.get("force", False))
    n_boot = max(200, min(5000, int(data.get("n_boot", 2000))))
    t0 = time.time()
    with STATE.busy(), STATE.lock:
        if STATE.char_pairs_cache is None or force:
            STATE.char_pairs_cache = run_char_pairs(
                m, tok, next(m.parameters()).device, is_hf=False, n_boot=n_boot
            )
        out = dict(STATE.char_pairs_cache)
    out["elapsed_s"] = round(time.time() - t0, 2)
    return jsonify(out)


@app.route("/api/probes/dialogue", methods=["POST"])
def api_probes_dialogue():
    m, tok, err = _require_model()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    indices = data.get("indices")
    max_new = max(16, min(320, int(data.get("max_new_tokens", 160))))
    temp = max(0.0, min(2.0, float(data.get("temperature", 0.75))))
    top_p = max(0.05, min(1.0, float(data.get("top_p", 0.90))))
    t0 = time.time()
    with STATE.busy(), STATE.lock:
        res = run_dialogue_subset(
            m, tok, indices=indices, max_new_tokens=max_new, temperature=temp, top_p=top_p
        )
    res["elapsed_s"] = round(time.time() - t0, 2)
    return jsonify(res)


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
        with STATE.busy(), STATE.lock:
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
    with STATE.busy(), STATE.lock:
        res = run_vibe_subset(m, tok, indices=indices, max_new_tokens=max_new, include_greedy=include_greedy)
    res["elapsed_s"] = round(time.time() - t0, 2)
    return jsonify(res)


# ---------------------------------------------------------------------------
# WSGI / CLI Initialization
# ---------------------------------------------------------------------------


def _configure_runtime(
    *,
    ckpt_path: str | None = None,
    device_str: str = "auto",
    bpe_path: str | None = None,
    dtype_str: str | None = None,
    autoload: bool | None = None,
) -> None:
    cpu_threads = _env_int("PAPOTE_CPU_THREADS", 0)
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)

    weights_dir().mkdir(parents=True, exist_ok=True)
    if data_dir() is not None:
        assets_dir().mkdir(parents=True, exist_ok=True)
        generations_dir().mkdir(parents=True, exist_ok=True)

    STATE.idle_timeout_s = max(0, _env_int("PAPOTE_IDLE_UNLOAD_SECONDS", 600))
    STATE.start_watchdog()

    if autoload is None:
        autoload = _env_bool("PAPOTE_AUTOLOAD", data_dir() is None)

    include_local = data_dir() is None
    if ckpt_path is None:
        found = discover_checkpoints(".", include_local_dirs=include_local)
        if found:
            ckpt_path = found[0]["path"]

    if ckpt_path is not None:
        if autoload:
            try:
                info = STATE.load_from_path(
                    ckpt_path, device_str=device_str, bpe_path=bpe_path, dtype_str=dtype_str
                )
                print(
                    f"[Papote Inspector] Loaded {info['ckpt_name']} ({info['model_spec']}, "
                    f"{info['params_total_m']}M tot / {info['params_backbone_m']}M bb, {info['dtype']}) on {info['device']}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[Papote Inspector] Startup load skipped ({exc}); standing by.", flush=True)
                STATE.set_standby(ckpt_path, device_str=device_str, dtype_str=dtype_str, bpe_path=bpe_path)
        else:
            STATE.set_standby(ckpt_path, device_str=device_str, dtype_str=dtype_str, bpe_path=bpe_path)
            print(
                f"[Papote Inspector] Cold standby ready for {Path(ckpt_path).name} "
                f"(0 MB weights loaded; auto-wakes on first request, idle unload={STATE.idle_timeout_s}s).",
                flush=True,
            )
    else:
        print(
            f"[Papote Inspector] Started with no checkpoints yet (upload via Weights Manager; idle unload={STATE.idle_timeout_s}s).",
            flush=True,
        )


def create_app() -> Flask:
    """WSGI factory for production servers (e.g. ``gunicorn -w 1 --threads 8 'papote.server:create_app()'``)."""
    _configure_runtime()
    return app


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Papote Model Inspector web workbench.")
    ap.add_argument("ckpt", nargs="?", default=None, help="Optional checkpoint path (.safetensors, .pt, or .pth)")
    ap.add_argument("--ckpt", dest="ckpt_flag", default=None, help="Optional checkpoint path flag")
    ap.add_argument("--bpe", default=None, help="Optional BPE path override")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "cpu-bf16", "cuda-bf16"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16"], help="Weight dtype ('bf16' halves RAM/VRAM)")
    ap.add_argument("--idle-unload", type=int, default=None, help="Auto-unload after N idle seconds (0 disables)")
    ap.add_argument("--cold", action="store_true", help="Start in cold standby without loading weights until first request")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    if args.idle_unload is not None:
        os.environ["PAPOTE_IDLE_UNLOAD_SECONDS"] = str(args.idle_unload)

    _configure_runtime(
        ckpt_path=args.ckpt_flag or args.ckpt,
        device_str=args.device,
        bpe_path=args.bpe,
        dtype_str=args.dtype,
        autoload=False if args.cold else (True if (args.ckpt_flag or args.ckpt) else None),
    )
    print(f"[Papote Inspector] Open http://localhost:{args.port}", flush=True)
    socketio.run(app, debug=args.debug, host=args.host, port=args.port, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
