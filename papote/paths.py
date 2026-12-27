"""Centralized data, weights, generations, and optional benchmark asset paths.

Allows Papote Inspector to run with zero hardcoded local data dependencies when
deployed in a container (e.g. ``PAPOTE_DATA_DIR=/data`` mounted as a persistent
volume), while staying 100% backwards-compatible with local workspace layouts.
"""

from __future__ import annotations

import os
from pathlib import Path

ASSET_SPECS: dict[str, dict[str, str]] = {
    "bpe": {
        "key": "bpe",
        "filename": "general_16k_bpe.json",
        "label": "Default 16k French BPE",
        "purpose": "Fallback tokenizer for .pt checkpoints without an embedded BPE",
        "required_for": "Legacy .pt checkpoints (self-contained .safetensors bundle their own BPE)",
    },
    "lexicon": {
        "key": "lexicon",
        "filename": "french_lexicon_4src.json",
        "label": "French Lexicon (157k words)",
        "purpose": "Computes len>=4 French non-word rate (nw4%) in Generation & Soul Probes",
        "required_for": "nw4% fluency metric (optional)",
    },
    "ev512": {
        "key": "ev512",
        "filename": "eval512_balanced.pt",
        "label": "Eval 512 Balanced Split",
        "purpose": "Locked 512-token French chunks for ev512 BPB, Residual Norms & RoPE X-Ray",
        "required_for": "Tab 5 ev512, Norms & RoPE diagnostics",
    },
    "ev2048": {
        "key": "ev2048",
        "filename": "eval2048_balanced.pt",
        "label": "Eval 2048 Balanced Split",
        "purpose": "Locked 2048-token French chunks for EV2048 BPB & calibration audit",
        "required_for": "Tab 5 EV2048 evaluation",
    },
}

REPO_ASSETS_DIR = Path("benchmarks/assets")


def data_dir() -> Path | None:
    raw = os.environ.get("PAPOTE_DATA_DIR", "").strip()
    return Path(raw) if raw else None


def weights_dir() -> Path:
    raw = os.environ.get("PAPOTE_WEIGHTS_DIR", "").strip()
    if raw:
        return Path(raw)
    base = data_dir()
    if base is not None:
        return base / "weights"
    return Path("generated") / "weights"


def assets_dir() -> Path:
    raw = os.environ.get("PAPOTE_ASSETS_DIR", "").strip()
    if raw:
        return Path(raw)
    base = data_dir()
    if base is not None:
        return base / "assets"
    return REPO_ASSETS_DIR


def generations_dir() -> Path:
    raw = os.environ.get("PAPOTE_GENERATIONS_DIR", "").strip()
    if raw:
        return Path(raw)
    base = data_dir()
    if base is not None:
        return base / "generations"
    return Path("generated")


def resolve_asset(key_or_filename: str) -> Path | None:
    """Resolve an optional benchmark/tokenizer asset from managed dir or repo assets."""
    spec = ASSET_SPECS.get(key_or_filename)
    filename = spec["filename"] if spec is not None else key_or_filename
    candidates = [assets_dir() / filename]
    repo_candidate = REPO_ASSETS_DIR / filename
    if repo_candidate not in candidates:
        candidates.append(repo_candidate)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def assets_status() -> dict[str, dict]:
    """Return availability metadata for all 4 optional benchmark/tokenizer assets."""
    managed_root = assets_dir().resolve()
    out: dict[str, dict] = {}
    for key, spec in ASSET_SPECS.items():
        found = resolve_asset(key)
        if found is not None:
            st = found.stat()
            is_managed = found.resolve().is_relative_to(managed_root)
            out[key] = {
                **spec,
                "present": True,
                "managed": is_managed,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": round(st.st_mtime, 1),
            }
        else:
            out[key] = {
                **spec,
                "present": False,
                "managed": False,
                "size_mb": None,
                "mtime": None,
            }
    return out
