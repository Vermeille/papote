"""Canonical Papote model & checkpoint naming and symlink registry.

Canonical format:
    ``<arch>-L<layers>-d<width>-v<gen>-<tokens>toks-<stage>``

Examples:
    - ``santa-L8-d768-v2-1.56Btoks-WS``
    - ``santa-L8-d768-v2-1.56Btoks-SWA``
    - ``santa-L8-d768-v2-1.68Btoks-WSD``
    - ``santa-L8-d768-v2-1.68Btoks-post``
    - ``santa-L8-d1024-v3-1.73Btoks-WS``
    - ``santa-L8-d1024-v3-1.76Btoks-WSD-pilot``

Pipeline stage order:
    ``WS`` -> ``SWA`` -> ``WSD`` -> ``post`` (or experiment tags like ``soup``,
    ``chat``, ``think``, ``groupchat``, ``quietstar``).
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

import torch

from model_specs.fim import list_models

CANONICAL_STAGE_ORDER = ("WS", "SWA", "WSD", "post")
KNOWN_STAGE_PREFIXES = (
    "WS",
    "SWA",
    "WSD",
    "post",
    "chat",
    "think",
    "soup",
    "realchat",
    "bind",
    "groupchat",
    "quietstar",
)

_NAME_RE = re.compile(
    r"^(?P<arch>[a-z][a-z0-9_]*)"
    r"-L(?P<layers>\d+)"
    r"-d(?P<width>\d+)"
    r"-v(?P<gen>\d+)"
    r"-(?P<tokens>\d+(?:\.\d+)?[kMBT])toks"
    r"-(?P<stage>[A-Za-z][A-Za-z0-9_-]*)$"
)

_TOKENS_RE = re.compile(r"^(?P<val>\d+(?:\.\d+)?)(?P<unit>[kMBT])$")
_UNIT_SCALE = {"k": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def format_tokens_label(tokens: int | float | str) -> str:
    """Format a token count as a compact canonical label (e.g. ``971M``, ``1.73B``)."""
    if isinstance(tokens, str):
        s = tokens.strip()
        if s.endswith("toks"):
            s = s[:-4]
        if _TOKENS_RE.match(s):
            return s
        n = float(s)
    else:
        n = float(tokens)
    if n < 0:
        raise ValueError(f"Token count must be non-negative, got {tokens!r}")
    if n >= 1e12:
        val = n / 1e12
        s = f"{val:.2f}".rstrip("0").rstrip(".")
        return f"{s}T"
    if n >= 1e9:
        val = n / 1e9
        s = f"{val:.2f}".rstrip("0").rstrip(".")
        return f"{s}B"
    if n >= 1e6:
        val = n / 1e6
        s = f"{round(val):.0f}" if val >= 100 else f"{val:.1f}".rstrip("0").rstrip(".")
        return f"{s}M"
    if n >= 1e3:
        val = n / 1e3
        s = f"{round(val):.0f}" if val >= 100 else f"{val:.1f}".rstrip("0").rstrip(".")
        return f"{s}k"
    return f"{int(round(n))}k" if n == 0 else f"{n / 1e3:.3f}k"


def parse_tokens_label(label: str) -> int:
    """Convert a token label like ``1.73B`` or ``971M`` into an integer token count."""
    s = label.strip()
    if s.endswith("toks"):
        s = s[:-4]
    m = _TOKENS_RE.match(s)
    if not m:
        raise ValueError(f"Invalid token label {label!r}; expected e.g. '971M' or '1.73B'")
    return int(round(float(m.group("val")) * _UNIT_SCALE[m.group("unit")]))


def canonical_model_name(
    *,
    arch: str = "santa",
    num_layers: int,
    hidden_size: int,
    gen: int,
    tokens: int | float | str,
    stage: str,
) -> str:
    """Build and validate a canonical ``<arch>-L<L>-d<D>-v<gen>-<tokens>toks-<stage>`` name."""
    arch_clean = arch.strip().lower()
    if not re.match(r"^[a-z][a-z0-9_]*$", arch_clean):
        raise ValueError(f"Invalid arch {arch!r}")
    if int(num_layers) <= 0 or int(hidden_size) <= 0 or int(gen) <= 0:
        raise ValueError(
            f"Expected positive layers/width/gen, got L={num_layers}, d={hidden_size}, v={gen}"
        )
    stage_clean = stage.strip()
    if not re.match(r"^[A-Za-z][A-Za-z0-9_-]*$", stage_clean):
        raise ValueError(f"Invalid stage {stage!r}")
    tok_lbl = format_tokens_label(tokens)
    name = f"{arch_clean}-L{int(num_layers)}-d{int(hidden_size)}-v{int(gen)}-{tok_lbl}toks-{stage_clean}"
    parse_canonical_name(name)
    return name


def parse_canonical_name(name: str) -> dict[str, Any]:
    """Parse a canonical model/checkpoint name (stripping any file extension)."""
    stem = Path(name).name
    for ext in (".safetensors", ".pth", ".pt"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    m = _NAME_RE.match(stem)
    if not m:
        raise ValueError(
            f"Name {name!r} does not match '<arch>-L<layers>-d<width>-v<gen>-<tokens>toks-<stage>'"
        )
    return {
        "name": stem,
        "arch": m.group("arch"),
        "num_layers": int(m.group("layers")),
        "hidden_size": int(m.group("width")),
        "gen": int(m.group("gen")),
        "tokens_label": m.group("tokens"),
        "tokens": parse_tokens_label(m.group("tokens")),
        "stage": m.group("stage"),
    }


def name_from_spec(
    spec_name: str,
    *,
    gen: int,
    tokens: int | float | str,
    stage: str,
    arch: str | None = None,
) -> str:
    """Construct a canonical name directly from a model spec in ``model_specs.fim``."""
    specs = list_models()
    if spec_name not in specs:
        raise KeyError(f"Unknown model spec {spec_name!r}; known: {sorted(specs)}")
    cfg = specs[spec_name]
    eff_arch = arch or spec_name.split("-")[0]
    return canonical_model_name(
        arch=eff_arch,
        num_layers=int(cfg["num_layers"]),
        hidden_size=int(cfg["hidden_size"]),
        gen=gen,
        tokens=tokens,
        stage=stage,
    )


def inspect_checkpoint_shape(path: str | Path) -> tuple[int, int]:
    """Return ``(num_layers, hidden_size)`` from a Papote checkpoint without building the model."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg")
    if isinstance(cfg, dict) and "num_layers" in cfg and "hidden_size" in cfg:
        return int(cfg["num_layers"]), int(cfg["hidden_size"])
    sd = ck.get("model") if "model" in ck else ck.get("state_dict")
    if not isinstance(sd, dict):
        raise ValueError(f"Checkpoint {path} has neither 'model' nor 'state_dict'")
    layer_ids: set[int] = set()
    hidden_size: int | None = None
    for k, v in sd.items():
        clean = k.replace("_orig_mod.", "")
        if clean.endswith("token_embedding.token_embedding.weight") and v.ndim == 2:
            hidden_size = int(v.shape[1])
        m = re.search(r"transformer_blocks\.(\d+)\.", clean)
        if m:
            layer_ids.add(int(m.group(1)))
    if hidden_size is None or not layer_ids:
        raise ValueError(f"Could not infer (num_layers, hidden_size) from {path}")
    return max(layer_ids) + 1, hidden_size


def name_from_checkpoint(
    path: str | Path,
    *,
    gen: int,
    tokens: int | float | str,
    stage: str,
    arch: str = "santa",
) -> str:
    """Infer ``(num_layers, hidden_size)`` from ``path`` and return its canonical name."""
    num_layers, hidden_size = inspect_checkpoint_shape(path)
    return canonical_model_name(
        arch=arch,
        num_layers=num_layers,
        hidden_size=hidden_size,
        gen=gen,
        tokens=tokens,
        stage=stage,
    )


def link_canonical_checkpoint(
    target: str | Path,
    canonical_name: str,
    *,
    models_dir: str | Path = Path("generated/models"),
) -> Path:
    """Create or update a relative symlink ``<models_dir>/<canonical_name><ext> -> target``."""
    parse_canonical_name(canonical_name)
    src = Path(target).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint target does not exist: {target}")
    ext = src.suffix or ".pt"
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    link_path = out_dir / f"{canonical_name}{ext}"
    rel_target = os.path.relpath(src, start=out_dir.resolve())
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    link_path.symlink_to(rel_target)
    return link_path


# Known historical checkpoints in local `generated/` mapped to canonical names.
KNOWN_LOCAL_LINEAGE: list[tuple[str, str]] = [
    ("santa-L8-d768-v1-971Mtoks-WS", "generated/santa_m/ckpts/santa_m_wide_ws_971m_full.pt"),
    ("santa-L8-d768-v1-971Mtoks-SWA", "generated/santa_m/ckpts/santa_m_wide_swa10_ws_bf16.pt"),
    ("santa-L8-d768-v1-1.13Btoks-WSD", "generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt"),
    ("santa-L8-d768-v2-1.56Btoks-WS", "generated/santa_m_v2/ckpts/santa_m_v2_ws_1561m_full.pt"),
    ("santa-L8-d768-v2-1.56Btoks-SWA", "generated/santa_m_v2/ckpts/santa_m_v2_ws_swa10_1561m_bf16.pt"),
    ("santa-L8-d768-v2-1.68Btoks-WSD", "generated/santa_m_v2/ckpts/santa_m_v2_1679m_knorm_endSWA4_bf16.pt"),
    ("santa-L8-d768-v2-1.68Btoks-realchat", "generated/santa_m_v2/ckpts/santa_m_v2_realchat_mid_bf16.pt"),
    ("santa-L8-d768-v2-1.68Btoks-bind", "generated/santa_m_v2/ckpts/santa_m_v2_bind_bf16.pt"),
    ("santa-L8-d768-v2-1.68Btoks-soup", "generated/santa_m_v2/ckpts/santa_m_v2_soup_bf16.pt"),
    ("santa-L8-d768-v2-1.68Btoks-post", "generated/santa_m_v2/ckpts/papote_v2_chat_think_dpo_bf16.pt"),
    ("santa-L8-d768-v2-1.68Btoks-groupchat", "generated/santa_m_v2/ckpts/papote_v2_groupchat_bf16.pt"),
    ("santa-L8-d768-v2-1.68Btoks-quietstar", "generated/santa_m_v2/ckpts/papote_v2_turbo_quietstar_bf16.pt"),
    ("santa-L8-d1024-v3-1.73Btoks-WS", "generated/santa_w1024/ckpts/santa_w1024_ws_latest_full.pt"),
    ("santa-L8-d1024-v3-1.73Btoks-SWA", "generated/santa_w1024/ckpts/santa_w1024_ws_swa4_164m_bf16.pt"),
    ("santa-L8-d1024-v3-1.76Btoks-WSD-pilot", "generated/santa_w1024/ckpts/santa_w1024_pilot_clean_endSWA4_bf16.pt"),
]


def sync_known_symlinks(models_dir: str | Path = Path("generated/models")) -> list[tuple[str, Path]]:
    """Create canonical symlinks for all present checkpoints in ``KNOWN_LOCAL_LINEAGE``."""
    created: list[tuple[str, Path]] = []
    for cname, rel in KNOWN_LOCAL_LINEAGE:
        p = Path(rel)
        if p.is_file():
            created.append((cname, link_canonical_checkpoint(p, cname, models_dir=models_dir)))
    return created


def main() -> None:
    ap = argparse.ArgumentParser(description="Canonical Papote model naming & symlink manager.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fmt = sub.add_parser("format", help="Format a canonical model name from spec or shape")
    p_fmt.add_argument("--spec", default=None, help="Model spec in model_specs/fim.py")
    p_fmt.add_argument("--arch", default="santa")
    p_fmt.add_argument("--layers", type=int, default=None)
    p_fmt.add_argument("--width", type=int, default=None)
    p_fmt.add_argument("--gen", type=int, required=True)
    p_fmt.add_argument("--tokens", required=True, help="Token budget (e.g. 1.73B, 971M, or int)")
    p_fmt.add_argument("--stage", required=True, help="Pipeline stage (WS, SWA, WSD, post, ...)")

    p_parse = sub.add_parser("parse", help="Validate and parse a canonical model name")
    p_parse.add_argument("name")

    p_sync = sub.add_parser("sync-links", help="Sync canonical symlinks into generated/models/")
    p_sync.add_argument("--models-dir", default="generated/models")

    p_link = sub.add_parser("link", help="Symlink a specific checkpoint under its canonical name")
    p_link.add_argument("checkpoint")
    p_link.add_argument("--gen", type=int, required=True)
    p_link.add_argument("--tokens", required=True)
    p_link.add_argument("--stage", required=True)
    p_link.add_argument("--arch", default="santa")
    p_link.add_argument("--models-dir", default="generated/models")

    args = ap.parse_args()
    if args.cmd == "format":
        if args.spec:
            print(name_from_spec(args.spec, gen=args.gen, tokens=args.tokens, stage=args.stage, arch=args.arch))
        else:
            if args.layers is None or args.width is None:
                ap.error("Provide --spec or both --layers and --width")
            print(
                canonical_model_name(
                    arch=args.arch,
                    num_layers=args.layers,
                    hidden_size=args.width,
                    gen=args.gen,
                    tokens=args.tokens,
                    stage=args.stage,
                )
            )
    elif args.cmd == "parse":
        print(parse_canonical_name(args.name))
    elif args.cmd == "sync-links":
        created = sync_known_symlinks(args.models_dir)
        for cname, lp in created:
            print(f"{cname:42s} -> {lp}")
        print(f"Synced {len(created)} canonical symlinks in {args.models_dir}")
    elif args.cmd == "link":
        cname = name_from_checkpoint(
            args.checkpoint,
            gen=args.gen,
            tokens=args.tokens,
            stage=args.stage,
            arch=args.arch,
        )
        lp = link_canonical_checkpoint(args.checkpoint, cname, models_dir=args.models_dir)
        print(f"{cname} -> {lp}")


if __name__ == "__main__":
    main()
