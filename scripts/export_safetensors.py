"""Export any Papote ``.pt`` / ``.pth`` checkpoint to a self-contained ``.safetensors`` file.

Embeds architecture config, training metadata, and compressed BPE tokenizer in
the safetensors JSON header so the resulting single file is zero-pickle,
OS-mmappable, and immediately loadable on a fresh Papote Inspector instance.

Examples:
  # Convert locally (default bfloat16)
  uv run python scripts/export_safetensors.py \
      generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt

  # Convert and push straight to a deployed Papote Inspector
  uv run python scripts/export_safetensors.py \
      generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt \
      --push https://papote.vermeille.fr --token "$PAPOTE_ADMIN_TOKEN"
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.parse
import urllib.request

import torch

from papote.model import convert_checkpoint_to_safetensors


def _upload_file(file_path: Path, base_url: str, token: str | None) -> str:
    url = base_url.rstrip("/") + "/api/weights/upload?filename=" + urllib.parse.quote(file_path.name)
    size = file_path.stat().st_size

    def _iter_chunks():
        with open(file_path, "rb") as f:
            while True:
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                yield buf

    headers = {
        "Content-Type": "application/octet-stream",
        "Content-Length": str(size),
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, data=_iter_chunks(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=600) as resp:
        return resp.read().decode("utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export a Papote checkpoint to self-contained .safetensors.")
    ap.add_argument("src", help="Input .pt or .pth checkpoint path")
    ap.add_argument("-o", "--out", default=None, help="Output .safetensors path (defaults next to input)")
    ap.add_argument("--bpe", default=None, help="Optional BPE tokenizer JSON path override")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "native"], help="Target weight dtype")
    ap.add_argument("--push", default=None, help="Optional Inspector base URL (e.g. https://papote.vermeille.fr)")
    ap.add_argument("--token", default=None, help="Admin token for --push (or PAPOTE_ADMIN_TOKEN env var)")
    args = ap.parse_args(argv)

    src = Path(args.src)
    if not src.is_file():
        print(f"Error: input not found: {src}", file=sys.stderr)
        return 1

    dst = Path(args.out) if args.out else src.with_suffix(".safetensors")
    dtype_map = {"bf16": torch.bfloat16, "fp32": torch.float32, "native": None}
    meta = convert_checkpoint_to_safetensors(src, dst, bpe_path=args.bpe, dtype=dtype_map[args.dtype])
    size_mb = dst.stat().st_size / (1024 * 1024)
    print(
        f"Exported {dst} ({size_mb:.1f} MB) · spec={meta.get('model_spec')} "
        f"params={meta.get('params_total_m')}M ctx={meta.get('context_size')} "
        f"dtype={meta.get('dtype')} bpe_embedded={meta.get('has_bpe')}"
    )

    if args.push:
        import os

        token = args.token or os.environ.get("PAPOTE_ADMIN_TOKEN")
        print(f"Uploading {dst.name} to {args.push} ...")
        resp = _upload_file(dst, args.push, token)
        print(f"Server response: {resp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
