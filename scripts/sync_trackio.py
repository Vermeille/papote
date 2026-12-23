"""Idempotent Trackio uploader for Papote JSONL training & decay logs.

Silently reads ``TRACKIO_SPACE_ID`` / ``TRACKIO_SERVER_URL`` and ``TRACKIO_WRITE_TOKEN``
from the environment or a ``.env`` file (never prints credentials) and syncs any
``metrics.jsonl`` or ``swa_h2e_v2_metrics.jsonl`` run to Trackio.

Example:
  uv run python scripts/sync_trackio.py \\
      --project mylm-santa-m \\
      --name santa-m-wide-swa10-h2e-v2-0p16lr \\
      --metrics-jsonl generated/santa_m/swa_h2e_v2_metrics.jsonl \\
      --kind h2e
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def load_dotenv_silent(path: Path):
    """Load key=value pairs from ``path`` into ``os.environ`` without printing anything."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _row_to_metrics(row: dict) -> tuple[int, dict[str, float]]:
    step = int(row.get("opt_step", row.get("decay_step", 0)))
    log: dict[str, float] = {}
    scalar_map = {
        "train_loss": "train/loss",
        "mean_gnorm": "train/mean_gnorm",
        "max_gnorm": "train/max_gnorm",
        "muon_lr": "train/muon_lr",
        "lr_frac": "train/lr_frac",
        "tokens_m": "train/tokens_m",
        "accepted_tokens_m": "train/accepted_tokens_m",
        "pass_rate_pct": "h2e/pass_rate_pct",
        "tok_per_s": "sys/tok_per_s",
        "eff_tok_per_s": "sys/eff_tok_per_s",
        "tflops_tot": "sys/tflops_tot",
        "cum_gpu_h": "sys/cum_gpu_h",
        "peak_vram_gb": "sys/peak_vram_gb",
    }
    for src_k, dst_k in scalar_map.items():
        if src_k in row and isinstance(row[src_k], (int, float)):
            log[dst_k] = float(row[src_k])

    for split in ("ev512", "ev2048"):
        if split in row and isinstance(row[split], dict):
            s = row[split]
            if "clean3" in s:
                log[f"{split}/clean3_bpb"] = float(s["clean3"])
            if "unique2" in s:
                log[f"{split}/unique2_bpb"] = float(s["unique2"])
            if "bpb" in s:
                log[f"{split}/all4_bpb"] = float(s["bpb"])
            for src_name, val in s.get("per_src", {}).items():
                log[f"{split}/{src_name}_bpb"] = float(val)
    return step, log


def main():
    ap = argparse.ArgumentParser(description="Upload Papote JSONL training metrics to Trackio.")
    ap.add_argument("--project", required=True, help="Trackio project name (e.g. mylm-santa-m)")
    ap.add_argument("--name", required=True, help="Trackio run name/slug")
    ap.add_argument("--metrics-jsonl", required=True, help="Path to metrics.jsonl or swa_h2e_v2_metrics.jsonl")
    ap.add_argument("--summary-json", default=None, help="Optional summary JSON for run config metadata")
    ap.add_argument("--env-file", default="../century-RL/.env", help="Optional .env path for Trackio credentials")
    ap.add_argument("--force", action="store_true", help="Re-upload even if already listed in .trackio_synced.json")
    args = ap.parse_args()

    load_dotenv_silent(Path(args.env_file))
    space = os.environ.get("TRACKIO_SPACE_ID") or os.environ.get("TRACKIO_SERVER_URL")
    tok = os.environ.get("TRACKIO_WRITE_TOKEN")
    if not space:
        raise SystemExit("TRACKIO_SPACE_ID / TRACKIO_SERVER_URL not set in environment or --env-file.")

    import trackio
    from trackio.remote_client import RemoteClient

    RemoteClient(space, write_token=tok).predict(project=args.project, api_name="/get_runs_for_project")
    print("Trackio remote preflight OK.", flush=True)

    metrics_path = Path(args.metrics_jsonl)
    synced_path = metrics_path.parent / ".trackio_synced.json"
    synced = set(json.loads(synced_path.read_text(encoding="utf-8"))) if synced_path.is_file() else set()
    key = f"{args.project}/{args.name}"
    if key in synced and not args.force:
        print(f"[SKIP] {key} already synced (pass --force to re-upload).")
        return

    cfg: dict = {}
    if args.summary_json and Path(args.summary_json).is_file():
        summary = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
        for k, v in summary.items():
            if isinstance(v, (str, int, float, bool)):
                cfg[k] = v

    rows = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    run = trackio.init(project=args.project, name=args.name, config=cfg)
    for row in rows:
        step, payload = _row_to_metrics(row)
        if payload:
            run.log(payload, step=step)
    trackio.finish()

    synced.add(key)
    synced_path.write_text(json.dumps(sorted(synced), indent=2), encoding="utf-8")
    print(f"[SYNCED] {key} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
