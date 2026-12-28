"""Canonical Papote end-to-end training & post-training pipeline.

Codifies the canonical Papote stage progression and naming standard:

    ``<arch>-L<layers>-d<width>-v<gen>-<tokens>toks-<stage>``

    [optional grow from prior single FP32 WS]
      -> WS   (constant high-LR pretrain, Muon+AdamW, z_loss=1e-4)
      -> SWA  (rolling checkpoint average over late WS snapshots)
      -> WSD  (cosine decay from SWA, z_loss=1e-4, endSWA4)
      -> eval (locked EV512 + EV2048 clean3/unique2 bootstrap + Soul + CHAR 80 + Dialogue)
      -> post (WSD -> realchat + bind -> task-vector soup -> ChatML+--think SFT -> DPO)

Provides:
  - ``build_pipeline_plan``: generates every canonical output path, command, and gate.
  - ``merge_task_vector_soup``: canonical ``M_base + sum_i alpha_i * (M_i - M_base)`` merge
    preserving ``*.inv_freq`` in ``float32``.
  - CLI subcommands: ``plan``, ``run``, and ``soup``.
"""

from __future__ import annotations

import argparse
import dataclasses
import shlex
import subprocess
import sys
from pathlib import Path

import torch

from model_specs.fim import list_models
from papote.naming import canonical_model_name, link_canonical_checkpoint
from papote.train import atomic_torch_save

# Canonical hyperparameters verified on RTX 4060 Ti (SM89, 8 GiB VRAM)
CANONICAL_Z_LOSS = 1e-4
CANONICAL_DECAY_START_FRAC = 0.16
CANONICAL_DECAY_FLOOR_FRAC = 0.03
CANONICAL_DECAY_WARMUP_OPT_STEPS = 100
CANONICAL_END_SWA = 4


@dataclasses.dataclass
class StagePlan:
    stage: str
    canonical_name: str
    output_path: str
    command: list[str]
    notes: str = ""


@dataclasses.dataclass
class PipelineConfig:
    spec: str
    gen: int
    ws_tokens: str
    wsd_tokens: str
    data: str
    arch: str = "santa"
    ctx: int = 2048
    rope_base: float = 20000.0
    batch_size: int = 2
    global_batch_size: int = 16_384
    lr_scale: float = 0.80
    ws_opt_steps: int = 10_000
    swa_last_n: int = 4
    decay_opt_steps: int = 6_000
    decay_curriculum: str = "none"
    z_loss: float = CANONICAL_Z_LOSS
    decay_start_frac: float = CANONICAL_DECAY_START_FRAC
    decay_floor_frac: float = CANONICAL_DECAY_FLOOR_FRAC
    decay_warmup_opt_steps: int = CANONICAL_DECAY_WARMUP_OPT_STEPS
    end_swa: int = CANONICAL_END_SWA
    bpe: str = "benchmarks/assets/general_16k_bpe.json"
    eval_pt: str = "benchmarks/assets/eval512_balanced.pt"
    grow_from_ws: str | None = None
    grow_init_tokens: str | None = None
    resume_ws: str | None = None
    shard_start_chunk: int = 0
    work_dir: str | None = None
    models_dir: str = "generated/models"
    post_stage: str = "post"
    post_sft_jsonl: str | None = None
    post_dpo_jsonl: str | None = None


def build_pipeline_plan(cfg: PipelineConfig, *, python_bin: str | None = None) -> list[StagePlan]:
    """Construct the ordered canonical stage plan (grow -> WS -> SWA -> WSD -> eval)."""
    specs = list_models()
    if cfg.spec not in specs:
        raise KeyError(f"Unknown model spec {cfg.spec!r}; known: {sorted(specs)}")
    mcfg = specs[cfg.spec]
    layers = int(mcfg["num_layers"])
    width = int(mcfg["hidden_size"])
    py = python_bin or sys.executable

    ws_name = canonical_model_name(
        arch=cfg.arch, num_layers=layers, hidden_size=width, gen=cfg.gen, tokens=cfg.ws_tokens, stage="WS"
    )
    swa_name = canonical_model_name(
        arch=cfg.arch, num_layers=layers, hidden_size=width, gen=cfg.gen, tokens=cfg.ws_tokens, stage="SWA"
    )
    wsd_name = canonical_model_name(
        arch=cfg.arch, num_layers=layers, hidden_size=width, gen=cfg.gen, tokens=cfg.wsd_tokens, stage="WSD"
    )
    post_name = canonical_model_name(
        arch=cfg.arch, num_layers=layers, hidden_size=width, gen=cfg.gen, tokens=cfg.wsd_tokens, stage=cfg.post_stage
    )

    root = Path(cfg.work_dir or f"generated/{cfg.arch}_L{layers}_d{width}_v{cfg.gen}")
    ckpts_dir = root / "ckpts"
    ws_dir = root / "ws"
    wsd_dir = root / "wsd"
    swa_path = ckpts_dir / f"{swa_name}.pt"
    wsd_final_path = wsd_dir / f"ckpt_endSWA{cfg.end_swa}_bf16.pt"

    stages: list[StagePlan] = []
    ws_pretrained = None

    if cfg.grow_from_ws is not None:
        init_toks = cfg.grow_init_tokens or cfg.ws_tokens
        init_name = canonical_model_name(
            arch=cfg.arch,
            num_layers=layers,
            hidden_size=width,
            gen=cfg.gen,
            tokens=init_toks,
            stage="WS-init",
        )
        grown_path = ckpts_dir / f"{init_name}.pt"
        ws_pretrained = str(grown_path)
        stages.append(
            StagePlan(
                stage="grow",
                canonical_name=init_name,
                output_path=str(grown_path),
                command=[
                    py,
                    "-m",
                    "papote.grow",
                    "width",
                    "--src",
                    cfg.grow_from_ws,
                    "--target-spec",
                    cfg.spec,
                    "--ctx",
                    str(cfg.ctx),
                    "--rope-base",
                    str(cfg.rope_base),
                    "-o",
                    str(grown_path),
                ],
                notes="Orthogonal-Dual width expansion from single un-averaged FP32 WS stem",
            )
        )

    ws_cmd = [
        py,
        "-m",
        "papote.train",
        "--model",
        cfg.spec,
        "--data",
        cfg.data,
        "--bpe",
        cfg.bpe,
        "--ctx",
        str(cfg.ctx),
        "--rope-base",
        str(cfg.rope_base),
        "--batch-size",
        str(cfg.batch_size),
        "--global-batch-size",
        str(cfg.global_batch_size),
        "--lr-scale",
        str(cfg.lr_scale),
        "--schedule",
        "wsd",
        "--phase",
        "ws",
        "--max-opt-steps",
        str(cfg.ws_opt_steps),
        "--z-loss",
        str(cfg.z_loss),
        "--shard-start-chunk",
        str(cfg.shard_start_chunk),
        "--test-dir",
        cfg.eval_pt,
        "--output-dir",
        str(ws_dir),
        "--save-bf16",
    ]
    if cfg.resume_ws:
        ws_cmd.extend(["--resume", cfg.resume_ws])
    elif ws_pretrained:
        ws_cmd.extend(["--pretrained", ws_pretrained])

    stages.append(
        StagePlan(
            stage="ws",
            canonical_name=ws_name,
            output_path=str(ws_dir / "ckpt_latest.pth"),
            command=ws_cmd,
            notes="Constant high-LR WS pretraining trunk (resumable & branchable)",
        )
    )

    stages.append(
        StagePlan(
            stage="swa",
            canonical_name=swa_name,
            output_path=str(swa_path),
            command=[
                py,
                "-m",
                "papote.swa",
                str(ws_dir),
                "--last",
                str(cfg.swa_last_n),
                "--mode",
                "weights_only",
                "-o",
                str(swa_path),
            ],
            notes=f"Average last {cfg.swa_last_n} WS snapshots (preserves FP32 inv_freq)",
        )
    )

    accum = max(1, int(round(cfg.global_batch_size / (cfg.batch_size * cfg.ctx))))
    decay_microbatches = int(cfg.decay_opt_steps) * accum
    decay_warmup_microbatches = int(cfg.decay_warmup_opt_steps) * accum
    wsd_shard_start = int(cfg.shard_start_chunk) + int(cfg.ws_opt_steps) * accum * int(cfg.batch_size)

    wsd_cmd = [
        py,
        "-m",
        "papote.train",
        "--model",
        cfg.spec,
        "--pretrained",
        str(swa_path),
        "--data",
        cfg.data,
        "--bpe",
        cfg.bpe,
        "--ctx",
        str(cfg.ctx),
        "--rope-base",
        str(cfg.rope_base),
        "--batch-size",
        str(cfg.batch_size),
        "--global-batch-size",
        str(cfg.global_batch_size),
        "--lr-scale",
        str(cfg.lr_scale),
        "--schedule",
        "wsd",
        "--phase",
        "decay",
        "--decay-iters",
        str(decay_microbatches),
        "--decay-warmup-iters",
        str(decay_warmup_microbatches),
        "--decay-start-frac",
        str(cfg.decay_start_frac),
        "--decay-floor-frac",
        str(cfg.decay_floor_frac),
        "--decay-curriculum",
        cfg.decay_curriculum,
        "--z-loss",
        str(cfg.z_loss),
        "--shard-start-chunk",
        str(wsd_shard_start),
        "--end-swa",
        str(cfg.end_swa),
        "--save-bf16",
        "--test-dir",
        cfg.eval_pt,
        "--output-dir",
        str(wsd_dir),
    ]
    stages.append(
        StagePlan(
            stage="wsd",
            canonical_name=wsd_name,
            output_path=str(wsd_final_path),
            command=wsd_cmd,
            notes=(
                f"Cosine decay ({cfg.decay_opt_steps} opt steps = {decay_microbatches} mb, accum={accum}) "
                f"from SWA with z_loss={cfg.z_loss} + endSWA{cfg.end_swa}"
            ),
        )
    )

    stages.append(
        StagePlan(
            stage="eval",
            canonical_name=wsd_name,
            output_path=str(root / f"{wsd_name}_eval.json"),
            command=[
                py,
                "-m",
                "papote.eval",
                "--ckpt",
                str(wsd_final_path),
            ],
            notes="Locked EV512 + EV2048 clean3/unique2 + calibration (T*, gap) gate",
        )
    )

    stages.append(
        StagePlan(
            stage="probe",
            canonical_name=wsd_name,
            output_path=str(root / f"{wsd_name}_probe.txt"),
            command=[
                py,
                "-m",
                "papote.probe",
                "--ckpt",
                str(wsd_final_path),
                "--mode",
                "all",
            ],
            notes="Chat-readiness gate: Soul Probes v2 (40) + CHAR 80 (2x2) + 8 Vibe + 8 Dialogue rollouts",
        )
    )

    post_sft_out = ckpts_dir / f"{post_name}_sft.pt"
    post_final_out = ckpts_dir / f"{post_name}.pt"
    post_data = cfg.post_sft_jsonl or "generated/santa_m_v2/train_think_bidir_v2.jsonl"
    post_cmd = [
        py,
        "-m",
        "papote.posttrain",
        "sft",
        "--base",
        str(wsd_final_path),
        "--data",
        post_data,
        "--thought-weight",
        "1.0",
        "--z-loss",
        str(cfg.z_loss),
        "-o",
        str(post_sft_out if cfg.post_dpo_jsonl else post_final_out),
    ]
    stages.append(
        StagePlan(
            stage="post",
            canonical_name=post_name,
            output_path=str(post_final_out),
            command=post_cmd,
            notes=(
                "Canonical post-training (papote.posttrain sft/dpo + papote.pipeline soup): "
                "WSD -> [optional realchat+bind soup] -> ChatML+--think SFT (thought_weight=1.0) -> <|ETX|>-safe DPO"
            ),
        )
    )

    return stages


def merge_task_vector_soup(
    base_ckpt: str | Path,
    branches: list[tuple[str | Path, float]],
    output_path: str | Path,
    *,
    bf16: bool = True,
) -> dict:
    """Compute ``M_base + sum_i alpha_i * (M_i - M_base)`` preserving FP32 ``*.inv_freq``.

    Canonical Stage 3C merge (e.g. ``M_WSD + 0.50 * dRealChat + 0.95 * dBind``).
    """
    if not branches:
        raise ValueError("Expected at least one (branch_ckpt, alpha) pair")

    base_ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    sd_key = "model" if "model" in base_ck else "state_dict"
    base_raw = base_ck[sd_key]
    norm_to_orig = {k.replace("_orig_mod.", ""): k for k in base_raw}
    base_fp32 = {
        nk: (base_raw[ok].detach().float().clone() if base_raw[ok].is_floating_point() else base_raw[ok].detach().clone())
        for nk, ok in norm_to_orig.items()
    }
    acc = {k: v.clone() for k, v in base_fp32.items()}

    branch_meta = []
    for b_path, alpha in branches:
        b_ck = torch.load(b_path, map_location="cpu", weights_only=False)
        b_sd_key = "model" if "model" in b_ck else "state_dict"
        b_norm = {k.replace("_orig_mod.", ""): v for k, v in b_ck[b_sd_key].items()}
        if set(b_norm.keys()) != set(base_fp32.keys()):
            raise ValueError(f"Branch checkpoint {b_path} keys do not match base {base_ckpt}")
        for nk, b_val in b_norm.items():
            if base_fp32[nk].is_floating_point() and not nk.endswith(".inv_freq"):
                acc[nk].add_(b_val.detach().float() - base_fp32[nk], alpha=float(alpha))
        branch_meta.append({"path": str(b_path), "alpha": float(alpha)})
        del b_ck

    out_sd = {}
    for nk, ok in norm_to_orig.items():
        t = acc[nk]
        if t.is_floating_point():
            if nk.endswith(".inv_freq") or not bf16:
                out_sd[ok] = t.float()
            else:
                out_sd[ok] = t.to(torch.bfloat16)
        else:
            out_sd[ok] = t

    out_payload = {k: v for k, v in base_ck.items() if k != sd_key}
    out_payload[sd_key] = out_sd
    out_payload["soup_base"] = str(base_ckpt)
    out_payload["soup_branches"] = branch_meta

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(out_payload, out_p)
    return {"output": str(out_p), "base": str(base_ckpt), "branches": branch_meta}


def format_plan(stages: list[StagePlan]) -> str:
    """Render a human-readable pipeline summary with exact shell commands."""
    lines = ["=== CANONICAL PAPOTE PIPELINE PLAN (WS -> SWA -> WSD -> post) ==="]
    for idx, st in enumerate(stages, 1):
        cmd_str = " ".join(shlex.quote(tok) for tok in st.command)
        lines.append(f"\n[{idx}] Stage: {st.stage.upper()}  ->  {st.canonical_name}")
        lines.append(f"    Output: {st.output_path}")
        if st.notes:
            lines.append(f"    Notes : {st.notes}")
        lines.append(f"    Cmd   : {cmd_str}")
    return "\n".join(lines)


def _add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spec", required=True, help="Model spec in model_specs/fim.py (e.g. santa-l-wide)")
    p.add_argument("--arch", default="santa")
    p.add_argument("--gen", type=int, required=True, help="Monotonic lineage generation (e.g. 3)")
    p.add_argument("--ws-tokens", required=True, help="Cumulative WS token target (e.g. 2.5B)")
    p.add_argument("--wsd-tokens", required=True, help="Cumulative WSD token target (e.g. 2.6B)")
    p.add_argument("--data", required=True, help="Pre-tokenized .u16 shard path")
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--rope-base", type=float, default=20000.0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--global-batch-size", type=int, default=16_384)
    p.add_argument("--lr-scale", type=float, default=0.80)
    p.add_argument("--ws-opt-steps", type=int, default=10_000)
    p.add_argument("--swa-last-n", type=int, default=4)
    p.add_argument("--decay-opt-steps", type=int, default=6_000)
    p.add_argument("--decay-warmup-opt-steps", type=int, default=CANONICAL_DECAY_WARMUP_OPT_STEPS)
    p.add_argument("--decay-curriculum", default="none", choices=["none", "h2e", "h2e-bpb"])
    p.add_argument("--z-loss", type=float, default=CANONICAL_Z_LOSS)
    p.add_argument("--end-swa", type=int, default=CANONICAL_END_SWA)
    p.add_argument("--grow-from-ws", default=None, help="Optional prior single FP32 WS ckpt to widen from")
    p.add_argument("--grow-init-tokens", default=None)
    p.add_argument("--resume-ws", default=None, help="Optional WS ckpt to resume")
    p.add_argument("--shard-start-chunk", type=int, default=0)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--models-dir", default="generated/models")
    p.add_argument("--post-stage", default="post")
    p.add_argument("--post-sft-jsonl", default=None)
    p.add_argument("--post-dpo-jsonl", default=None)


def _cfg_from_args(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        spec=args.spec,
        arch=args.arch,
        gen=args.gen,
        ws_tokens=args.ws_tokens,
        wsd_tokens=args.wsd_tokens,
        data=args.data,
        ctx=args.ctx,
        rope_base=args.rope_base,
        batch_size=args.batch_size,
        global_batch_size=args.global_batch_size,
        lr_scale=args.lr_scale,
        ws_opt_steps=args.ws_opt_steps,
        swa_last_n=args.swa_last_n,
        decay_opt_steps=args.decay_opt_steps,
        decay_warmup_opt_steps=args.decay_warmup_opt_steps,
        decay_curriculum=args.decay_curriculum,
        z_loss=args.z_loss,
        end_swa=args.end_swa,
        grow_from_ws=args.grow_from_ws,
        grow_init_tokens=args.grow_init_tokens,
        resume_ws=args.resume_ws,
        shard_start_chunk=args.shard_start_chunk,
        work_dir=args.work_dir,
        models_dir=args.models_dir,
        post_stage=args.post_stage,
        post_sft_jsonl=args.post_sft_jsonl,
        post_dpo_jsonl=args.post_dpo_jsonl,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Canonical Papote WS -> SWA -> WSD -> post pipeline CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Print canonical stage plan, checkpoint names, and commands")
    _add_plan_args(p_plan)

    p_run = sub.add_parser("run", help="Execute one or more canonical pipeline stages")
    _add_plan_args(p_run)
    p_run.add_argument(
        "--stage",
        default="all",
        choices=["grow", "ws", "swa", "wsd", "eval", "probe", "post", "all"],
        help="Stage to run (default: all)",
    )
    p_run.add_argument("--dry-run", action="store_true", help="Print commands without executing")

    p_soup = sub.add_parser("soup", help="Task-vector merge: M_base + sum_i alpha_i * (M_i - M_base)")
    p_soup.add_argument("--base", required=True, help="Base WSD checkpoint")
    p_soup.add_argument(
        "--branch",
        action="append",
        required=True,
        help="Branch spec '<ckpt_path>:<alpha>' (repeatable, e.g. realchat.pt:0.50)",
    )
    p_soup.add_argument("-o", "--out", required=True, help="Output soup checkpoint")
    p_soup.add_argument("--fp32", action="store_true", help="Save soup in FP32 instead of BF16")

    args = ap.parse_args()
    if args.cmd == "plan":
        stages = build_pipeline_plan(_cfg_from_args(args))
        print(format_plan(stages))
    elif args.cmd == "run":
        cfg = _cfg_from_args(args)
        stages = build_pipeline_plan(cfg)
        selected = stages if args.stage == "all" else [s for s in stages if s.stage == args.stage]
        if not selected:
            raise ValueError(f"Stage {args.stage!r} is not present in this pipeline plan")
        print(format_plan(selected))
        if args.dry_run:
            return
        for st in selected:
            print(f"\n>>> Running stage [{st.stage.upper()}] ({st.canonical_name})...", flush=True)
            subprocess.run(st.command, check=True)
            out_p = Path(st.output_path)
            if out_p.is_file() and st.stage in ("grow", "ws", "swa", "wsd", "post"):
                link_canonical_checkpoint(out_p, st.canonical_name, models_dir=cfg.models_dir)
    elif args.cmd == "soup":
        branches: list[tuple[str, float]] = []
        for item in args.branch:
            if ":" not in item:
                ap.error(f"Expected '<ckpt_path>:<alpha>', got {item!r}")
            path_s, alpha_s = item.rsplit(":", 1)
            branches.append((path_s, float(alpha_s)))
        res = merge_task_vector_soup(args.base, branches, args.out, bf16=not args.fp32)
        print(f"Merged task-vector soup -> {res['output']} ({len(branches)} branches)")


if __name__ == "__main__":
    main()
