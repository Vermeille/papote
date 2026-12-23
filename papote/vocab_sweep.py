"""Compare BPE vocabularies with resumable, compute-budgeted successive halving."""

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import random
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from tokenizers import Tokenizer

from papote.bpe import BPE
from papote.data_utils import NFKC
from papote.model import make_transformer
from papote.utils import txt_extensions


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def split_for_digest(digest, seed):
    # Identical files stay together, including copies under different names.
    bucket = int(hashlib.sha256(f"{seed}:{digest}".encode()).hexdigest(), 16) % 100
    return "train" if bucket < 90 else "validation" if bucket < 95 else "test"


def select_documents(documents, byte_limit):
    selected, total = [], 0
    for document in documents:
        selected.append(document["path"])
        total += document["bytes"]
        if total >= byte_limit:
            break
    return selected


def prepare_manifest(args, output):
    path = output / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    root = Path(args.data).resolve()
    ignore_path = root / "ignore.txt"
    ignored = set(ignore_path.read_text().splitlines()) if ignore_path.exists() else set()
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in txt_extensions
        and p.name != "ignore.txt" and str(p) not in ignored
    )
    if not files:
        raise ValueError(f"No training documents found in {root}")
    splits = defaultdict(list)
    seen = set()
    counts = defaultdict(int)
    sizes = defaultdict(int)
    for index, source in enumerate(files):
        content = source.read_bytes()
        if not content:
            continue
        digest = hashlib.sha256(content).hexdigest()
        split = split_for_digest(digest, args.seed)
        counts[split] += 1
        sizes[split] += len(content)
        if split == "train" or digest not in seen:
            splits[split].append({"path": str(source.relative_to(root)), "bytes": len(content)})
        seen.add(digest)
        if (index + 1) % 10000 == 0:
            print(f"Hashed {index + 1}/{len(files)} documents", flush=True)
    for split, documents in splits.items():
        offset = {"train": 0, "validation": 1, "test": 2}[split]
        random.Random(args.seed + offset).shuffle(documents)
    manifest = {
        "data": str(root), "counts": dict(counts), "bytes": dict(sizes),
        "train": [item["path"] for item in splits["train"]],
        "tokenizer_train": select_documents(splits["train"], args.tokenizer_mib * 2**20),
        "validation": select_documents(splits["validation"], args.validation_mib * 2**20),
        "test": select_documents(splits["test"], args.test_mib * 2**20),
    }
    if not all(manifest[key] for key in ("train", "validation", "test")):
        raise ValueError("Need nonempty training, validation and test document splits")
    write_json(path, manifest)
    print("Corpus split:", json.dumps({"counts": counts, "bytes": sizes}), flush=True)
    return manifest


def truncate_tokenizer(document, vocab_size):
    result = copy.deepcopy(document)
    model = result["model"]
    base_size = len(model["vocab"]) - len(model["merges"])
    if not base_size <= vocab_size <= len(model["vocab"]):
        raise ValueError(f"Vocabulary size must be between {base_size} and {len(model['vocab'])}")
    model["vocab"] = {
        token: index for token, index in model["vocab"].items() if index < vocab_size
    }
    model["merges"] = model["merges"][:vocab_size - base_size]
    result["added_tokens"] = [
        token for token in result["added_tokens"] if token["id"] < vocab_size
    ]
    return result


def prepare_tokenizers(args, output, manifest):
    largest = output / "tokenizer-max.json"
    if not largest.exists():
        with tempfile.TemporaryDirectory(prefix="bpe-sample-", dir=output) as temporary:
            sample = Path(temporary)
            for index, relative in enumerate(manifest["tokenizer_train"]):
                (sample / f"{index:07d}.txt").symlink_to(Path(manifest["data"]) / relative)
            bpe = BPE()
            bpe.learn(
                str(sample), target_vocab_size=max(args.vocab_sizes),
                min_frequency=args.min_frequency,
            )
            bpe.save(str(largest))
    document = json.loads(largest.read_text())
    maximum = len(document["model"]["vocab"])
    sizes = sorted({min(size, maximum) for size in args.vocab_sizes})
    for size in sizes:
        directory = output / f"vocab-{size}"
        directory.mkdir(exist_ok=True)
        target = directory / "tokenizer.json"
        if not target.exists():
            tokenizer = Tokenizer.from_str(json.dumps(truncate_tokenizer(document, size)))
            tokenizer.save(str(target))
    print(f"Prepared vocabulary sizes: {sizes}", flush=True)
    return sizes


def flops_per_token(model, context):
    # Dense forward/backward plus quadratic attention; embedding lookups excluded.
    dense = model.num_parameters() - model.token_embedding.token_embedding.weight.numel()
    attention = 12 * len(model.transformer_blocks) * model.token_embedding.hidden_size * context
    return 6 * dense + attention


def round_budget(microbatches, accumulation):
    return max(accumulation, math.ceil(microbatches / accumulation) * accumulation)


def paired_bpb_interval(first, second, seed=42, samples=2000):
    """Bootstrap the second score minus the first over matched documents."""
    a, b = first["documents"], second["documents"]
    identities = lambda rows: [(row["path"], row["bytes"]) for row in rows]
    if identities(a) != identities(b) or not a:
        raise ValueError("Scores must cover the same nonempty document set")
    differences = [y["nats"] - x["nats"] for x, y in zip(a, b)]
    counts = [row["bytes"] for row in a]
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        indices = [rng.randrange(len(a)) for _ in a]
        estimates.append(
            sum(differences[index] for index in indices)
            / max(1, sum(counts[index] for index in indices)) / math.log(2)
        )
    estimates.sort()
    return estimates[int(samples * 0.025)], estimates[int(samples * 0.975)]


def promote_candidates(results, output, fraction, keep):
    survivors = [row["vocab_size"] for row in results[:keep]]
    cutoff = output / f"vocab-{survivors[-1]}" / f"validation-{fraction:g}.json"
    reference = json.loads(cutoff.read_text())
    for result in results[keep:]:
        size = result["vocab_size"]
        path = output / f"vocab-{size}" / f"validation-{fraction:g}.json"
        interval = paired_bpb_interval(reference, json.loads(path.read_text()))
        if interval[0] <= 0:
            survivors.append(size)
            print(f"Retaining near-tied vocab={size}, BPB difference CI={interval}", flush=True)
    return survivors


def prepare_training_cache(args, directory, manifest, bpe, full_microbatches):
    path = directory / "train.pt"
    if path.exists():
        return torch.load(path, mmap=True, weights_only=True)["rows"]
    count = full_microbatches * args.batch_size
    width = args.ctx + 1
    pad = bpe.token_to_id("<|NUL|>")
    rows = torch.empty((count, width), dtype=torch.int32)
    files = list(manifest["train"])
    random.Random(args.seed + 10).shuffle(files)
    normalize = NFKC()
    cursor, documents = 0, 0
    while cursor < count:
        for relative in files:
            text = normalize((Path(manifest["data"]) / relative).read_text(errors="ignore"))
            ids = bpe.encode_text("<|SOH|>" + text + "<|EOT|>")
            ids += [pad] * (-len(ids) % width)
            encoded = torch.tensor(ids, dtype=torch.int32).view(-1, width)
            take = min(len(encoded), count - cursor)
            rows[cursor:cursor + take] = encoded[:take]
            cursor += take
            documents += 1
            if cursor >= count:
                break
        random.Random(args.seed + documents).shuffle(files)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(args.seed + 11))
    rows = rows[order]
    torch.save({"rows": rows, "documents": documents}, path)
    print(
        f"Cached {count} training chunks from {documents} documents "
        f"for vocab {len(bpe.vocab)}", flush=True,
    )
    return rows


def evaluation_rows(args, manifest, bpe, split):
    pad = bpe.token_to_id("<|NUL|>")
    normalize = NFKC()
    rows, owners = [], []
    for document_id, relative in enumerate(manifest[split]):
        text = normalize((Path(manifest["data"]) / relative).read_text(errors="ignore"))
        ids = [bpe.token_to_id("<|SOH|>")] + bpe.encode_text(text) + [bpe.token_to_id("<|EOT|>")]
        # Overlap the boundary token so every target is scored exactly once.
        for start in range(0, len(ids) - 1, args.ctx):
            row = ids[start:start + args.ctx + 1]
            rows.append(row + [pad] * (args.ctx + 1 - len(row)))
            owners.append(document_id)
    return torch.tensor(rows, dtype=torch.int32), owners


@torch.no_grad()
def evaluate(args, model, manifest, bpe, split, microbatch):
    rows, owners = evaluation_rows(args, manifest, bpe, split)
    byte_lengths = torch.tensor(bpe.token_byte_lengths())
    pad = bpe.token_to_id("<|NUL|>")
    documents = [{"path": name, "nats": 0.0, "bytes": 0} for name in manifest[split]]
    model.eval()
    for start in range(0, len(rows), microbatch):
        batch = rows[start:start + microbatch].to("cuda", dtype=torch.long)
        x, y = batch[:, :-1], batch[:, 1:]
        mask = y.ne(pad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = model(x, output_ids=y).float()
        nats = (losses * mask).sum(1).double().cpu().tolist()
        counts = byte_lengths[rows[start:start + microbatch, 1:].long()].sum(1).tolist()
        for owner, entropy, count in zip(owners[start:start + microbatch], nats, counts):
            documents[owner]["nats"] += entropy
            documents[owner]["bytes"] += count
    model.train()
    nats = sum(item["nats"] for item in documents)
    count = sum(item["bytes"] for item in documents)
    return {"bpb": nats / max(count, 1) / math.log(2), "bytes": count, "documents": documents}


def learning_rate(step, full_steps, peak):
    warmup = max(1, int(full_steps * 0.01))
    if step < warmup:
        return peak * (1 - math.cos(math.pi * step / warmup)) / 2
    return peak * (1 + math.cos(math.pi * (step - warmup) / max(1, full_steps - warmup))) / 2


def train_update(
    args, model, optimizer, rows, first, accumulation, microbatch, pad,
    full_steps, byte_lengths,
):
    optimizer.zero_grad(set_to_none=True)
    entropy, count = 0.0, 0
    for offset in range(accumulation):
        step = first + offset
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step + 1, full_steps, args.lr)
        batch = rows[step * args.batch_size:(step + 1) * args.batch_size]
        count += byte_lengths[batch[:, 1:].long()].sum().item()
        denominator = batch[:, 1:].ne(pad).sum().clamp_min(1).item()
        for start in range(0, args.batch_size, microbatch):
            piece = batch[start:start + microbatch].to("cuda", dtype=torch.long)
            x, y = piece[:, :-1], piece[:, 1:]
            mask = y.ne(pad)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, output_ids=y).float()
            total = (loss * mask).sum()
            (total / denominator / accumulation).backward()
            entropy += total.detach().item()
    if not math.isfinite(entropy):
        raise FloatingPointError("Training loss is not finite")
    optimizer.step()
    return entropy / max(count, 1) / math.log(2)


def save_trial(checkpoint, args, model, optimizer, bpe, step, full_steps, seconds, microbatch):
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "model_type": args.model, "bpe": bpe.state_dict(),
        "microbatches": step, "full_microbatches": full_steps,
        "train_seconds": seconds, "microbatch_size": microbatch,
    }, temporary)
    temporary.replace(checkpoint)


def run_trial(args, output, manifest, size, fraction, reference_cost, reference_steps, backbone):
    directory = output / f"vocab-{size}"
    bpe = BPE.load(str(directory / "tokenizer.json"))
    torch.manual_seed(args.seed)
    model = make_transformer(args.model, size, args.ctx)
    model.load_state_dict(backbone, strict=False)
    full_steps = round_budget(
        reference_steps * reference_cost / flops_per_token(model, args.ctx),
        args.accumulation,
    )
    target = min(full_steps, round_budget(full_steps * fraction, args.accumulation))
    rows = prepare_training_cache(args, directory, manifest, bpe, full_steps)
    model = model.cuda()
    optimizer = torch.optim.AdamW([
        {"params": parameters, "lr": args.lr, "weight_decay": 0.1 if decayable else 0.0}
        for (decayable, fan_in), parameters in model.mu_parametrization().items()
    ], betas=(0.95, 0.95))
    checkpoint = directory / "checkpoint.pth"
    step, seconds, microbatch = 0, 0.0, min(args.batch_size, 4)
    byte_lengths = torch.tensor(bpe.token_byte_lengths())
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["microbatches"]
        seconds = saved["train_seconds"]
        microbatch = min(saved["microbatch_size"], 4)
        del saved
    print(
        f"TRAIN vocab={size} fraction={fraction:g} "
        f"microbatches={step}->{target}/{full_steps}", flush=True,
    )
    started = time.monotonic()
    reported = started
    last_checkpoint = started
    while step < target:
        try:
            bpb = train_update(
                args, model, optimizer, rows, step, args.accumulation,
                microbatch, bpe.token_to_id("<|NUL|>"), full_steps, byte_lengths,
            )
        except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
            if "out of memory" not in str(error).lower():
                raise
            if microbatch == 1:
                raise
            optimizer.zero_grad(set_to_none=True)
            microbatch = max(1, microbatch // 2)
            gc.collect()
            torch.cuda.empty_cache()
            print(
                f"Reducing physical microbatch to {microbatch}; "
                "effective batch preserved", flush=True,
            )
            continue
        step += args.accumulation
        if time.monotonic() - reported >= 20:
            print(
                f"PROGRESS vocab={size} batches={step}/{target} "
                f"train_bpb={bpb:.4f} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )
            reported = time.monotonic()
        if time.monotonic() - last_checkpoint >= 60:
            save_trial(
                checkpoint, args, model, optimizer, bpe, step, full_steps,
                seconds + time.monotonic() - started, microbatch,
            )
            last_checkpoint = time.monotonic()
    torch.cuda.synchronize()
    seconds += time.monotonic() - started
    validation = evaluate(args, model, manifest, bpe, "validation", min(microbatch, 8))
    write_json(directory / f"validation-{fraction:g}.json", validation)
    save_trial(checkpoint, args, model, optimizer, bpe, step, full_steps, seconds, microbatch)
    result = {
        "vocab_size": size, "fraction": fraction, "validation_bpb": validation["bpb"],
        "validation_bytes": validation["bytes"], "microbatches": step,
        "full_microbatches": full_steps, "train_seconds": seconds,
        "parameters": model.num_parameters(), "microbatch_size": microbatch,
    }
    print("RESULT " + json.dumps(result), flush=True)
    del optimizer, model, rows
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--output", default=f"generated/vocab-sweep-{datetime.now():%Y%m%d-%H%M%S}"
    )
    parser.add_argument(
        "--vocab-sizes", type=int, nargs="+",
        default=[512, 1024, 2048, 4096, 8192, 16384, 20480, 32768],
    )
    parser.add_argument("--fractions", type=float, nargs="+", default=[1 / 16, 1 / 4, 1])
    parser.add_argument("--model", default="fim-custom")
    parser.add_argument("--ctx", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--global-batch-size", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--chinchilla-factor", type=float, default=0.04)
    parser.add_argument("--reference-vocab", type=int, default=20480)
    parser.add_argument("--tokenizer-mib", type=int, default=128)
    parser.add_argument("--validation-mib", type=int, default=2)
    parser.add_argument("--test-mib", type=int, default=4)
    parser.add_argument("--min-frequency", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (
        args.fractions != sorted(set(args.fractions))
        or args.fractions[-1] != 1 or args.fractions[0] <= 0
    ):
        parser.error("Fractions must increase and end at 1")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this sweep")
    torch.set_num_threads(4)
    args.accumulation = max(1, round(args.global_batch_size / (args.batch_size * args.ctx)))
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["output"] = str(output)
    config["data"] = str(Path(args.data).resolve())
    if (output / "config.json").exists():
        if json.loads((output / "config.json").read_text()) != config:
            raise ValueError(
                "Existing sweep configuration differs; choose another output directory"
            )
    else:
        write_json(output / "config.json", config)
    manifest = prepare_manifest(args, output)
    sizes = prepare_tokenizers(args, output, manifest)
    torch.manual_seed(args.seed)
    reference = make_transformer(args.model, args.reference_vocab, args.ctx)
    reference_steps = round_budget(
        round(
            reference.num_parameters_without_embeddings() * 20
            * args.chinchilla_factor / (args.ctx * args.batch_size) + 1
        ), args.accumulation,
    )
    reference_cost = flops_per_token(reference, args.ctx)
    backbone = {
        key: value for key, value in reference.state_dict().items()
        if not key.startswith("token_embedding.")
    }
    del reference
    print(
        f"Reference budget: {reference_steps} microbatches; effective batch "
        f"{args.accumulation * args.batch_size * args.ctx} tokens", flush=True,
    )
    history_path = output / "results.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    survivors = sizes
    for index, fraction in enumerate(args.fractions):
        results = []
        for size in survivors:
            previous = [
                row for row in history
                if row["vocab_size"] == size and row["fraction"] == fraction
            ]
            result = previous[0] if previous else run_trial(
                args, output, manifest, size, fraction,
                reference_cost, reference_steps, backbone,
            )
            if not previous:
                history.append(result)
                write_json(output / "results.json", history)
            results.append(result)
        results.sort(key=lambda row: row["validation_bpb"])
        ranking = [(row["vocab_size"], row["validation_bpb"]) for row in results]
        print(f"RUNG {fraction:g}: " + json.dumps(ranking), flush=True)
        if index < len(args.fractions) - 1:
            keep = max(2, math.ceil(len(results) / 2))
            survivors = promote_candidates(results, output, fraction, keep)
    finalists = results
    for result in finalists:
        directory = output / f"vocab-{result['vocab_size']}"
        if (directory / "test.json").exists():
            result["test_bpb"] = json.loads((directory / "test.json").read_text())["bpb"]
            continue
        bpe = BPE.load(str(directory / "tokenizer.json"))
        model = make_transformer(args.model, result["vocab_size"], args.ctx).cuda()
        saved = torch.load(directory / "checkpoint.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        del saved
        score = evaluate(args, model, manifest, bpe, "test", min(result["microbatch_size"], 8))
        write_json(directory / "test.json", score)
        result["test_bpb"] = score["bpb"]
        del model
        gc.collect()
        torch.cuda.empty_cache()
    winner = finalists[0]
    write_json(output / "finalists.json", finalists)
    write_json(output / "winner.json", winner)
    write_json(output / "results.json", history)
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]) + ["test_bpb"])
        writer.writeheader()
        writer.writerows(history)
    print("WINNER " + json.dumps(winner), flush=True)


if __name__ == "__main__":
    main()
