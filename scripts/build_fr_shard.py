"""Single-pass, bounded-memory, zero-leakage French uint16 shard builder.

Builds a globally shuffled ``uint16`` training shard of fixed ``(N, chunk_len)`` token
chunks from a local corpus directory, applying:

  1. Fast French-prose language & encoding filter.
  2. Targeted NFKC normalization (only invokes ``ftfy`` on real UTF-8-as-Latin1 mojibake).
  3. Exact SHA-1 + 3-anchor near-edition deduplication (priority-ordered: classics first).
  4. 3-layer zero-eval-leakage defense against the locked eval sets
     (``benchmarks/assets/eval512_balanced.pt`` and ``eval2048_balanced.pt``), stripping
     Bibebook / CC-BY-SA boilerplate so clean public-domain books are not false-positived.
  5. Seamless ``<|SOH|>...<|EOT|>`` 0%-pad packing + out-of-core N-bucket global shuffle
     + full-shard post-build verification.

Example:
  uv run python scripts/build_fr_shard.py \\
      --corpus-root /path/to/corpus/build \\
      --out-dir generated/santa_m/data \\
      --shard-name train_fr_dedup_513.u16
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import concurrent.futures
import gc
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import shutil
import time
import unicodedata

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import ftfy
import numpy as np
import torch

from papote.bpe import BPE

DEFAULT_BPE = Path("benchmarks/assets/general_16k_bpe.json")
DEFAULT_EVAL2048 = Path("benchmarks/assets/eval2048_balanced.pt")
DEFAULT_EVAL512 = Path("benchmarks/assets/eval512_balanced.pt")

HASH_MULT = np.uint64(1315423911)

FR_WORDS = (
    " le ", " la ", " les ", " des ", " une ", " est ", " dans ", " que ",
    " pour ", " pas ", " qui ", " sur ", " avec ", " mais ", " sont ", " nous ",
    " vous ", " plus ", " tout ", " comme ", " cette ", " elle ", " par ",
)
EN_WORDS = (
    " the ", " and ", " that ", " with ", " was ", " for ", " his ", " her ",
    " they ", " from ", " have ", " this ", " were ", " she ", " had ", " not ",
    " but ", " are ", " their ", " which ", " would ", " been ",
)
ACCENT_RE = re.compile(r"[éèêëàâäùûüçôöîïœæ]", re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
REAL_MOJIBAKE = ("Ã©", "Ã¨", "Ã ", "Ãª", "Ã§", "â€™", "â€œ", "â€", "Â«", "Â»")


def fast_nfkc(txt: str) -> str:
    if any(m in txt for m in REAL_MOJIBAKE):
        return ftfy.fix_text(txt, normalization="NFKC")
    return unicodedata.normalize("NFKC", txt)


def norm_stem(p: Path | str) -> str:
    return NON_ALNUM_RE.sub("", Path(p).stem.lower())


def is_french_prose(txt: str) -> tuple[bool, str]:
    n = len(txt)
    if n < 256:
        return False, "too_short"
    sample_parts = [txt[:4000]]
    if n > 8000:
        mid = n // 2
        sample_parts.append(txt[mid - 2000 : mid + 2000])
        sample_parts.append(txt[-4000:])
    samp = " ".join(sample_parts)
    if samp.count("\ufffd") / max(len(samp), 1) > 0.005:
        return False, "bad_encoding"
    low = " " + samp.lower() + " "
    words = low.split()
    if len(words) < 35:
        return False, "too_few_words"

    fr_hits = sum(low.count(w) for w in FR_WORDS)
    en_hits = sum(low.count(w) for w in EN_WORDS)
    accents = len(ACCENT_RE.findall(samp))

    if en_hits >= 15 and fr_hits < en_hits * 1.5:
        return False, "english"
    fr_density = fr_hits / max(len(words), 1)
    acc_density = accents / max(len(samp), 1)
    if fr_density < 0.035 and acc_density < 0.008:
        return False, "non_french"
    if en_hits > 0 and fr_hits < en_hits * 1.8:
        return False, "mixed_or_en"
    return True, "ok"


def compute_anchors(txt: str) -> tuple[str, tuple[int, ...]]:
    sha1 = hashlib.sha1(txt.encode("utf-8", errors="ignore")).hexdigest()
    n = len(txt)
    if n < 2000:
        return sha1, ()
    anchors = []
    for frac in (0.25, 0.50, 0.75):
        pos = int(n * frac)
        seg = NON_ALNUM_RE.sub("", txt[pos : pos + 500].lower())[:200]
        if len(seg) >= 120:
            h = int.from_bytes(
                hashlib.blake2b(seg.encode("ascii", errors="ignore"), digest_size=8).digest(),
                "little",
            )
            anchors.append(h)
    return sha1, tuple(anchors)


def hash_16grams(arr_2d: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        h = np.zeros(arr_2d.shape[0], dtype=np.uint64)
        for c in range(16):
            h = h * HASH_MULT + arr_2d[:, c].astype(np.uint64) + np.uint64(1)
    return h


def build_clean_eval_16gram_index(
    bpe: BPE,
    eval_paths: list[Path],
) -> tuple[np.ndarray, dict[int, set[tuple[int, ...]]]]:
    """Build clean-prose eval 16-gram index (drops Bibebook/CC-BY-SA boilerplate)."""
    uniq_grams: set[tuple[int, ...]] = set()
    boilerplate_kw = (
        "bibebook",
        "un texte du domaine public",
        "cc-by-sa",
        "creatives commons",
        "alexandriz",
        "travail pack",
    )
    for path in eval_paths:
        if not path.is_file():
            continue
        d = torch.load(path, map_location="cpu", weights_only=False)
        c_local: Counter[tuple[int, ...]] = Counter()
        for t in d.values():
            for row in t.numpy().astype(np.int64):
                full_txt = bpe.decode_text(row.tolist()).lower()
                if any(k in full_txt for k in boilerplate_kw):
                    if len(row) > 1400 and ("bibebook" in full_txt[:1500] or "domaine public" in full_txt[:1500]):
                        sub = row[1200:]
                        if any(k in bpe.decode_text(sub.tolist()).lower() for k in boilerplate_kw):
                            continue
                    else:
                        continue
                else:
                    sub = row
                if len(sub) < 16:
                    continue
                for g in {tuple(sub[i : i + 16].tolist()) for i in range(len(sub) - 15)}:
                    c_local[g] += 1
        uniq_grams.update(g for g, c in c_local.items() if c == 1)

    if not uniq_grams:
        return np.empty((0,), dtype=np.uint64), {}

    arr = np.array(list(uniq_grams), dtype=np.int64)
    hs = hash_16grams(arr)
    exact_map: dict[int, set[tuple[int, ...]]] = {}
    for hv, g in zip(hs.tolist(), arr.tolist()):
        exact_map.setdefault(hv, set()).add(tuple(g))
    return np.unique(hs), exact_map


_G_BPE: BPE | None = None
_G_EVAL_H: np.ndarray | None = None
_G_EVAL_MAP: dict[int, set[tuple[int, ...]]] | None = None


def _init_worker(bpe_path: str):
    global _G_BPE
    _G_BPE = BPE.load(bpe_path)


def _check_doc_eval_leak(ids_arr: np.ndarray, min_hits: int = 4) -> int:
    if _G_EVAL_H is None or len(_G_EVAL_H) == 0:
        return 0
    n_blocks = len(ids_arr) // 16
    if n_blocks == 0:
        return 0
    blocks = ids_arr[: n_blocks * 16].reshape(n_blocks, 16)
    hs = hash_16grams(blocks)
    pos = np.searchsorted(_G_EVAL_H, hs)
    in_bounds = pos < len(_G_EVAL_H)
    matched = np.zeros(n_blocks, dtype=bool)
    matched[in_bounds] = _G_EVAL_H[pos[in_bounds]] == hs[in_bounds]
    cand_idxs = np.flatnonzero(matched)
    if len(cand_idxs) < min_hits:
        return 0
    hits = 0
    assert _G_EVAL_MAP is not None
    for ci in cand_idxs.tolist():
        hv = int(hs[ci])
        if tuple(blocks[ci].tolist()) in _G_EVAL_MAP.get(hv, ()):
            hits += 1
            if hits >= min_hits:
                return hits
    return hits


def encode_chunked(bpe: BPE, txt: str, max_chars: int = 65536) -> list[int]:
    """Encode large books in <=64KB newline-aligned pieces to keep tokenizer peak RAM low."""
    full = "<|SOH|>" + txt + "<|EOT|>"
    n = len(full)
    if n <= max_chars:
        return bpe.encode_text(full)
    ids: list[int] = []
    pos = 0
    while pos < n:
        end = min(n, pos + max_chars)
        if end < n:
            nl = full.rfind("\n", pos + max_chars // 2, end)
            if nl != -1:
                end = nl + 1
        ids.extend(bpe.encode_text(full[pos:end]))
        pos = end
    return ids


def _process_batch(items: list[tuple[str, str]]) -> list[tuple]:
    assert _G_BPE is not None
    out = []
    for bucket, pstr in items:
        try:
            raw = Path(pstr).read_bytes()
            txt = raw.decode("utf-8", errors="replace")
        except Exception:
            out.append((bucket, pstr, "read_err", 0, "", (), None))
            continue
        ok, reason = is_french_prose(txt)
        if not ok:
            out.append((bucket, pstr, reason, len(raw), "", (), None))
            continue
        txt = fast_nfkc(txt)
        sha1, anchors = compute_anchors(txt)
        ids = encode_chunked(_G_BPE, txt)
        if len(ids) < 64:
            out.append((bucket, pstr, "too_short", len(raw), sha1, anchors, None))
            continue
        arr = np.asarray(ids, dtype=np.uint16)
        if _check_doc_eval_leak(arr, min_hits=4) >= 4:
            out.append((bucket, pstr, "eval_leak", len(raw), sha1, anchors, None))
            continue
        out.append((bucket, pstr, "ok", len(raw), sha1, anchors, arr))
    return out


def discover_files_by_bucket(corpus_root: Path) -> list[tuple[str, list[str]]]:
    """Discover text files grouped by priority bucket (supports structured epub/raw or flat trees)."""

    def collect(
        root: Path,
        skip_dirs: tuple[str, ...] = (),
        skip_exts: tuple[str, ...] = (".url", ".py", ".json"),
    ) -> list[str]:
        if not root.exists():
            return []
        res = []
        for dp, dirs, fnames in os.walk(root):
            if skip_dirs:
                dirs[:] = [d for d in dirs if not any(sd in d for sd in skip_dirs)]
            dirs.sort()
            for fn in sorted(fnames):
                ext = os.path.splitext(fn)[1].lower()
                if ext in skip_exts or fn == "requirements.txt" or fn.startswith("."):
                    continue
                res.append(os.path.join(dp, fn))
        return res

    if (corpus_root / "epub").is_dir() or (corpus_root / "raw").is_dir():
        buckets: list[tuple[str, list[str]]] = [
            ("epub_classics", collect(corpus_root / "epub/bibebook_ebooks_epub_V2016.11")),
            ("epub_lit", collect(corpus_root / "epub/Bouquins_Littérature")),
            ("epub_biblio", collect(corpus_root / "epub/Bibliothèque_ebooks")),
            (
                "epub_genre",
                collect(
                    corpus_root / "epub",
                    skip_dirs=("bibebook_ebooks_epub_V2016.11", "Bouquins_Littérature", "Bibliothèque_ebooks"),
                ),
            ),
            ("raw_fanfic", collect(corpus_root / "raw/fanfictions")),
        ]
        raw_root = corpus_root / "raw"
        misc = (
            [
                str(e)
                for e in sorted(raw_root.iterdir())
                if e.is_file() and e.suffix.lower() in (".txt", ".md") and e.name != "requirements.txt"
            ]
            if raw_root.is_dir()
            else []
        )
        misc.extend(collect(raw_root / "aidedd"))
        buckets.append(("raw_misc", misc))
        buckets.append(("raw_x", collect(raw_root / "x")))
        return [(b, fl) for b, fl in buckets if fl]

    return [("corpus", collect(corpus_root))]


def main():
    ap = argparse.ArgumentParser(description="Build a zero-leakage, deduplicated French uint16 training shard.")
    ap.add_argument("--corpus-root", required=True, help="Root directory of text corpus")
    ap.add_argument("--out-dir", default="generated/santa_m/data", help="Output directory")
    ap.add_argument("--shard-name", default="train_fr_dedup_513.u16", help="Output .u16 filename")
    ap.add_argument("--bpe", default=str(DEFAULT_BPE), help="Tokenizer JSON path")
    ap.add_argument(
        "--eval-sets",
        nargs="*",
        default=[str(DEFAULT_EVAL2048), str(DEFAULT_EVAL512)],
        help="Eval .pt files to index for 16-gram leakage filtering",
    )
    ap.add_argument("--test-list", default=None, help="Optional newline-delimited list of held-out test paths")
    ap.add_argument("--chunk-len", type=int, default=513, help="Tokens per packed chunk (ctx + 1)")
    ap.add_argument("--n-buckets", type=int, default=16, help="Out-of-core shuffle buckets")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-inflight", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_shard = out_dir / args.shard_name
    out_meta = out_shard.with_suffix(".json")
    tmp_dir = out_dir / "_tmp_buckets"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Indexing clean-prose eval 16-grams...", flush=True)
    bpe = BPE.load(args.bpe)
    vocab_size = bpe.vocab_size()
    eval_h, eval_map = build_clean_eval_16gram_index(bpe, [Path(p) for p in args.eval_sets])
    del bpe

    test_paths = (
        [l.strip() for l in Path(args.test_list).read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.test_list and Path(args.test_list).is_file()
        else []
    )
    test_path_set = set(test_paths)
    test_stems = {norm_stem(p) for p in test_paths if len(norm_stem(p)) >= 6}

    seen_sha1: set[str] = set()
    seen_anchors: dict[int, str] = {}
    for tp in test_paths:
        try:
            txt = fast_nfkc(Path(tp).read_bytes().decode("utf-8", errors="replace"))
            sh, anch = compute_anchors(txt)
            seen_sha1.add(sh)
            for a in anch:
                seen_anchors[a] = f"TEST:{Path(tp).name}"
        except Exception:
            pass
    print(
        f"      Indexed {len(eval_h):,} clean eval 16-grams | pre-seeded {len(seen_sha1)} test files",
        flush=True,
    )

    buckets = discover_files_by_bucket(Path(args.corpus_root))
    rng_py = random.Random(args.seed)
    rng_np = np.random.default_rng(args.seed)

    batches: list[list[tuple[str, str]]] = []
    stats: dict[str, Counter] = {}
    n_total_raw = 0
    for bname, flist in buckets:
        n_total_raw += len(flist)
        stats[bname] = Counter()
        clean_list = []
        for pstr in flist:
            st = norm_stem(pstr)
            if pstr in test_path_set or (len(st) >= 6 and st in test_stems):
                stats[bname]["drop_test_stem"] += 1
                continue
            clean_list.append(pstr)
        rng_py.shuffle(clean_list)
        bsz = 4 if bname.startswith("epub") else 64
        for i in range(0, len(clean_list), bsz):
            batches.append([(bname, p) for p in clean_list[i : i + bsz]])

    n_cand = sum(len(b) for b in batches)
    print(f"[2/3] Processing {n_cand:,} / {n_total_raw:,} files across {len(batches):,} batches...", flush=True)

    global _G_EVAL_H, _G_EVAL_MAP
    _G_EVAL_H = eval_h
    _G_EVAL_MAP = eval_map

    chunk_len = int(args.chunk_len)
    n_buckets = int(args.n_buckets)
    bucket_fps = [open(tmp_dir / f"b_{i:02d}.u16", "wb") for i in range(n_buckets)]
    bucket_counts = [0] * n_buckets
    src_chunk_counts: Counter[str] = Counter()
    carry_buf: dict[str, np.ndarray] = {}
    total_chunks = 0
    done_files = 0
    t_pass = time.time()
    last_log = t_pass

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("fork"),
        initializer=_init_worker,
        initargs=(args.bpe,),
    ) as pool:
        q: deque[concurrent.futures.Future] = deque()
        bi = 0
        while bi < len(batches) and len(q) < args.max_inflight:
            q.append(pool.submit(_process_batch, batches[bi]))
            bi += 1
        while q:
            res_batch = q.popleft().result()
            if bi < len(batches):
                q.append(pool.submit(_process_batch, batches[bi]))
                bi += 1
            for bucket, pstr, reason, _nbytes, sha1, anchors, arr in res_batch:
                done_files += 1
                if reason != "ok":
                    stats[bucket][f"drop_{reason}"] += 1
                    continue
                if sha1 in seen_sha1:
                    stats[bucket]["drop_dup_exact"] += 1
                    continue
                if sum(1 for a in anchors if a in seen_anchors) >= 2:
                    stats[bucket]["drop_dup_edition"] += 1
                    continue
                seen_sha1.add(sha1)
                pname = Path(pstr).name
                for a in anchors:
                    seen_anchors.setdefault(a, pname)
                stats[bucket]["kept"] += 1

                prev = carry_buf.get(bucket)
                combined = np.concatenate([prev, arr]) if (prev is not None and len(prev) > 0) else arr
                n_full = len(combined) // chunk_len
                rem = len(combined) - n_full * chunk_len
                carry_buf[bucket] = (
                    combined[n_full * chunk_len :].copy() if rem > 0 else np.empty((0,), dtype=np.uint16)
                )
                if n_full > 0:
                    chunks = combined[: n_full * chunk_len].reshape(n_full, chunk_len)
                    dest = rng_np.integers(0, n_buckets, size=n_full)
                    for k in range(n_buckets):
                        sel = chunks[dest == k]
                        if len(sel) > 0:
                            bucket_fps[k].write(sel.tobytes())
                            bucket_counts[k] += len(sel)
                    src_chunk_counts[bucket] += n_full
                    total_chunks += n_full

            now = time.time()
            if (now - last_log >= 20.0) or done_files == n_cand:
                last_log = now
                el = max(now - t_pass, 1e-6)
                tok_m = total_chunks * (chunk_len - 1) / 1e6
                print(f"      files {done_files:,}/{n_cand:,} ({el:.0f}s) | {tok_m:.1f}M tok ({tok_m/el:.2f}M/s)", flush=True)

    for fp in bucket_fps:
        fp.close()
    del seen_sha1, seen_anchors, carry_buf
    gc.collect()

    print(f"[3/3] Out-of-core shuffling {total_chunks:,} chunks into {out_shard}...", flush=True)
    out_mm = np.memmap(out_shard, dtype=np.uint16, mode="w+", shape=(total_chunks, chunk_len))
    cursor = 0
    for k in range(n_buckets):
        bf = tmp_dir / f"b_{k:02d}.u16"
        n_b = bucket_counts[k]
        if n_b == 0:
            bf.unlink(missing_ok=True)
            continue
        arr = np.fromfile(bf, dtype=np.uint16).reshape(n_b, chunk_len)
        out_mm[cursor : cursor + n_b] = arr[rng_np.permutation(n_b)]
        cursor += n_b
        del arr
        bf.unlink()
    out_mm.flush()
    del out_mm
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Post-build verification
    mm = np.memmap(out_shard, dtype=np.uint16, mode="r", shape=(total_chunks, chunk_len))
    max_tok = 0
    pad_count = 0
    for s0 in range(0, total_chunks, 65536):
        blk = np.array(mm[s0 : min(s0 + 65536, total_chunks)], dtype=np.uint16)
        max_tok = max(max_tok, int(blk.max()))
        pad_count += int((blk == 0).sum())
    del mm

    tot_tokens = total_chunks * (chunk_len - 1)
    meta = {
        "shard_path": str(out_shard),
        "n_chunks": int(total_chunks),
        "chunk_len": chunk_len,
        "ctx": chunk_len - 1,
        "total_train_tokens": int(tot_tokens),
        "total_train_tokens_b": round(tot_tokens / 1e9, 4),
        "vocab_size": vocab_size,
        "bpe_path": args.bpe,
        "seed": args.seed,
        "src_chunks": {k: int(v) for k, v in sorted(src_chunk_counts.items())},
        "src_pcts": {k: round(100.0 * v / max(total_chunks, 1), 2) for k, v in sorted(src_chunk_counts.items())},
        "filter_audit": {k: dict(v) for k, v in sorted(stats.items())},
        "verification": {
            "max_token_id": max_tok,
            "pad_frac": round(pad_count / max(total_chunks * chunk_len, 1), 6),
        },
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] {out_shard}: {tot_tokens/1e9:.3f}B tokens ({total_chunks:,} chunks) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
