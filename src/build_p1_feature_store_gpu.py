#!/usr/bin/env python3
"""
P1 Feature Store -- GPU pass (Family B). Runs on a separate, higher-memory
GPU machine, consuming the CPU pass's manifest (build_p1_feature_store_cpu.py)
rather than re-reading gagle.zip or re-deriving any windowing decision --
that's the whole point of the CPU/GPU split: one read of the corpus, not two.

INPUT: parquet shards at MANIFEST_DIR (one per original zip member, written by
the CPU pass), columns: id, split, domain, Label, prompt_type, temp, side,
text, gagle_gemma_sliced_scores, gagle_mistral_sliced_scores,
gagle_gemma_total_tokens, gagle_mistral_total_tokens.

*** RUN --verify-alignment FIRST, ON A SMALL SAMPLE, BEFORE ANY FULL RUN ***

This is the single most important operational instruction in this file, not
an optional nicety. The CPU pass shipped `text` (raw strings) rather than
token ids, because token ids depend on the exact tokenizer/checkpoint GAGLE's
own authors used to produce `gagle_*_sliced_scores` in the first place --
and that checkpoint identity is NOT written down anywhere retrievable from
this repo (checked: only "gemma-2b"/"mistral-7b" as dict keys, no HF repo id
given anywhere in GAGLE's own dataset card or this project's docs). The
GEMMA_MODEL_ID/MISTRAL_MODEL_ID constants below are best-guess HF repo ids.
If they're wrong, or even a different revision/tokenizer-version of the
right repo, this script will silently retokenize `text` into a DIFFERENT
token stream than GAGLE used, and this pass's [WARMUP_DROP:CLIP_TO] window
will silently NOT correspond to the same span Family A's Ŝ/Ĥ were computed
over -- every downstream row would be joined against the wrong ground truth
with no loud failure.

The defense (per the P1 spec's own guardrail) is empirical, not assumed:
tokenize a small sample, compare (a) total token count against
gagle_*_total_tokens (reported as a signed delta, not MATCH/MISMATCH -- a
CONSTANT delta across every document points at a BOS/EOS convention
difference, a VARYING delta points at a genuinely different tokenizer) and
(b) this pass's own re-scored log-probs against gagle_*_sliced_scores via
Pearson correlation + mean abs diff, SWEEPING a residual index offset in
{-1, 0, +1} (see GAGLE_SCORE_INDEX_OFFSET below) since a one-position
convention shift is indistinguishable from a real misalignment without
trying both. `--verify-alignment N` runs this on N documents, prints the
per-offset numbers, and exits without writing any feature-store output.
Expect one offset to reach Pearson r > 0.98 and mean abs diff comfortably
< 0.1 log-prob units. If NO offset reaches that, the checkpoint/tokenizer
guess is wrong -- stop and find the right one before running the full pass.

Note: the model is fed the FULL token prefix up to `end` (real preceding
context throughout), not just the [start:end) window -- only the EXTRACTED
predictions are restricted to that range. Feeding just the clipped window
would silently discard the real prior context GAGLE's own long-document
scores had available, degrading early-window log-probs for a reason that
has nothing to do with tokenizer/checkpoint mismatch and would be
misdiagnosed as one. See compute_score_window's docstring.

FAMILY B FEATURES (per document, per scorer where alignment succeeds):
  - mean/var/skew/kurtosis of log-PPL (from this pass's own re-scored
    per-token log-probs, over the SAME window Family A used)
  - NOTE: cross-perplexity (Gemma vs. Mistral log-PPL ratio, a documented
    SIMPLIFICATION of Binoculars-style normalization -- the two scorers
    have different tokenizers, so literal cross-scoring per Hans et al.
    2024 isn't well-defined here) is a CROSS-SCORER feature and is computed
    in the join script (build_p1_join_feature_store.py), not here -- this
    script only ever has one scorer's rows in scope at a time per batch.
  - GLTR-style rank buckets: true rank of the actual next token in the
    FULL softmax distribution at each position (from captured logits, not
    approximated from the log-prob alone), bucketed into top-10/100/1000
    fractions across the document.
  - exact next-token entropy (from the same logits), doc-mean.
  - guardrail cross-check columns themselves (Pearson r, mean abs diff vs.
    GAGLE's stored scores) are WRITTEN INTO the output per document, not
    just printed during verification -- so a later, cheap pass can filter
    out any document whose alignment silently drifted, without re-running
    the GPU pass.

EMBEDDING DISPERSION (Family C's deferred sub-feature)
  Computed HERE, in the same per-shard loop, not as a third pass -- see
  build_p1_feature_store_cpu.py's docstring for why (no torch on the CPU
  machine). Reuses the EXACT SAME word-budget/truncation logic as the CPU
  pass's Family C (imported, not reimplemented, to avoid the two families
  silently operating on different spans of the same document). Sentence
  embeddings via a small sentence-transformer model; dispersion = mean
  pairwise cosine distance from the document's own centroid embedding.

CHECKPOINTING
  Same per-shard-file granularity as the CPU pass: data/p1_gpu_shard_checkpoint.txt
  records one line per fully-processed manifest shard file. A crash mid-shard
  redoes that whole shard (a few thousand docs, GPU-bound, cheap to redo
  relative to losing checkpoint granularity finer than that).

USAGE
    python3 build_p1_feature_store_gpu.py --verify-alignment 20   # DO THIS FIRST
    python3 build_p1_feature_store_gpu.py                          # full run (resumable)
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import pearsonr, skew, kurtosis

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_p0_local import WARMUP_DROP, CLIP_TO, MIN_TOKENS
from build_p1_feature_store_cpu import compute_word_budget, truncate_preserving_structure, _SENT_SPLIT_RE

MANIFEST_DIR = "/Volumes/NikPhotoSSD/paper/gpu_manifest_shards"

# BEST-GUESS HF repo ids -- see the module docstring's "*** RUN
# --verify-alignment FIRST ***" section. Not confirmed against GAGLE's own
# scoring pipeline; confirm empirically before trusting any output below.
GEMMA_MODEL_ID = "google/gemma-2b"
MISTRAL_MODEL_ID = "mistralai/Mistral-7B-v0.1"
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUT_PATH = os.path.join(DATA_DIR, "p1_feature_store_gpu.jsonl")
SHARD_CKPT_PATH = os.path.join(DATA_DIR, "p1_gpu_shard_checkpoint.txt")
MANIFEST_PATH = os.path.join(DATA_DIR, "p1_gpu_manifest.json")

BATCH_SIZE_INITIAL = 16
RANK_BUCKETS = [10, 100, 1000]
ALIGNMENT_PEARSON_MIN = 0.98
ALIGNMENT_MEAN_ABS_DIFF_MAX = 0.10

# Empirically determined by --verify-alignment's offset sweep, NOT assumed.
# 0 means our log_probs[k] (the log-prob our forward pass assigns to the
# k-th scored token) corresponds to gagle_sliced_scores[k]. A constant +1 or
# -1 across every document (not a varying delta) means GAGLE's score array
# is shifted by one position relative to ours -- typically a BOS-token
# convention difference, not a wrong checkpoint. Set this AFTER running
# --verify-alignment and seeing which offset gives near-1.0 Pearson r
# consistently; do not guess it, and do not change the extraction logic in
# score_batch/compute_score_window to work around it -- only this constant.
GAGLE_SCORE_INDEX_OFFSET = 0


def _ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)


def load_line_set(path):
    s = set()
    if os.path.exists(path):
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    s.add(line)
    return s


def append_line(path, value):
    with open(path, "a") as f:
        f.write(str(value) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_models():
    """Deferred import -- this module must remain importable (for the CPU
    machine to run --help / read the docstring) even where torch isn't
    installed. Actually loading models only happens when a run starts."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizers = {
        "gemma-2b": AutoTokenizer.from_pretrained(GEMMA_MODEL_ID),
        "mistral-7b": AutoTokenizer.from_pretrained(MISTRAL_MODEL_ID),
    }
    models = {
        "gemma-2b": AutoModelForCausalLM.from_pretrained(GEMMA_MODEL_ID, torch_dtype=dtype).to(device).eval(),
        "mistral-7b": AutoModelForCausalLM.from_pretrained(MISTRAL_MODEL_ID, torch_dtype=dtype).to(device).eval(),
    }
    embedder = SentenceTransformer(EMBEDDING_MODEL_ID, device=device)
    return torch, device, dtype, tokenizers, models, embedder


def compute_score_window(n_tokens):
    """(start, end): the range of token INDICES whose predictions to
    EXTRACT and compare against GAGLE. Mirrors build_p0_local.slice_scores's
    branching exactly (same CLIP_TO/WARMUP_DROP/MIN_TOKENS thresholds).

    Deliberately does NOT determine what to FEED the model -- score_batch
    feeds the model the full token[:end] prefix regardless of `start`, so
    every extracted position has its real preceding context available. An
    earlier version of this function sliced the token ids to [start:end)
    BEFORE feeding them to the model, which silently discarded the 64 tokens
    of genuine prior context GAGLE's own scores had available for the
    long-doc case -- early-window log-probs would then be systematically
    worse than GAGLE's for a reason having nothing to do with tokenizer
    mismatch, and --verify-alignment would misdiagnose it as a wrong
    checkpoint. Caught before ever running this against a real model."""
    if not n_tokens:
        return None
    if n_tokens >= CLIP_TO:
        start, end = WARMUP_DROP, CLIP_TO
    else:
        start, end = 0, n_tokens
    if (end - start) < MIN_TOKENS:
        return None
    return start, end


def score_batch(torch_mod, model, tokenizer, device, token_id_lists, windows):
    """Teacher-forced forward pass over the FULL token[:end] prefix for each
    doc (real preceding context throughout -- see compute_score_window),
    extracting predictions only for positions in [start, end).

    token_id_lists[i] is the full tokenization (untruncated at the front);
    windows[i] = (start, end) from compute_score_window. Left-padded to the
    batch max length so every sequence's real content ends flush with the
    right edge -- extraction offsets shift by the same pad amount for every
    position, including `start`.
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    fed_lists = [ids[:end] for ids, (start, end) in zip(token_id_lists, windows)]
    max_len = max(len(t) for t in fed_lists)
    input_ids = torch_mod.full((len(fed_lists), max_len), pad_id, dtype=torch_mod.long)
    attn_mask = torch_mod.zeros((len(fed_lists), max_len), dtype=torch_mod.long)
    for i, ids in enumerate(fed_lists):
        input_ids[i, max_len - len(ids):] = torch_mod.tensor(ids, dtype=torch_mod.long)
        attn_mask[i, max_len - len(ids):] = 1
    input_ids = input_ids.to(device)
    attn_mask = attn_mask.to(device)

    with torch_mod.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn_mask)
        logits = out.logits  # (batch, seq, vocab)
        log_probs = torch_mod.log_softmax(logits.float(), dim=-1)

    results = []
    for i, (ids, (start, end)) in enumerate(zip(fed_lists, windows)):
        pad_offset = max_len - len(ids)
        # position p (0-indexed into `ids`) predicts token ids[p+1]; we only
        # want predictions for token indices in [start, end), i.e. logits at
        # positions (start-1)..(end-2) predicting targets start..(end-1).
        doc_log_probs, doc_ranks, doc_entropies = [], [], []
        for target_idx in range(start, end):
            if target_idx == 0:
                continue  # token 0 has no preceding token to predict it from within `ids`
            t = pad_offset + target_idx - 1
            target_id = input_ids[i, pad_offset + target_idx].item()
            lp_t = log_probs[i, t]  # (vocab,)
            target_logprob = lp_t[target_id].item()
            rank = int((lp_t > lp_t[target_id]).sum().item()) + 1
            ent = float(-(lp_t.exp() * lp_t).sum().item())
            doc_log_probs.append(target_logprob)
            doc_ranks.append(rank)
            doc_entropies.append(ent)
        results.append({"log_probs": doc_log_probs, "ranks": doc_ranks, "entropies": doc_entropies})
    return results


def family_b_summary(scored, gagle_scores, window, offset_override=None):
    """window = (start, end) from compute_score_window, for THIS document.

    gagle_scores[j] corresponds to token index (start+j) by construction
    (slice_scores returns raw[start:end], so its own index 0 IS token
    index `start`). scored['log_probs'] corresponds to token indices
    start..end-1 EXCEPT it skips target_idx==0 (no preceding token to
    predict it from within the fed sequence) -- which only ever happens
    when start==0 (the short-doc branch; when start=WARMUP_DROP>0, 0 is
    never in the extracted range). That gives a DERIVED, non-guessed
    structural_offset of 1 when start==0 and 0 otherwise -- not an
    empirical unknown, just arithmetic. GAGLE_SCORE_INDEX_OFFSET (module
    constant, from --verify-alignment's sweep) is the SEPARATE, genuinely
    unknown residual (e.g. a BOS-token convention difference in how GAGLE's
    own scores were produced), applied on top.
    """
    log_probs = np.array(scored["log_probs"])
    ranks = np.array(scored["ranks"])
    entropies = np.array(scored["entropies"])
    start, _end = window
    structural_offset = 1 if start == 0 else 0
    total_offset = structural_offset + (GAGLE_SCORE_INDEX_OFFSET if offset_override is None else offset_override)

    n_scored = len(log_probs)
    n_gagle = len(gagle_scores) if gagle_scores is not None else 0
    pearson_r, mean_abs_diff = float("nan"), float("nan")
    if gagle_scores is not None and n_scored >= 2:
        lo = total_offset
        hi = lo + n_scored
        if lo >= 0 and hi <= n_gagle:
            gagle_aligned = np.asarray(gagle_scores[lo:hi])
            pearson_r = float(pearsonr(log_probs, gagle_aligned)[0])
            mean_abs_diff = float(np.mean(np.abs(log_probs - gagle_aligned)))
        # else: offset/lengths don't fit inside gagle_scores at all -- leave
        # NaN, but n_scored/n_gagle/total_offset below make this diagnosable
        # (a real alignment failure, not indistinguishable from "no data").

    rank_fracs = {f"GLTR_top{b}_frac": float(np.mean(ranks <= b)) for b in RANK_BUCKETS}

    return {
        "LogPPL_Mean": float(-np.mean(log_probs)) if n_scored else float("nan"),
        "LogPPL_Var": float(np.var(log_probs)) if n_scored else float("nan"),
        "LogPPL_Skew": float(skew(log_probs)) if n_scored > 2 else float("nan"),
        "LogPPL_Kurtosis": float(kurtosis(log_probs)) if n_scored > 3 else float("nan"),
        "Entropy_Mean": float(np.mean(entropies)) if n_scored else float("nan"),
        **rank_fracs,
        "Alignment_Pearson_R": pearson_r,
        "Alignment_Mean_Abs_Diff": mean_abs_diff,
        "Alignment_N_Scored": n_scored,
        "Alignment_N_Gagle": n_gagle,
        "Alignment_Total_Offset_Used": total_offset,
    }


def embedding_dispersion(embedder, text, gemma_total_tokens, mistral_total_tokens):
    ref_tokens = gemma_total_tokens or mistral_total_tokens
    word_budget = compute_word_budget(text, ref_tokens)
    text_used = truncate_preserving_structure(text, word_budget)
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text_used) if s.strip()]
    if len(sentences) < 2:
        return float("nan")
    embs = embedder.encode(sentences, convert_to_numpy=True, show_progress_bar=False)
    centroid = embs.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(embs, axis=1) * np.linalg.norm(centroid)
    cos_sim = (embs @ centroid.T).flatten() / np.clip(norms, 1e-8, None)
    return float(np.mean(1.0 - cos_sim))


OFFSET_SWEEP = [-1, 0, 1]


def verify_alignment(n_docs):
    torch_mod, device, dtype, tokenizers, models, _ = load_models()
    shard_files = sorted(glob.glob(os.path.join(MANIFEST_DIR, "*.parquet")))
    if not shard_files:
        print(f"[abort] no shards found in {MANIFEST_DIR}")
        sys.exit(1)

    checked = 0
    # keyed by (scorer, swept_offset) -> list of (pearson_r, mean_abs_diff)
    stats = collections.defaultdict(list)
    token_count_deltas = collections.defaultdict(list)
    for shard in shard_files:
        table = pq.read_table(shard)
        for row in table.to_pylist():
            if checked >= n_docs:
                break
            for sc, tok, model, sliced_key, total_key in [
                ("gemma-2b", tokenizers["gemma-2b"], models["gemma-2b"],
                 "gagle_gemma_sliced_scores", "gagle_gemma_total_tokens"),
                ("mistral-7b", tokenizers["mistral-7b"], models["mistral-7b"],
                 "gagle_mistral_sliced_scores", "gagle_mistral_total_tokens"),
            ]:
                gagle_sliced = row.get(sliced_key)
                gagle_total = row.get(total_key)
                if gagle_sliced is None or gagle_total is None:
                    continue
                ids = tok(row["text"])["input_ids"]
                delta = len(ids) - gagle_total
                token_count_deltas[sc].append(delta)
                print(f"[{sc}] id={row['id']} retok_total={len(ids)} gagle_total={gagle_total} delta={delta:+d}")
                window = compute_score_window(len(ids))
                if window is None:
                    continue
                scored = score_batch(torch_mod, model, tok, device, [ids], [window])[0]
                # Sweep the RESIDUAL offset (structural_offset is derived
                # automatically inside family_b_summary from `window`) so a
                # BOS-convention shift shows up as one offset in the sweep
                # scoring near-1.0 r while the others score badly.
                for swept in OFFSET_SWEEP:
                    summary = family_b_summary(scored, gagle_sliced, window, offset_override=(
                        (1 if window[0] == 0 else 0) + swept))
                    stats[(sc, swept)].append((summary["Alignment_Pearson_R"], summary["Alignment_Mean_Abs_Diff"]))
                best_r = max(OFFSET_SWEEP, key=lambda s: (stats[(sc, s)][-1][0] if not np.isnan(stats[(sc, s)][-1][0]) else -1))
                print(f"       best residual offset so far this doc: {best_r:+d} "
                      f"(r={stats[(sc, best_r)][-1][0]:.4f})")
            checked += 1
        if checked >= n_docs:
            break

    print("\n=== ALIGNMENT VERIFICATION SUMMARY ===")
    print("Token-count delta (retokenized - gagle_total); a CONSTANT non-zero value across all "
          "docs suggests a BOS/EOS convention difference, not a wrong checkpoint. A VARYING delta "
          "suggests a genuinely different tokenizer:")
    for sc, deltas in token_count_deltas.items():
        print(f"  {sc}: deltas={deltas}")

    ok = True
    best_overall = {}
    for sc in ["gemma-2b", "mistral-7b"]:
        print(f"\n  {sc}:")
        per_offset_mean = {}
        for swept in OFFSET_SWEEP:
            vals = stats.get((sc, swept), [])
            if not vals:
                continue
            rs = [v[0] for v in vals if not np.isnan(v[0])]
            diffs = [v[1] for v in vals if not np.isnan(v[1])]
            mean_r = np.mean(rs) if rs else float("nan")
            mean_diff = np.mean(diffs) if diffs else float("nan")
            per_offset_mean[swept] = (mean_r, mean_diff)
            print(f"    residual_offset={swept:+d}: mean_pearson_r={mean_r:.4f} mean_abs_diff={mean_diff:.4f}")
        if not per_offset_mean:
            ok = False
            continue
        best_swept = max(per_offset_mean, key=lambda s: per_offset_mean[s][0] if not np.isnan(per_offset_mean[s][0]) else -1)
        best_r, best_diff = per_offset_mean[best_swept]
        passed = best_r > ALIGNMENT_PEARSON_MIN and best_diff < ALIGNMENT_MEAN_ABS_DIFF_MAX
        ok = ok and passed
        best_overall[sc] = best_swept
        print(f"    -> best residual offset: {best_swept:+d} ({'PASS' if passed else 'FAIL'})")
    if not ok:
        print("\n[FAIL] No residual offset in the sweep reached the alignment threshold for at least "
              "one scorer. GEMMA_MODEL_ID/MISTRAL_MODEL_ID are likely wrong (or need a different "
              "revision/tokenizer). Do NOT run the full pass until this passes.")
        sys.exit(1)
    print(f"\n[PASS] Set GAGLE_SCORE_INDEX_OFFSET per scorer if not 0: {best_overall}. "
          f"(Currently this script uses ONE global GAGLE_SCORE_INDEX_OFFSET for both scorers -- "
          f"if the two best offsets differ, split it into a per-scorer dict before the full run.)")


def main(limit_shards=None):
    _ensure_dirs()
    torch_mod, device, dtype, tokenizers, models, embedder = load_models()
    done_shards = load_line_set(SHARD_CKPT_PATH)
    shard_files = sorted(glob.glob(os.path.join(MANIFEST_DIR, "*.parquet")))
    remaining = [s for s in shard_files if s not in done_shards]
    if limit_shards:
        remaining = remaining[:limit_shards]

    stats = collections.Counter()
    with open(OUT_PATH, "a") as fout:
        for i, shard in enumerate(remaining, 1):
            table = pq.read_table(shard)
            rows = table.to_pylist()
            doc_results = [
                {"id": r["id"], "split": r["split"], "domain": r["domain"],
                 "Label": r["Label"], "prompt_type": r["prompt_type"], "temp": r["temp"]}
                for r in rows
            ]

            # Batched per scorer, across documents in this shard -- NOT one
            # document at a time. score_batch already pads variable-length
            # (320-400 token) sequences within a batch; OOM shrinks the
            # CURRENT batch and retries just that slice, not the whole shard.
            for sc, tok, model, sliced_key in [
                ("gemma-2b", tokenizers["gemma-2b"], models["gemma-2b"], "gagle_gemma_sliced_scores"),
                ("mistral-7b", tokenizers["mistral-7b"], models["mistral-7b"], "gagle_mistral_sliced_scores"),
            ]:
                prefix = "Gemma" if sc == "gemma-2b" else "Mistral"
                usable_idx, usable_ids, usable_windows = [], [], []
                for idx, row in enumerate(rows):
                    ids = tok(row["text"])["input_ids"]
                    window = compute_score_window(len(ids))
                    if window is None:
                        doc_results[idx][f"{prefix}_B_available"] = False
                        stats[f"{sc}_skipped_short"] += 1
                        continue
                    usable_idx.append(idx)
                    usable_ids.append(ids)
                    usable_windows.append(window)

                pos = 0
                batch_size = BATCH_SIZE_INITIAL
                while pos < len(usable_idx):
                    batch_idx = usable_idx[pos:pos + batch_size]
                    batch_ids = usable_ids[pos:pos + batch_size]
                    batch_windows = usable_windows[pos:pos + batch_size]
                    try:
                        scored_batch = score_batch(torch_mod, model, tok, device, batch_ids, batch_windows)
                    except RuntimeError as e:
                        if "out of memory" in str(e).lower() and batch_size > 1:
                            batch_size = max(1, batch_size // 2)
                            torch_mod.cuda.empty_cache()
                            stats[f"{sc}_oom_retry"] += 1
                            continue  # retry the same `pos` at the smaller batch size
                        raise
                    for j, scored, window in zip(batch_idx, scored_batch, batch_windows):
                        summary = family_b_summary(scored, rows[j].get(sliced_key), window)
                        doc_results[j][f"{prefix}_B_available"] = True
                        for k, v in summary.items():
                            doc_results[j][f"{prefix}_{k}"] = v
                    pos += len(batch_idx)

            for idx, row in enumerate(rows):
                doc_results[idx]["Embedding_Dispersion"] = embedding_dispersion(
                    embedder, row["text"], row.get("gagle_gemma_total_tokens"), row.get("gagle_mistral_total_tokens"))
                stats["written"] += 1

            out_rows = doc_results
            for row in out_rows:
                fout.write(json.dumps(row) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            append_line(SHARD_CKPT_PATH, shard)
            done_shards.add(shard)
            print(f"[shard complete] {i}/{len(remaining)} ({os.path.basename(shard)}) written={stats['written']}")

    complete = len(done_shards) >= len(shard_files) and not limit_shards
    manifest = {
        "shards_total": len(shard_files), "shards_done": len(done_shards),
        "shards_missing": sorted(set(shard_files) - set(done_shards))[:20],
        "docs_written_this_run": stats["written"],
        "complete": bool(complete),
    }
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print("\n=== SUMMARY ===")
    for k, v in manifest.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verify-alignment", type=int, default=None, metavar="N",
                    help="Check N documents' tokenization/scoring against GAGLE's stored values "
                         "and exit WITHOUT writing feature-store output. Run this before any full run.")
    p.add_argument("--limit-shards", type=int, default=None)
    args = p.parse_args()
    if args.verify_alignment:
        verify_alignment(args.verify_alignment)
    else:
        main(limit_shards=args.limit_shards)
