# Extension 1 — P0/P1 Addendum: No GPU, 20GB Disk (Laptop-Constrained)

**Supersedes, for P0–P2 only:** the "download full `gagle.zip`, extract, then process" flow in the main Technical Plan and Phase-Wise Execution Plan. P3 onward is unaffected in structure — only its start date shifts until GPU returns.

**Constraint:** 20GB free disk, no GPU. `gagle.zip` alone is 10.6GB compressed; full extraction (text + per-token float score arrays × 2 scorers × 2 text variants × 240k docs) will very likely exceed 20GB on its own. A full-download-then-extract approach is not safe as designed.

---

## 1. Core strategy shift: subset-first, backfill later

Do not treat "ingest all of GAGLE" as a P0/P1 prerequisite. P0's reproduction gate and P1/P2's methodology validation do not need the full 240k-document corpus — they need enough documents per stratification cell (domain × generator × prompt-type × temperature) to fit a power law and check reliability. A **stratified subset (a few thousand documents)** is sufficient to:
- reproduce the paper's corpus-level `S`/`H` trends (P0),
- build and sanity-check the feature pipeline (P1),
- run the split-half reliability gate (P2).

Full-corpus processing becomes a P3-adjacent task, run once real compute (A100 or a bigger machine) is back — at that point it's a mechanical re-run of the same, already-validated pipeline, not new development. This decouples "prove the pipeline works" from "scale it up," which is the right order regardless of hardware.

## 2. Disk-safe ingestion — try partial extraction first, fall back to stream-and-delete

`_id` values like `wikip-gemma-2b-extend-0.5-00013-of-00256--513` indicate the zip's internal contents are sharded (~256 pieces per domain/model combination), and the HF file browser flags pickle contents inside the archive. Two ingestion paths, in order of preference:

**Path A — remote partial read (try first, untested from here since huggingface.co is blocked in my sandbox's network allowlist — verify on your laptop):**
```bash
pip install remotezip
python3 - <<'EOF'
from remotezip import RemoteZip
url = "https://huggingface.co/datasets/ibomohsin/gagle/resolve/main/gagle.zip"
with RemoteZip(url) as z:
    names = z.namelist()
    print(len(names), names[:20])   # inspect shard naming before pulling anything
EOF
```
If HF's CDN honors HTTP Range requests (likely — it's the standard for their storage backend), this reads only the zip's central directory and lets you extract **specific shard files** without downloading the other ~9GB. Pull a handful of shards spanning multiple domains/models/temperatures for your stratified subset — likely well under 1GB total.

**Path B — fallback if Path A fails (range requests unsupported, or archive layout doesn't cooperate):**
Download the full zip once, but process-and-delete per shard instead of bulk-extracting:
```bash
# 1. Download the archive (10.6GB — leaves ~9.4GB headroom)
huggingface-cli download ibomohsin/gagle gagle.zip --repo-type dataset --local-dir ./raw

# 2. Extract ONE shard at a time, process it, delete it, move to the next
python3 ingest_stream.py --zip ./raw/gagle.zip --shard-pattern "*wikip*00013*" \
    --out feature_store/v1_gagle.parquet --delete-after-process
```
Peak disk usage stays near (zip size + one shard), not (zip size + everything extracted). Delete `gagle.zip` itself once you've pulled what you need for the subset; re-download later only if scaling to the full corpus before Path A becomes viable.

## 3. Merge P1 and P2 into one streaming pass (avoid reading raw data twice)

P2's split-half reliability check needs the same raw per-token score arrays that P1's Family A/B features are computed from. On a disk-constrained machine, don't extract raw shard data, process it for P1, discard it, then re-extract for P2. Instead, for each shard/document processed:
1. Compute Family A (fractal: `Ŝ`, `Ĥ`, bootstrap CIs, windowed stats) and Family B (statistical: log-PPL moments, cross-PPL, rank buckets) — write to `feature_store/v1_gagle.parquet`.
2. **In the same pass**, before discarding the raw token-score array, run the P2 split-half reliability computation on that document and append the result to `p2_reliability_report`.
3. Drop the raw extracted shard file.

This turns P1+P2 into a single streaming job instead of two, which matters when raw data can't be kept around.

## 4. Defer the one GPU-dependent feature, don't block on it

Family C's embedding-dispersion sub-feature is the only piece in P0–P2 that assumed a GPU pass. On CPU-only:
- Compute every **other** Family C sub-feature now (sentence/paragraph length variability, transition entropy, discourse markers, lexical diversity — all pure text statistics, no model needed).
- Leave the embedding-dispersion column as `NaN`/stubbed in the feature schema, explicitly flagged in `feature_manifest.json` as "pending GPU backfill."
- Do **not** install `torch`/`sentence-transformers` yet — skip that dependency weight entirely until backfill time, since a CPU-only torch install alone can eat 1–2GB of your 20GB budget for a feature you can't productively compute at scale on CPU anyway.
- Backfill task (runs once A100 is available again): load the frozen `_id` list from the feature store, re-run only the embedding pass, join the results in by `_id`. No other feature needs to be recomputed.

## 5. Concrete disk budget (Path A, recommended)

| Item | Size |
|---|---|
| Selected shards (Path A) or one zip + rolling shard (Path B) | ~0.5–2GB (A) / ~10.6GB + ~0.2GB (B) |
| Python venv + deps (numpy, scipy, pandas, pyarrow, scikit-learn, remotezip — **no torch**) | ~0.5–1GB |
| `feature_store/v1_gagle.parquet` (aggregated scalar features, not raw arrays) | Low — hundreds of MB even at full-corpus scale |
| Working headroom | Rest |

Path A leaves the large majority of your 20GB free. Path B is tight but workable if you delete the zip promptly after extraction and never bulk-extract.

## 6. Updated task order for right now

1. On the laptop, test Path A (`remotezip` listing) first — costs nothing but a HEAD-style request.
2. If viable: pull a stratified set of shards (aim for a few thousand docs spanning all 5 domains, both generators, several prompt types/temperatures).
3. If not viable: full download → shard-by-shard stream/process/delete (Path B script above).
4. Run P0 (estimator port + reproduction gate) and the merged P1+P2 streaming pass (Section 3) on the subset.
5. Skip embedding-dispersion; stub + flag it.
6. Everything else in P0–P2 (fractal math, statistical features, discourse features, reliability gate, unit tests) proceeds exactly as originally planned — none of it needed a GPU to begin with.

## 7. What changes when A100 access returns

- Re-run the same ingestion pipeline (Path A preferred) to scale from the subset to the full 240k corpus — mechanical, not new development, since the code is already validated.
- Run the deferred embedding-dispersion backfill pass.
- Resume the Phase-Wise plan at P3 exactly as written; nothing about P3–P6 needs to change.

**Net effect on timeline:** minimal. P0–P2 were CPU-bound by design even in the original plan (Section on Compute Plan already flagged them as "none"/CPU-heavy); the only casualty is the embedding sub-feature, which is one column out of dozens and explicitly non-blocking.
