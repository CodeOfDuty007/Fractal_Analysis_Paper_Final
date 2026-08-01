# Extension 1 — Phase-Wise Execution Plan

**Companion to:** `Extension1_Technical_Plan.md`
**Compute:** single NVIDIA A100 (assume 80 GB), solo researcher.
**Reading key for each phase:** *Objective → Tasks → Inputs (from previous phase) → Compute → Outputs handed forward → Exit gate.*

The design principle throughout: **every phase writes immutable, versioned artifacts to a shared feature store, and the next phase reads only those artifacts.** GPU work is front-loaded once per data slice and never repeated — downstream phases are cheap re-reads.

---

## Dependency Graph (at a glance)

```
P0 Reproduction ─► P1 Feature store ─► P2 Doc-level fractal gate ─┐
                                                                   ▼
                                        P3 Binary (T1) + baselines ─► P5 T2/T3 + RAID transfer ─► P6 Release
                                                                   │                              ▲
                                                                   └─► P4 Edits + robustness (T4) ─┘
```

P4 and P5 both depend on P3's frozen harness; P6 depends on all. P4 is the GPU-heavy critical path.

---

## Phase P0 — Reproduction & Environment

**Objective.** Establish that our fractal code reproduces the parent paper's corpus-level findings before any detector work. Nothing downstream is trustworthy until this gate passes.

**Tasks.**
1. Provision environment; pin dependencies (`torch`, `transformers`, `datasets`, `xgboost`, `lightgbm`, `scikit-learn`, `sentence-transformers`, `scipy`, `numpy`, `pandas`, `pyarrow`). Verify A100 CUDA stack.
2. Download and unzip `gagle.zip` (10.6 GB); run `ingest_gagle.py` → normalized Parquet store keyed by `_id`, columns: text, `dataset_name`, `model`, `prompt_type`, `temperature`, and both scorers' `token_scores`.
3. Port the Hölder (`p_ε(τ)∼τ^−S`) and Hurst (R/S, `R(n)/S(n)∼n^H`) estimators from Alabdulmohsin et al. (2024); reuse `τ∈{8,16,32,48,64,96,128,160,192,256,320}`, `ε=10⁻²`, drop-first-64, require ≥400 tokens, clip-to-400, bootstrap-10.
4. Unit-test estimators on synthetic signals with known Hurst (fractional Brownian motion) and known self-similarity.
5. Reproduce corpus-level trends from precomputed scores: narrow human `S`/`H` band, `H≈0.65` for natural language, widening under high temperature / instruction tuning. Numerically cross-check against the `andsteing/gagle` HF Space.

**Inputs.** None (bootstrap phase).
**Compute.** Negligible GPU (scoring already in GAGLE); CPU + disk bound.
**Outputs handed forward.**
- `gagle_store/` — normalized Parquet corpus (feeds every later phase).
- `fractal/` — validated `holder.py`, `hurst.py`, `estimators.py` (windowing, bootstrap, residuals).
- `reproduction_report.md` — reproduced curves + tolerance check.
**Exit gate.** Reproduction curves match the paper within tolerance **and** estimators pass fBm unit tests. If fail → debug estimators before proceeding (do not advance).

---

## Phase P1 — Feature Store (Families A–C, GAGLE)

**Objective.** Compute all cheap (no-inference) features for the entire GAGLE corpus and cache them.

**Tasks.**
1. **Family A (fractal):** per document, per scorer (Gemma-2B, Mistral-7B): `Ŝ`, `Ĥ`, bootstrap CI half-widths, slope-fit residuals, windowed mean/var/min/max/drift of `S` and `H`, scorer-divergence terms.
2. **Family B (statistical):** mean/var/skew/kurtosis of log-PPL; cross-PPL (Gemma vs Mistral); GLTR-style rank-bucket fractions (top-10/100/1000).
3. **Family C (style/discourse):** sentence- and paragraph-length variability, sentence-transition entropy, discourse-marker frequencies, lexical diversity / n-gram repetition. (Embedding-dispersion sub-feature deferred to a short A100 pass — see note.)
4. Write everything to `feature_store/` (versioned Parquet, keyed by `_id`, one row per document with a `label`, `domain`, `generator`, `prompt_type`, `temperature`, `scorer` provenance block).
5. Sanity-check feature distributions against P0 corpus trends (aggregate of per-doc `S`/`H` should recover the corpus band).

**Inputs.** `gagle_store/`, validated `fractal/`.
**Compute.** CPU-heavy, embarrassingly parallel across documents. One short A100 pass **only** for Family-C embedding dispersion (batched sentence embeddings over GAGLE).
**Outputs handed forward.**
- `feature_store/v1_gagle.parquet` — Families A–C for all GAGLE docs. **This is the workhorse artifact for P3.**
- `feature_manifest.json` — column schema + feature definitions (version-locked).
**Exit gate.** Feature store complete for full GAGLE; no NaN/degenerate columns; per-doc aggregates reconcile with P0.

---

## Phase P2 — Document-Level Fractal Validation Gate

**Objective.** Resolve the plan's central risk: are per-document `S`/`H` stable enough to detect on? Pre-registered gate.

**Tasks.**
1. Compute split-half reliability: for each document, fit `S`/`H` on disjoint window sets; measure split-half correlation (ρ) across the corpus.
2. Compare three stabilization strategies from Technical Plan §2: windowed multi-estimate, increment bootstrap, scorer ensembling. Rank by reliability.
3. Decision: if ρ ≥ 0.6 → trust point estimates as features. If ρ < 0.6 → **pivot**: drop raw `Ŝ`/`Ĥ` point features, keep only **stability-profile** features (variances, residuals, drift, scorer-divergence) and record the pivot.
4. Emit the final fractal-feature whitelist for modeling.

**Inputs.** `feature_store/v1_gagle.parquet`.
**Compute.** CPU only.
**Outputs handed forward.**
- `fractal_feature_whitelist.json` — the exact Family-A columns P3+ may use.
- `p2_reliability_report.md` — ρ results + pivot decision.
**Exit gate.** Reliability documented and a whitelist committed (pass **or** justified pivot). Either outcome unblocks P3.

---

## Phase P3 — Binary Detection (T1) + Baselines + Splits

**Objective.** First real detector: human vs LLM, with the full model ladder, ablation grid, and all baselines, on frozen splits. Produces the headline `All` vs `All−fractal` result.

**Tasks.**
1. **Freeze splits** (`splits.py`): group-disjoint by seed article; in-distribution split + leave-one-domain-out (LODO) + leave-one-generator-out (LOGO). Freeze the eval harness (`eval/metrics.py`: AUROC, macro-F1, TPR@1%FPR, TPR@5%FPR, ECE, DeLong).
2. Train model ladder — logistic regression, XGBoost/LightGBM, shallow MLP — on the ablation grid (fractal-only, stat-only, fractal+stat, fractal+style, all, all−fractal).
3. Run baselines in-house on identical splits: perplexity-threshold, Fast-DetectGPT, Binoculars, supervised RoBERTa.
4. Evaluate in-distribution + LODO + LOGO; bootstrap CIs; DeLong paired test for `All` vs `All−fractal`.
5. Error-analysis pass on false positives/negatives.

**Inputs.** `feature_store/v1_gagle.parquet`, `fractal_feature_whitelist.json`.
**Compute.** Medium GPU — Fast-DetectGPT perturbation scoring + RoBERTa fine-tuning on A100. Tabular models are CPU.
**Outputs handed forward.**
- `splits/` — **frozen** split definitions (reused unchanged by P4/P5 — critical for comparability).
- `eval/` harness — frozen metric + transfer code.
- `models/t1/` — trained hybrid models + baseline checkpoints.
- `results/p3_t1.parquet` + `results/p3_tables.md` — headline numbers.
**Exit gate.** Decisive comparison reported with CIs on frozen splits; harness locked.

---

## Phase P4 — Edits, Robustness & T4 (GPU-heavy critical path)

**Objective.** Build the attack cascade, compute perturbation features (Family D), stress-test every detector, and train the edited-vs-clean task (T4).

**Tasks.**
1. **Build edits** (`build_edits.py`, A100): on a stratified GAGLE `llm_text` subset, generate attack cascade `x⁽¹⁾…x⁽ᵏ⁾` — light/heavy paraphrase, LLM-simulated human revision, sentence reorder, style transfer, typo/noise, summarize-then-expand. Include a small genuinely human-edited gold set.
2. **Semantic-preservation guard:** embedding-cosine + NLI filter; discard content-destroying edits.
3. **Re-score** every surviving edited variant with both Gemma-2B and Mistral-7B (A100) → token log-probs.
4. Recompute Families A–C on edited variants; compute **Family D** (Δ`H`, Δ`S`, Δlog-PPL, perturbation-response curves, pre/post multi-window variance) → append to feature store.
5. **Robustness eval:** re-run all P3 detectors + baselines under each attack; report post-attack AUROC + TPR@1%FPR and degradation vs clean; compute `D_H`,`D_S` vs human-to-human editing distortion.
6. **Edit-aware training arm:** add attacked examples with original/edited/difference features; measure whether the robustness gap closes.
7. **T4:** train edited-vs-clean classifier on the ladder.

**Inputs.** `splits/` (frozen), `feature_store/v1_gagle.parquet`, P3 models, `fractal_feature_whitelist.json`.
**Compute.** **High GPU** — paraphrase generation + re-scoring every edited variant × 2 scorers. Dominant A100 cost of the project; controlled by the stratified sampling cap.
**Outputs handed forward.**
- `feature_store/v2_edited.parquet` — Families A–D on edited data.
- `results/p4_robustness.md` — robustness tables + three-outcome verdict (robust / fragile / fragile-alone-robust-in-fusion).
- `models/t4/` — edited-vs-clean models; edit-aware detector variants.
**Exit gate.** Full attack-matched robustness tables produced; verdict committed.

---

## Phase P5 — Generator-Family (T2), Prompt-Type (T3) & RAID Transfer

**Objective.** Multiclass tasks + the headline cross-corpus generalization test.

**Tasks.**
1. **T2 (generator-family ID):** multiclass over {gemma-2b, mistral-7b} on LLM-positive docs, model ladder; compare to the paper's ~97.8% RF reference.
2. **T3 (prompt-type ID):** multiclass over the 8 GAGLE prompt types (tests whether fractal structure encodes prompting regime).
3. **RAID ingest + scoring** (`ingest_raid.py`, A100): score RAID with Gemma-2B/Mistral-7B; compute Families A–C.
4. **Cross-corpus transfer:** train on GAGLE, test on RAID (11 generators, new domains) → the strongest external validity check; report AUROC drop.
5. Consolidate transfer results (LODO, LOGO, GAGLE→RAID) into one generalization table.

**Inputs.** `splits/`, `feature_store/v1_gagle.parquet`, frozen `eval/` harness, `fractal_feature_whitelist.json`.
**Compute.** Medium GPU — RAID scoring (one pass, size-dependent). Tabular training CPU.
**Outputs handed forward.**
- `feature_store/v3_raid.parquet` — RAID features.
- `results/p5_multitask_transfer.md` — T2/T3 + cross-corpus tables.
**Exit gate.** Multiclass + GAGLE→RAID results with CIs.

---

## Phase P6 — Release & Writeup

**Objective.** Turn the project into a reproducible benchmark contribution (Extension 1, Step 9).

**Tasks.**
1. Package feature-extraction code, benchmark protocol, robust-eval scripts, error-analysis notebooks.
2. Regenerate every headline table from cached features via a single `make report` (reproducibility check).
3. **Independent verification pass** (second reviewer or subagent) re-runs eval from the feature store; confirm tables regenerate exactly.
4. Write the paper draft; assemble figures; finalize repo README + data card.

**Inputs.** All `results/*`, all `feature_store/*`, frozen `eval/`.
**Compute.** None.
**Outputs handed forward.** Public repo + benchmark + manuscript.
**Exit gate.** One-command reproduction of headline results confirmed by independent pass.

---

## Artifact Handoff Summary

| Phase | Key artifact produced | Consumed by |
|-------|----------------------|-------------|
| P0 | `gagle_store/`, validated `fractal/` | P1 (all) |
| P1 | `feature_store/v1_gagle.parquet` | P2, P3, P4, P5 |
| P2 | `fractal_feature_whitelist.json` | P3, P4, P5 |
| P3 | `splits/` (frozen), `eval/` harness, `models/t1/` | P4, P5, P6 |
| P4 | `feature_store/v2_edited.parquet`, robustness verdict | P6 |
| P5 | `feature_store/v3_raid.parquet`, transfer tables | P6 |
| P6 | Public repo + benchmark + manuscript | — |

The two irreversible commitments are **`splits/` (frozen at P3)** and the **`eval/` harness** — every subsequent number must be computed against them for comparability.

---

## Suggested Completion Time (separate estimate)

Assumes one researcher, one A100, part of the work overlaps (P4 and P5 can run in parallel once P3's harness is frozen). Ranges are optimistic / expected / pessimistic in **calendar weeks**.

| Phase | Optimistic | Expected | Pessimistic | Main uncertainty |
|-------|:---------:|:--------:|:-----------:|------------------|
| P0 Reproduction | 0.5 | 1 | 2 | Matching the paper's estimator exactly |
| P1 Feature store | 1 | 1.5 | 2.5 | Feature-engineering edge cases at scale |
| P2 Doc-level gate | 0.5 | 1 | 2 | If reliability fails → pivot + rework |
| P3 Binary + baselines | 1.5 | 2.5 | 4 | Baseline reimplementation (Fast-DetectGPT, RoBERTa) |
| P4 Edits + robustness | 2 | 3.5 | 6 | GPU critical path; attack generation + re-scoring |
| P5 T2/T3 + RAID | 1 | 2 | 3 | RAID scoring + ingestion |
| P6 Release + writeup | 1.5 | 2.5 | 4 | Paper writing + reproduction hardening |

**Sequential total (no overlap):** ~8 / **14** / 23.5 weeks.
**With P4 ∥ P5 overlap after P3:** ~7 / **12** / 20 weeks.

**Realistic planning figure: ~3 months (12–14 weeks)** to a submittable result, with P4 as the schedule risk. Compression levers: cap the P4 attack cascade to a stratified subset first (expand later), defer T3 if timeline slips (it's the least load-bearing task), and parallelize baseline reimplementation with feature work in P1–P2.

**Milestone checkpoints worth pre-committing:**
- End of P2 → *"can we detect per-document at all?"* (kill/pivot decision).
- End of P3 → *"do fractal features beat `All−fractal`?"* (core hypothesis, first read).
- End of P4 → *"do they survive edits?"* (the paper's strongest claim).
