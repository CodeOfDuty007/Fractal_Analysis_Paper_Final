# Extension 1 — Hybrid Fractal Detector for Real-World AI-Generated Text Detection

## Technical Implementation Plan (v1.0)

**Parent paper:** Alabdulmohsin & Steiner, *A Tale of Two Structures: Do LLMs Capture the Fractal Complexity of Language?* (arXiv:2502.14924, ICML 2025).
**Base assets:** GAGLE dataset (`ibomohsin/gagle`, 240k+ articles, precomputed token scores); original fractal-parameter code (Alabdulmohsin et al., 2024).
**Compute target:** single NVIDIA A100 (assume 80 GB; plan degrades gracefully to 40 GB).
**Scope:** Full Extension 1 — binary detection + generator-family ID + prompt-type ID + edited-vs-clean, with full robustness stress-testing, ablations, and a released benchmark.

---

## 0. Executive Summary

The parent paper is **diagnostic**: it shows that human text occupies a narrow band of fractal parameters (Hölder self-similarity exponent `S`, Hurst exponent `H`) while LLM output spreads widely, and that these parameters are computed **per corpus** — aggregating many documents, because `S` and `H` describe a stochastic process rather than a single realization.

Extension 1 converts this diagnostic into a **detector**. The core scientific bet, stated in Nikhil-RE2, is:

> *Fractal features are not sufficient alone, but they substantially improve robustness and cross-domain generalization when combined with modern statistical detectors.*

This plan operationalizes that bet across the four detection tasks and the full robustness protocol. It resolves the single biggest technical obstacle up front (Section 2), specifies four feature families precisely (Section 5), fixes the evaluation protocol before any modeling (Section 9), and sequences the work into six phases on one A100 (Section 12).

**Primary contribution if the hypothesis holds:** a released, robustly-evaluated hybrid detector + benchmark protocol showing fractal features add cross-domain and post-edit robustness that first- and second-order perplexity statistics do not provide.
**Contribution even if it fails:** a rigorous negative result — the conditions under which fractal features do and do not help — which is itself publishable given how few detection papers stress-test honestly.

---

## 1. Background — What We Inherit

### 1.1 Fractal parameters (exact definitions, Appendix B of the paper)

Both parameters are computed on the sequence of **token log-perplexity (surprisal) scores** `x_t = -log p(token_t | context)`. Let `X_t = Σ_{i≤t} x_i` be the integral (cumulative) process.

**Hölder / self-similarity exponent `S`.** Fix a small `ε`. For each scale (time lag) `τ`, let `p_ε(τ)` be the empirical probability of the event `{ |X_{t+τ} − X_t| ≤ ε }`. Then `S` is the slope of a log-log power-law fit:

```
p_ε(τ) ∼ τ^(−S)
```

Smaller `S` ⇒ more self-similar structure (rich detail at all scales). Human text has small `S`; weak LLM output drifts to large `S`.

**Hurst exponent `H`.** Rescaled-range (R/S) analysis on the increment process `x_t`. For window size `n`: mean-center `y_t = x_t − (1/t)Σx_k`, cumulate `Y_t = Σ y_k`, define range `R(n) = max_{t≤n} Y_t − min_{t≤n} Y_t` and scale `S(n) = stddev({x_k}_{k≤n})`. Then:

```
R(n)/S(n) ∼ n^H
```

`H ≈ 0.5` ⇒ no dependence (random); `H ≈ 1.0` ⇒ strong predictability (e.g. verbatim repetition). Natural language sits near `H ≈ 0.65`. `H` is the paper's strongest single predictor of output quality and correlates with `S` (Pearson 0.68).

**Original hyperparameters (reuse for reproducibility):** scales `τ ∈ {8,16,32,48,64,96,128,160,192,256,320}`, `ε = 10⁻²`; drop first 64 tokens (warm-up); require ≥400 tokens; clip to 400 tokens; bootstrap CIs with 10 resamples.

### 1.2 GAGLE dataset (our primary corpus)

- **Size / composition:** 240k+ articles. Domains: `wikipedia`, `big_patent`, `newsroom`, `scientific_papers`, `billsum` (≤1,000 seed articles/domain).
- **Generators:** `mistral-7b`, `gemma-2b` (pretrained + instruction-tuned).
- **Prompt types (8):** `continue_pt`, `continue_it`, `cot`, `short_keywords`, `keywords`, `summary`, `summary_keywords`, `excerpt`.
- **Temperatures:** `0`, `0.5`, `1`.
- **Per-record payload:** `original_text` (human ground truth) and `llm_text`, each paired with **precomputed `token_scores`** (log-probs) under **both** `gemma-2b` and `mistral-7b` scorers, plus `token_ids`/`token_texts`, plus a `llm_text_quality` rating.
- **Access:** `gagle.zip` (10.6 GB) + `GAGLE_Dataset.ipynb` loader. `andsteing/gagle` HF Space demonstrates the fractal computation and is our reference implementation.

**Why this matters:** the precomputed `token_scores` mean the fractal and perplexity feature families for the entire GAGLE corpus can be built **with zero LLM inference** — pure CPU/GPU numeric work. LLM inference (A100) is reserved for the parts GAGLE does not cover: paraphrasing/editing, embeddings, and out-of-distribution scoring (RAID, new generators).

---

## 2. The Central Methodological Problem (resolve first)

The paper estimates `S` and `H` over a **corpus** (a fixed cell of generator × temperature × prompt × scorer × domain), pooling many documents, because a single 400-token document does not contain enough independent increments to fit a stable power law. Detection, however, is **per document**. Naïvely fitting `S`/`H` on one document yields high-variance estimates — the failure mode that would make a fractal detector look worthless.

**Resolution — treat per-document fractal estimation as a first-class sub-problem, not a given.** Three mitigations, evaluated head-to-head in Phase 2:

1. **Windowed multi-estimate features.** Slide overlapping windows within a document; fit `S`/`H` per window; summarize by mean, variance, min, max, slope-of-drift. The **variance and drift** statistics are themselves discriminative and feed the "stability profile" idea reused in later extensions.
2. **Bootstrap over increments.** Reuse the paper's bootstrap (resample increments with replacement, ≥10–50 resamples) to attach a **confidence interval and slope-fit residual** to each document-level `S`/`H`. CI width and residual become features (a well-fit human document vs. a poorly-fit degenerate one).
3. **Scorer ensembling.** Compute fractal features under both the Gemma-2B and Mistral-7B score streams already in GAGLE and concatenate. The paper shows fractal parameters are largely scorer-invariant (RF predicts scoring model at 97%), so divergence between scorers is itself a signal.

**Acceptance gate for Phase 2:** document-level `S`/`H` estimates must achieve test-retest stability (split-half correlation across disjoint windows) above a pre-registered threshold (target ρ ≥ 0.6) before they are trusted as features. If they cannot, we pivot to **stability-profile features only** (variances/residuals), which is a legitimate and interesting fallback.

---

## 3. Problem Settings (Extension 1, Step 1)

Four tasks, built in order; each reuses the same feature store.

| # | Task | Label space | Unit | Notes |
|---|------|-------------|------|-------|
| T1 | Binary detection | human vs LLM | document | Core task; drives all infra. |
| T2 | Generator-family ID | {gemma-2b, mistral-7b} (extensible) | document | Uses only LLM-positive docs. Paper reports 97.8% with RF using rich predictors — a strong reference point. |
| T3 | Prompt-type ID | 8 GAGLE prompt types | document | Tests whether fractal structure encodes prompting regime (paper: prompting has the largest MI with S/H). |
| T4 | Edited vs non-edited LLM | clean vs edited | document | Requires the edited-data pipeline (Section 4.3); bridges to robustness. |

---

## 4. Datasets & Data Construction (Extension 1, Step 2)

### 4.1 Primary — GAGLE
Full ingest of `gagle.zip`. Build a normalized on-disk store (Parquet) keyed by `_id` with columns for text, all metadata (`dataset_name`, `model`, `prompt_type`, `temperature`), and both scorers' `token_scores`. Human rows are the `original_text` payloads; LLM rows are `llm_text`.

### 4.2 Augmentation — realistic + OOD benchmarks
- **RAID** (Dugan et al., 2024) — the paper itself validates on RAID (11 generators incl. ChatGPT/Cohere/Llama-2; Reddit/reviews domains). Primary **cross-domain / cross-generator** transfer test. Requires A100 scoring (Section 5.1).
- At least one recent real-world detection benchmark (e.g. a shared-task set with human-edited / lightly-revised text) to satisfy Step 2's "realistic detection benchmarks."
- Optional domain-specific corpus for a targeted transfer slice.

### 4.3 Edited / adversarial corpus (feeds T4 + robustness, built once)
For a sampled subset of GAGLE `llm_text`, generate an **attack cascade** `x⁽¹⁾…x⁽ᵏ⁾` of increasing edit distance (Extension 4 machinery, needed here for T4 and Step 7):

- light paraphrase, heavy paraphrase (A100 paraphraser, e.g. an instruction model or DIPPER-style),
- human-style revision (LLM-simulated + a small genuinely human-edited gold set for validation),
- sentence reordering, style transfer, typo/noise injection, summarize-then-expand.

Each edited variant is re-scored (Section 5.1) so its fractal/statistical features are computable. **Semantic-preservation guard:** every attacked sample passes a similarity check (embedding cosine + NLI) so we never count content-destroying edits as successful attacks (Extension 4, Step 7).

### 4.4 Splits (fixed before modeling — see Section 9)
Group-disjoint splits by **seed article** and by **domain** to prevent leakage (human `original_text` and its `llm_text` continuation must never straddle train/test). Define both an in-distribution split and a **leave-one-domain-out** + **leave-one-generator-out** protocol for transfer.

---

## 5. Feature Families (Extension 1, Step 3)

All features are computed per document (T1–T4) and cached in a versioned feature store. Four families, each independently ablatable (Section 8).

### 5.1 Scoring prerequisite (A100)
For GAGLE, reuse precomputed `token_scores` (no inference). For RAID/edited/new text, run a scoring pass with Gemma-2B and Mistral-7B (fp16, batched) to produce token log-probs. This is the only mandatory GPU step for feature extraction; budget it explicitly.

### 5.2 Family A — Fractal features
Per document, per scorer (Gemma-2B, Mistral-7B), using Section 2 machinery:
- `Ŝ`, `Ĥ` (document-level point estimates),
- bootstrap CI half-widths for each; slope-fit **residuals** (goodness of power-law fit),
- windowed summaries: mean/var/min/max/drift-slope of `S` and `H` across intra-document windows,
- scorer-divergence: `|Ŝ_gemma − Ŝ_mistral|`, `|Ĥ_gemma − Ĥ_mistral|`.

### 5.3 Family B — Token-level statistical features
- mean and variance of log-PPL; higher moments (skew/kurtosis),
- cross-perplexity (Gemma vs Mistral log-PPL ratio; the Hans et al. Binoculars-style normalization),
- token-rank histograms / GLTR-style bucket fractions (fraction of tokens in top-10/100/1000),
- entropy of the next-token distribution proxies where available.

### 5.4 Family C — Discourse / style features
- sentence-length mean and variability, paragraph-length variability,
- sentence-transition entropy, discourse-marker frequencies,
- embedding dispersion (sentence-embedding spread within a document; A100 embedding pass),
- lexical diversity (type-token ratio, self-repetition / n-gram repetition rate).

### 5.5 Family D — Perturbation / robustness-aware features
Computed as **deltas** between a document and its light-edit/paraphrase variant (Section 4.3):
- `ΔH`, `ΔS`, `Δlog-PPL` under a fixed canonical light edit,
- perturbation-response curve summaries (how features move across the attack cascade),
- multi-window variance of `Ĥ` before vs after edit (the "stability profile" invariant — hypothesized to be more attack-robust than raw `S`/`H`).

---

## 6. Unit of Detection (Extension 1, Step 4)

Evaluate three regimes on identical splits:
1. **Document-level** (primary; matches deployment).
2. **Sliding-window level** (window features aggregated → document score; also enables localization of AI spans).
3. **Corpus-level aggregation** (multi-document pooling — closest to the paper's native regime; upper-bound reference for how much signal exists).

Because fractal parameters stabilize over longer sequences, **document and multi-window aggregation are prioritized**; corpus-level is the reference ceiling, not the deliverable.

---

## 7. Baselines (Extension 1, Step 5)

Every hybrid model is compared against, on the same splits and metrics:
- **Perplexity-only** threshold detector (mean log-PPL).
- **DetectGPT / Fast-DetectGPT** zero-shot curvature detectors.
- **Binoculars** (cross-PPL normalization; Hans et al.).
- **Supervised text classifier** (fine-tuned encoder, e.g. RoBERTa-style) — the strongest learned baseline.
- **Any benchmark-reported strong baseline** native to RAID / the chosen realistic benchmark.

Baselines are re-run in-house (not just cited) so comparisons are attack-matched (Step 4 of Extension 4 logic).

---

## 8. Hybrid Models & Ablations (Extension 1, Steps 6 & 8)

**Model ladder (simplest first):**
1. Logistic regression (interpretable; coefficient inspection on fractal features).
2. Gradient boosting — XGBoost / LightGBM (primary tabular model).
3. Shallow MLP (captures nonlinear feature interactions).

For T2/T3 (multiclass) the same ladder with softmax/multiclass objectives; for T4 the binary ladder.

**Ablation grid (feature-family knockout, Step 8):**

| Config | A fractal | B log-PPL/stat | C style | D perturb |
|--------|:---------:|:--------------:|:-------:|:---------:|
| Fractal-only | ✓ | | | |
| Stat-only (baseline-ish) | | ✓ | | |
| Fractal + stat | ✓ | ✓ | | |
| Fractal + style | ✓ | | ✓ | |
| All (full hybrid) | ✓ | ✓ | ✓ | ✓ |
| All − fractal | | ✓ | ✓ | ✓ |

The **decisive comparison** is `All` vs `All − fractal`: it isolates the marginal contribution of fractal features to the hypothesis. Report per-domain and per-generator, not just pooled.

**Metrics tracked for every config (Step 6):** AUROC, F1, **TPR at fixed low FPR (1% and 5%)**, and cross-domain / cross-generator transfer gaps (train on N−1 domains, test on the held-out one).

---

## 9. Evaluation Protocol (fix before modeling)

- **Primary metrics:** AUROC, macro-F1, TPR@FPR=1%, TPR@FPR=5%. Low-FPR operating points matter most for real deployment and are where weak detectors collapse.
- **Transfer:** leave-one-domain-out and leave-one-generator-out AUROC; report the **drop** vs in-distribution as the headline robustness number.
- **Calibration:** ECE / reliability curves (sequence-level calibration is a stated motivation).
- **Statistical rigor:** bootstrap CIs over the test set for every headline metric; paired tests (DeLong for AUROC) for `All` vs `All − fractal`; correction for the ablation-grid multiple comparisons.
- **Pre-registration:** freeze splits, metrics, and the primary hypothesis test before touching test folds. No test-set feedback into feature/model design.

---

## 10. Robustness Stress-Testing (Extension 1, Step 7 + Extension 4 depth)

Evaluate every detector (baselines + hybrids) under identical attacks from Section 4.3:
paraphrasing (light/heavy), spelling/typo noise, human revision, style transfer, sentence reordering, prompt changes, and **model-family shift** (train on Gemma-scored, test on Mistral-scored, and GAGLE→RAID).

**Quantities reported:**
- post-attack AUROC and TPR@1%FPR (absolute + degradation vs clean),
- fractal distortion `D_H = |Ĥ(x) − Ĥ(x⁽ᵏ⁾)|`, `D_S = |Ŝ(x) − Ŝ(x⁽ᵏ⁾)|`, benchmarked against **human-to-human** editing distortion (is the LLM signature more or less edit-stable than genuine human revision?),
- **edit-aware training** arm: add attacked examples to training with original-features, edited-features, and difference-features — test whether this closes the robustness gap.

**Verdict framing (pre-committed, three outcomes):** fractal features are (a) robust, (b) fragile, or (c) fragile alone but robust in fusion. All three are reportable; (c) is the hypothesized and most likely result.

---

## 11. Repository Architecture

```
fractal-detector/
├── README.md
├── pyproject.toml / requirements.txt         # pinned: torch, transformers, xgboost,
│                                             #   lightgbm, scikit-learn, numpy, scipy,
│                                             #   datasets, sentence-transformers, pandas, pyarrow
├── configs/                                  # hydra/yaml: data, features, models, eval, attacks
├── data/
│   ├── ingest_gagle.py                       # unzip → normalized Parquet store
│   ├── ingest_raid.py
│   ├── build_edits.py                        # attack-cascade generation (A100)
│   └── splits.py                             # group-disjoint, LODO / LOGO
├── fractal/
│   ├── holder.py                             # S: p_ε(τ) ∼ τ^{-S}   (port of orig. code)
│   ├── hurst.py                              # H: R/S ∼ n^H
│   ├── estimators.py                         # windowing, bootstrap CIs, residuals, drift
│   └── validate_reproduction.py             # reproduce paper's corpus-level S/H (Section 13)
├── features/
│   ├── fractal_features.py                   # Family A
│   ├── stat_features.py                      # Family B (log-PPL, cross-PPL, GLTR)
│   ├── style_features.py                     # Family C (discourse, embeddings)
│   ├── perturb_features.py                   # Family D (deltas, stability profiles)
│   └── feature_store.py                      # versioned Parquet cache, keyed by _id
├── scoring/
│   └── score_texts.py                        # A100 log-prob scoring (Gemma-2B, Mistral-7B)
├── models/
│   ├── logreg.py  xgb.py  mlp.py
│   └── train.py  predict.py
├── baselines/
│   ├── perplexity.py  fast_detectgpt.py  binoculars.py  supervised_roberta.py
├── eval/
│   ├── metrics.py                            # AUROC, F1, TPR@FPR, ECE, DeLong
│   ├── transfer.py                           # LODO / LOGO
│   ├── robustness.py                         # attack-matched evaluation
│   └── report.py                             # tables + figures
├── notebooks/                                # error analysis (Step 9 release artifact)
└── tests/                                     # unit tests incl. fractal reproduction gate
```

Everything routes through the **feature store** so models, baselines, ablations, and robustness runs all read identical cached features — the single most important design decision for reproducibility and for keeping A100 hours down.

---

## 12. Compute Plan & Phasing (single A100)

GPU is needed only for: (i) scoring non-GAGLE / edited text, (ii) generating edits/paraphrases, (iii) embeddings, (iv) the supervised RoBERTa baseline. All fractal/tabular work is CPU-bound and parallelizable.

| Phase | Goal | GPU intensity | Exit criterion |
|-------|------|---------------|----------------|
| **P0 Reproduction** | Ingest GAGLE; reproduce corpus-level `S`/`H` trends from the paper using precomputed scores | none | Reproduced curves match paper within tolerance (Section 13) |
| **P1 Feature store** | Families A–C on all of GAGLE (precomputed scores) | none | Cached features for full GAGLE; sanity distributions match paper |
| **P2 Doc-level fractal validation** | Solve Section 2; pass stability gate | none | Split-half ρ ≥ 0.6 **or** documented pivot to stability-profile features |
| **P3 T1 binary + baselines** | Model ladder + all baselines, in-distribution + LODO/LOGO | med (baselines, RoBERTa) | `All` vs `All − fractal` result with CIs |
| **P4 Edits + robustness + T4** | Build attack cascade; Family D; Step-7 stress tests; edit-aware arm | **high** (paraphrase + re-score) | Full robustness tables; three-outcome verdict |
| **P5 T2/T3 + RAID transfer** | Generator-family & prompt-type ID; GAGLE→RAID | med (RAID scoring) | Multiclass + cross-corpus results |
| **P6 Release** | Feature-extraction code, benchmark protocol, robust eval scripts, error-analysis notebooks (Step 9) | none | Reproducible repo + writeup |

Rough A100 budget concentrates in P4 (re-scoring every edited variant × 2 scorers) and P5 (RAID). Sampling caps (e.g. edit-cascade on a stratified GAGLE subset) keep this to days, not weeks.

---

## 13. Verification & Validation

1. **Reproduction gate (P0):** re-derive the paper's headline corpus-level findings from precomputed scores — human `S`/`H` occupy a narrow band, `H ≈ 0.65` for natural language, `S`/`H` widen for high-temperature/instruction-tuned generation. If our fractal code cannot reproduce these, no downstream result is trustworthy. Cross-check numerically against the `andsteing/gagle` Space implementation.
2. **Unit tests:** synthetic processes with known `H` (fractional Brownian motion at set Hurst values) to validate the R/S estimator; known self-similar processes to validate the `S` estimator.
3. **Leakage audit:** confirm no seed article or its continuation crosses splits; confirm scorer/generator identity isn't trivially predictable from an artifact.
4. **Statistical validation:** DeLong paired AUROC test for the decisive `All` vs `All − fractal` comparison; bootstrap CIs on all headline numbers.
5. **Independent verification pass:** before writeup, a second review (or subagent) re-runs the eval scripts from cached features to confirm the reported tables regenerate exactly.

---

## 14. Mapping to Extension 1's Nine Steps (coverage check)

| Extension 1 step | Covered in |
|------------------|-----------|
| 1. Define problem setting | §3 (T1–T4) |
| 2. Assemble datasets | §4 (GAGLE + RAID + realistic + edited) |
| 3. Create feature groups | §5 (Families A–D) |
| 4. Decide unit of detection | §6 (doc / window / corpus) |
| 5. Build baselines | §7 |
| 6. Train hybrid models | §8 (model ladder + metrics) |
| 7. Stress-test robustness | §10 |
| 8. Ablation studies | §8 (knockout grid) |
| 9. Publish as benchmark | §11 repo + §12 P6 release |

---

## 15. Risks & Mitigations

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| Per-document `S`/`H` too noisy to detect on | High | §2 stability gate; pivot to stability-profile features; multi-window + bootstrap; corpus-level ceiling tells us how much signal is recoverable. |
| Fractal features add nothing over log-PPL | Medium | Pre-committed as a valid negative result; low-FPR and transfer slices are where fractal features most plausibly help even if pooled AUROC doesn't move. |
| GAGLE tokenizer/scorer artifacts mistaken for signal | Medium | Dual-scorer features + scorer-divergence controls; leakage audit; RAID cross-corpus check. |
| A100 time blows up on re-scoring edits | Medium | Stratified sampling caps; fp16 batched scoring; cache aggressively in feature store. |
| Attacks destroy content, inflating "robustness" | Medium | Semantic-preservation guard (embedding + NLI) on every attacked sample. |
| Overfitting to GAGLE's 2 generators | Medium | LOGO protocol + RAID transfer as the headline generalization test. |

---

## 16. Immediate Next Actions

1. Approve/adjust this plan and the pre-registered primary hypothesis test (`All` vs `All − fractal`, DeLong on TPR@1%FPR + AUROC).
2. Stand up the repo skeleton (§11) and pin dependencies.
3. P0: ingest `gagle.zip`, port the Hölder/Hurst estimators, pass the reproduction gate against the `andsteing/gagle` Space.
4. Lock splits (§4.4) and the evaluation harness (§9) before any model is trained.

---

*Prepared as the planning deliverable for Extension 1. Extensions 2–6 (long-form, multilingual, adversarial depth, fractal-aware decoding, continual benchmark) reuse this feature store and evaluation harness; hooks for them are noted inline (stability profiles, attack cascade, transfer protocol).*
