# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A research pipeline for detecting AI-generated text via **multifractal analysis** of token-level "surprise" (log-probability) scores, built on the GAGLE dataset (`ibomohsin/gagle`) and the paper *A Tale of Two Structures: Do LLMs Capture the Fractal Complexity of Language?* (Alabdulmohsin & Steiner, arXiv:2502.14924). It treats a document's sequence of token surprisal values as a 1D trajectory and fits two power-law exponents — the Hurst exponent (`H`, long-range dependence) and Hölder exponent (`S`, self-similarity/roughness) — to see whether they separate human from LLM text robustly enough to be useful ML features (as opposed to just a descriptive finding).

`context.md` has the full narrative: Part I is the original reconstruction (the "Fractal Gap" finding); Part II is the current extension, whose headline result is that adding deep 64-scale fractal residuals *hurts* cross-domain generalization, and a lightweight LightGBM model on 8 baseline (perplexity + semantic) features generalizes better. `Extension1_Technical_Plan.md`, `Extension1_PhaseWise_Execution_Plan.md`, and `Extension1_P0P1_Laptop_Addendum.md` describe the planned/in-progress next phase (binary detection + generator-family ID + adversarial robustness testing on GAGLE + RAID). Treat these `.md` files as living design docs, not as a description of code that already exists — most of the pipeline stages they describe (`build_features.py`, `run_architecture_showdown.py`, `recover_victim_texts.py`, `gen_all_attacks.py`) are not yet in the repo.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

No test suite, linter, or build step exists in this repo — it's a sequence of standalone scripts run manually against data files.

## Pipeline (run in order)

Each stage reads the previous stage's output file from the working directory (not via CLI args or config — paths are hardcoded at the top/bottom of each script).

1. **`src/hf_extractor.py`** — streams the `ibomohsin/gagle` HF dataset, pulls precomputed `gemma-2b` token scores for paired human/LLM text, slices tokens `[64:464]` (drops a 64-token warmup window, caps at 400 tokens), writes `fractal_scores.jsonl`.
2. **`src/scorer.py`** — alternative/from-scratch scoring path: runs `google/gemma-2-2b` itself over raw text to compute token log-probabilities (needs `torch` + GPU for realistic speed), same warmup/clip windowing, resumable via an `id` dedup set, writes/appends to `fractal_scores.jsonl`.
3. **`src/fractal_math.py`** — the math core. Converts a score sequence into a cumulative trajectory, then:
   - `calc_H` — rescaled-range (R/S) analysis across `scale = [8,16,32,48,64,96,128,160,192,256,320]` → Hurst exponent via log-log linregress.
   - `calc_S` — displacement-probability scaling (`p_ε(τ) ~ τ^-S`) over the same scales → Hölder exponent.
   - `analyse_semanticDrift` — optional windowed cosine-similarity drift over embeddings, if supplied.
   - `get_allMetric` bundles these into one dict. Run as `__main__`, it streams `new_fractal_scores.jsonl` → `new_analysis_results.jsonl` line by line (skips docs under 320 tokens; tolerant of per-line failures).
4. **`src/visualizer.py`** — loads an analysis-results JSONL into a pandas DataFrame, classifies each row as `Human`/`PT`/`IT`, computes per-domain human-normalized log-ratios (`S_log_ratio`, `H_log_ratio`), and reproduces the paper's figures (`replicate_figure_6/7/10`) as PNGs.

Note: the root-level `visualizer.py` is an older/divergent draft of `src/visualizer.py` (different function names, different plots, marked "MADE USING AI SOLELY"). Treat `src/visualizer.py` as the current version; don't edit both in lockstep, and prefer `src/` unless explicitly asked about the legacy variant.

## Data conventions

- All raw/intermediate data (`*.jsonl`, `*.csv`, the `data/` directory, `analysis_results.json`) is gitignored — never assume these files are (or should be) committed.
- Score sequences shorter than the required token window are dropped, not padded — this is a deliberate quality gate throughout the pipeline, not a bug to fix.
- Fractal computations are corpus/window statistics, not per-token — always operate on a full scale sweep (`scale` list), never a single window size, or the log-log regression underlying `H`/`S` becomes meaningless.
- The `Type` classification (`Human` / `PT` pretrained-continuation / `IT` instruction-tuned) and per-domain human-mean normalization in `visualizer.py` are load-bearing for every figure — if you add a new data source, make sure it carries `Label`/`model_used`, `prompt_type`, `domain`, and `temp` fields so it survives that classification.
