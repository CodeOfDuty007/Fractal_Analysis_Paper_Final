# Robust AI-Generated Text Detection: Fractal Complexity vs. Semantic Baselines

---

## Part I: Foundational Context — The Original Research
*This section outlines the original reconstruction project, which serves as the theoretical and empirical foundation for the current extension.*

### The "Fractal Gap" Between Human and AI Authorship
As Large Language Models (LLMs) grow increasingly sophisticated, traditional statistical methods for detecting AI-generated text are failing. The foundational research introduced a physics-inspired approach: **Multifractal Dynamics**. 

Instead of analyzing simple word frequencies, this project treated the sequence of words in a document as a 1D time-series trajectory of "surprise" (token-level log-probabilities). By applying fractal mathematics to these trajectories (using `google/gemma-2-2b` as the observer), the research sought to uncover structural "fingerprints" differentiating human cognition from neural network generation.

### Core Mathematical Framework
1. **The Hurst Exponent ($H$):** Measures the long-range dependence or "memory" of a time series. Human text typically exhibits higher persistence ($H > 0.5$), indicating long-term narrative planning.
2. **The Hölder Exponent ($S$):** Measures the local "roughness" or volatility of surprise scores from word to word.
3. **Domain Normalization:** To prevent domain bias, AI text scores were normalized against mean human scores for specific domains (e.g., Wikipedia vs. Legal), yielding log-ratios like $S_{\text{log\_ratio}}$ and $H_{\text{log\_ratio}}$.

### Original Findings
The initial pipeline—consisting of a cloud harvester (`hf_extractor.py`), an inference engine (`scorer.py`), a mathematical vectorization engine (`fractal_math.py`), and a plotter (`visualizer.py`)—successfully identified a "Fractal Gap." Density plots confirmed clear statistical separation between the absolute $S$ and $H$ scores of human writers versus AI output across various prompting strategies and temperatures.

---

## Part II: The Current Project & Extension
*Building upon the theoretical "Fractal Gap," this primary project pivots from descriptive analysis to practical machine learning application. It heavily scrutinizes whether complex fractal mathematics can survive real-world detection environments, cross-domain shifts, and adversarial attacks.*

### Executive Summary
This project investigates the efficacy of multi-scale fractal analysis (specifically Detrended Fluctuation Analysis) for detecting LLM-generated text in the wild. Initially inspired by the hypothesis that human language occupies a narrow fractal band, this research critically evaluates whether deep structural math translates to robust real-world detection.

Through an extensive empirical pipeline involving over 160,000 documents, a strict cross-domain evaluation framework, and rigorous adversarial stress-testing, this project demonstrates a critical "Occam's Razor" finding in AI detection: **Over-engineering detection models with deep 64-scale fractal features causes severe cross-domain overfitting. A lightweight model relying purely on standard semantic and perplexity baselines is definitively more robust for generalized AI text detection.**

### 1. Research Motivation & Core Objectives
While previous literature mathematically mapped the intrinsic rhythm of language using fractal parameters ($\hat{H}$ and $\hat{S}$), we ask a more pragmatic question: *Can we use this fractal rhythm to definitively separate human text from AI text across unseen domains, and does it survive targeted adversarial evasion?*

*   **Feature Engineering Validation:** Extract highly complex fractal features (up to window scales of $s=64$ and $s=320$) alongside standard semantic/perplexity baselines from a massive corpus.
*   **Cross-Domain Generalization:** Test if models trained on specific domains (e.g., Wikipedia, Patents) can identify AI text in entirely unseen domains (e.g., Newsroom) without catastrophic collapse.
*   **Adversarial Resilience:** Subject the winning detection architecture to a grueling stress test using open-source LLMs to generate paraphrases, style transfers, and noise-injected text.

### 2. Methodology & The Data Pipeline

#### Phase 1-3: Data Ingestion & Feature Engineering
We extracted a 22-column mathematical feature matrix from over 160,000 documents, divided into three distinct feature sets:
*   **Token-Level/Perplexity Features:** `log_perplexity` (mean token surprisals).
*   **Fractal Features (Detrended Fluctuation Analysis):** Hurst exponent (`hurst_h`), Hölder exponent (`holder_s`), confidence intervals, and scale-wise residuals (`h_res_8` through `h_res_64` and `s_res_8` through `s_res_64`).
*   **Semantic & Discourse Features:** `para_variability`, `marker_density`, `semantic_consistency`, `semantic_volatility`, and `transition_entropy`.

#### Phase 4: The Architecture Showdown
To rigorously test these feature sets, we deployed a multi-architecture showdown utilizing:
*   Logistic Regression
*   Shallow MLP (Neural Network)
*   LightGBM
*   XGBoost (GPU-accelerated)

**Evaluation Protocol:** We utilized a strict **Leave-One-Domain-Out (LODO)** cross-validation method. Models were trained on a subset of domains and tested strictly on isolated, unseen domains to measure true real-world generalization (evaluating via AUROC and TPR @ 1% FPR).

### 3. Key Findings: The "Occam's Razor" Pivot
The cross-domain tests yielded a highly counter-intuitive and significant finding:

> **Finding:** Adding complex 64-scale fractal features actively harms cross-domain generalization. 

When deep fractal residuals were included, the machine learning models (especially tree-based models like XGBoost) overfit to the highly specific mathematical "rhythms" of the training domains. When tested on unseen domains, the models completely collapsed. 

**The MVP Model:** We proved that a significantly simpler **LightGBM model utilizing only 8 baseline features** (Perplexity + Semantic Volatility) is the definitive MVP. It successfully ignored domain-specific structural noise and generalized beautifully across unseen text types.

### 4. Phase 5: Adversarial Stress Testing
To finalize the research and prove the absolute robustness of the LightGBM Baseline MVP, we constructed an automated adversarial evasion pipeline. 

We extracted a "Victim Test Set" of 1,000 raw AI-generated texts and deployed **Meta-Llama-3-8B-Instruct** and **Mistral-7B-Instruct** on an NVIDIA A100 GPU to automatically execute six sophisticated attacks:

1.  **Spelling Noise:** Python CPU-level random character mutation (swaps, drops, slips).
2.  **Paraphrasing:** Llama-3 instructed to completely rewrite vocabulary while maintaining exact meaning.
3.  **Human Revision:** Llama-3 instructed to inject natural imperfections and remove robotic phrasing.
4.  **Style Transfer:** Llama-3 instructed to rewrite the text in an informal, Reddit-style tone.
5.  **Prompt Shifts:** Llama-3 generation constrained by negative prompt engineering (e.g., "Do not use the word 'delve'").
6.  **Model-Family Shifts:** Using Mistral-7B to shift the foundational generative architecture entirely.

The baseline MVP model was subsequently evaluated against these 6,000 attacked texts to benchmark true adversarial resilience.

### 5. Technical Stack
*   **Deep Learning & NLP:** PyTorch, Hugging Face `transformers` (Llama-3, Mistral, GPT-2).
*   **Machine Learning:** LightGBM, XGBoost, Scikit-Learn.
*   **Data Engineering:** Pandas, NumPy (Custom Detrended Fluctuation Analysis algorithms).
*   **Hardware & Infrastructure:** Linux, NVIDIA A100 GPUs (CUDA), Tmux for unbuffered session management.

### 6. Repository Structure
1.  `build_features.py`: Ingests raw text and outputs the unified mathematical feature matrix (fractal + semantic).
2.  `run_architecture_showdown.py`: Executes the LODO cross-validation and benchmarks model performance.
3.  `recover_victim_texts.py`: Safely extracts raw AI paragraphs from cache for adversarial testing.
4.  `gen_all_attacks.py`: LLM-powered attack generator orchestrating Llama-3 and Mistral on the A100.

### 7. Conclusion
This project establishes a vital reality check: while multi-scale fractal analysis provides fascinating descriptive statistics regarding human versus AI language structures, it is highly fragile as a predictive feature in machine learning classifiers. Robust AI-text detection must prioritize simple, invariant semantic and perplexity baselines over deep structural math to successfully survive domain shifts and adversarial editing.