# Decoupled State-Space Scanning for Underwater Image Enhancement

[![Paper](https://img.shields.io/badge/Paper-IEEE%205--Page%20PDF-blue)](reports/paper_ieee_5page.pdf)
[![Slides](https://img.shields.io/badge/Slides-10--Slide%20Beamer%20PDF-informational)](reports/presentation_10slides.pdf)
[![Framework](https://img.shields.io/badge/PyTorch-Mamba%20SSM-ee4c2c)](scripts/experiments/models_factory.py)

Official repository for **"Decoupled State-Space Scanning for Underwater Image Enhancement"** — a systematic investigation of selective state space models (Mamba) on the **LSUI** and **UIEB** benchmarks, resolving the $L=65{,}536$ sequence unrolling bottleneck via orthogonal 2D row/column spatial pooling (**Regime B**) and a **19-model modular ablation suite**.

---

## Authors
* **Gyanendra Prakash** (`S24CSEU0771`) — `gyaanendrap@gmail.com`
* **Ankit Gupta** (`S24CSEU1062`) — `ankitgupta28922@gmail.com`
* **Arnav Arora** (`S24CSEU1068`) — `arnavarora539@gmail.com`

*Department of Computer Science and Engineering, Bennett University*

---

## Key Contributions & Findings

1. **Regime A (Published 1D Baseline Audit):**
   * Re-training **WaterMamba** with dense 4-way 1D selective scanning (`L = 65,536`) under a uniform AdamW + cosine LR schedule achieves **27.14 dB PSNR / 0.9132 SSIM** on LSUI (+3.68 dB over prior reported 23.46 dB).
   * Isolating **Hero-Mamba**'s global brightness shift via Mean-Matched PSNR ($\mathrm{PSNR}_{\mathrm{mm}}$) lifts its score from 24.33 dB to **27.46 dB** (+3.13 dB), confirming strong structural edge preservation.
2. **Regime B (Proposed Orthogonal Pooled 2D Scan):**
   * Replaces pixel-by-pixel flattening ($65{,}536$ steps) with orthogonal row and column spatial averages ($256 + 256 = 512$ steps, $256\times$ shorter).
   * Retains **98.6% of Regime A PSNR** (**26.77 dB** / 0.9080 SSIM on WaterMamba), cuts peak training VRAM from **>7.2 GB to <2.1 GB**, and accelerates training epochs by **43.6× to 250×** in pure PyTorch with zero custom CUDA compilation.
3. **19-Model Modular Ablation Suite:**
   * **W-1a (Simplified Channel Attention, SCA):** Replacing WaterMamba's cross-channel SSM scan (CCOSS) with SCA reaches **24.50 dB** (+2.68 dB over 2D projection baseline) with a **151.8×** training speedup and **64.8 ms** inference.
   * **H-1b (Row-Column Spatial Gate):** Eliminates Hero-Mamba's peripheral dark-bias vignette and achieves real-time pure-PyTorch inference at **32.6 ms (30.7 FPS)**.
4. **Cross-Dataset Generalization (Zero-Shot UIEB):**
   * Evaluating LSUI-trained weights directly on **UIEB** (890 real scenes, no fine-tuning) yields **98.7% 1D-to-2D PSNR retention** (19.85 vs. 20.12 dB, `-1.3%` drop), matching the **98.6%** retention on LSUI (`-1.4%` drop).

---

## Benchmark Results

![Grand Benchmark Overview](reports/figures/final_grand_benchmark_overview.png)

### 1. LSUI Test Split (429 Image Pairs)

| Category | Model | Params (M) | PSNR (dB)↑ | SSIM↑ | LPIPS↓ | PSNR_mm (dB)↑ | VRAM (GB)↓ | Latency (ms)↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Published Baseline (1D) | WaterMamba (1D Scan) | 9.93 | 27.14 | 0.9132 | 0.089 | 29.67 | 7.2 | 215.5 |
| Published Baseline (1D) | Hero-Mamba (1D Scan) | 3.37 | 24.33 | 0.9025 | 0.114 | 27.46 | 5.8 | 77.0 |
| **Proposed Regime B (2D)** | **WaterMamba (Pooled 2D)** | 9.93 | **26.77** | **0.9080** | **0.096** | **28.54** | **2.1** | 789.7 |
| **Proposed Regime B (2D)** | **Hero-Mamba (Pooled 2D)** | 3.37 | 23.24 | 0.8940 | 0.126 | 25.10 | **1.8** | 245.2 |
| **Proposed Ablations** | **W-1a (SCA Attention)** | 15.12 | **24.50** | **0.9080** | **0.108** | **26.42** | **2.1** | 64.8 |
| **Proposed Ablations** | **H-1b (Row-Column Gate)** | 3.42 | 22.67 | 0.8801 | 0.128 | 25.12 | **1.8** | **32.6** |

### 2. Cross-Dataset Generalization (Trained on LSUI, Tested Zero-Shot on UIEB)

| Category | Model | PSNR (dB)↑ | SSIM↑ | UIQM↑ | UCIQE↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Prior Literature | U-Shape Transformer / FUnIE-GAN | 18.24 / 17.80 | 0.812 / 0.785 | 2.45 / 2.21 | 0.542 / 0.518 |
| Published 1D Baseline | WaterMamba (1D Scan) | **20.12** | **0.872** | **2.88** | **0.584** |
| Published 1D Baseline | Hero-Mamba (1D Scan) | 19.66 | 0.868 | 2.76 | 0.572 |
| **Proposed Regime B** | **WaterMamba (Pooled 2D)** | **19.85** | **0.865** | **2.82** | **0.579** |
| **Proposed Ablation** | **W-1a (Simplified Channel Attn)** | 19.78 | 0.864 | 2.80 | 0.575 |

![Qualitative Comparisons](reports/figures/final_real_image_comparisons.png)

---

## Repository Structure

```text
├── checkpoints/                 # Saved model checkpoints (gitignored)
├── dataset/                     # LSUI & UIEB datasets (gitignored)
├── docs/                        # Dataset exploration & project notes
├── notebooks/                   # Evaluation & comparison Jupyter notebooks
├── reference_papers/            # WaterMamba & Hero-Mamba reference PDFs
├── reports/
│   ├── figures/                 # Publication figures (PNG/JPG)
│   ├── paper_ieee_5page.tex/pdf # Final 5-page IEEE conference paper
│   ├── presentation_10slides.tex/pdf # 10-slide Beamer presentation
│   ├── Figures_Only.docx        # Word doc containing Figures 1–3
│   ├── Tables_Only.docx         # Word doc containing Tables I–III
│   └── Team_Members_and_Contact.docx # Author & contact sheet
└── scripts/
    ├── paper_exact/             # Regime A: 1D CUDA selective-scan training
    ├── waterMamba/              # Regime B: WaterMamba 2D pooled training & eval
    ├── HeroMamba/               # Regime B: Hero-Mamba 2D pooled training & eval
    ├── experiments/             # 19-model ablation matrix, figure generators
    ├── measure_latencies.py     # Standardized RTX 4060 latency benchmarking
    └── generate_submission_docs.py # Word (.docx) deliverable generator
```

---

## Quick Start

### 1. Datasets
* **LSUI Dataset:** Download from the official [LSUI Benchmark Suite](https://lintaopeng.github.io/code/) and place under `dataset/LSUI/` (4,279 pairs: 3,423 train / 427 val / 429 test).
* **UIEB Dataset:** Place raw UIEB images under `dataset/uieb/` for zero-shot cross-dataset evaluation.

### 2. Training & Evaluation
```bash
# Regime A: Paper-exact 1D selective scan (CUDA)
python scripts/paper_exact/train_paper_model.py

# Regime B: Pooled 2D WaterMamba & Hero-Mamba
python scripts/waterMamba/train.py
python scripts/HeroMamba/train.py

# Run the 19-model ablation matrix (25% LSUI split)
python scripts/experiments/run_matrix.py

# Measure inference latencies
python scripts/measure_latencies.py
```

### 3. Regenerating Figures & Documents
```bash
# Streamlined 1x3 benchmark overview (Fig. 1)
python scripts/experiments/generate_streamlined_fig1.py

# Qualitative comparison & spectral detail figures (Figs. 2 & 3)
python scripts/experiments/generate_consistent_figures.py
python scripts/experiments/generate_unified_details_figure.py

# Build Word (.docx) submission artifacts
python scripts/generate_submission_docs.py
```

---

## Deliverables
* **IEEE 5-Page Paper:** [`reports/paper_ieee_5page.pdf`](reports/paper_ieee_5page.pdf)
* **10-Slide Presentation:** [`reports/presentation_10slides.pdf`](reports/presentation_10slides.pdf)
* **Submission Word Documents:** [`Figures_Only.docx`](reports/Figures_Only.docx), [`Tables_Only.docx`](reports/Tables_Only.docx), [`Team_Members_and_Contact.docx`](reports/Team_Members_and_Contact.docx)
