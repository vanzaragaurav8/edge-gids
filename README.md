# Edge-GIDS: A Lightweight Graph-Based Intrusion Detection System for Resource-Constrained IoT Networks

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch--Geometric-2.4+-3c2179.svg)](https://pyg.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25164759.svg)](https://doi.org/10.5281/zenodo.25164759)

Official implementation, benchmark suite, and LaTeX manuscript for **"Edge-GIDS: Evaluating Wide-and-Deep Graph Attention Networks vs. Tree Ensembles for Edge IoT Intrusion Detection Under Fair Latency and Memory Constraints."**

---

## 📌 Abstract
The proliferation of Internet of Things (IoT) devices has made edge gateways critical targets for botnets and volumetric attacks. While Graph Neural Networks (GNNs) are widely proposed for Network Intrusion Detection Systems (NIDS), many evaluations suffer from small minority-class test sets, preprocessing leakage, or asymmetric latency comparisons that omit window-buffering delay.

This repository provides a reproducible, leak-free benchmark comparing **Edge-GIDS v2** (a $0.41\text{ MB}$ Wide-and-Deep GATv2 model over homophily-filtered sliding-window graphs, $W = 128$, $\tau = 0.85$) against Random Forest, XGBoost, Edge-MLP, and 1D-CNN across **5 random seeds** on a stratified 8-class subset of **CIC-IoT-2023** ($29{,}400$ flows across 63 capture files).

---

## 📂 Repository Structure

```text
├── preprocess_stratified.py   # Step 1: Stratified multi-CSV sampler across 63 files
├── graph_constructor.py       # Step 2: Homophily-filtered dynamic sliding-window builder
├── edge_gids_model.py         # Step 3: Edge-GIDS Wide & Deep neural network architecture
├── master_evaluator.py        # Step 4: 5-seed evaluation, 5-seed ablation, fair 2-thread CPU profiling & INT8
├── generate_paper_figures.py  # Step 5: Reproducible architecture & Pareto trade-off figure generator
├── main.tex                   # IEEEtran LaTeX manuscript (ready for Overleaf / TechRxiv / arXiv)
├── references.bib             # Verified BibTeX bibliography
├── requirements.txt           # Python dependencies
├── table_final_comparison.*   # 5-seed baseline comparison (LaTeX & CSV)
├── table_per_class_f1.*       # 5-seed per-class F1 breakdown (LaTeX & CSV)
├── table_ablation.*           # 5-seed component ablation table (LaTeX & CSV)
├── table_quantization.*       # FP32 vs. INT8 quantization profile (LaTeX & CSV)
├── edge_gids_architecture.png # Two-stage Edge-GIDS v2 pipeline diagram
├── pareto_tradeoff.png        # Accuracy-delay Pareto frontier & per-class F1 chart
├── edge_gids_confusion_matrix.png
├── LICENSE                    # MIT License (open-access release)
└── README.md                  # Reproducibility instructions
```

---

## 🚀 Quickstart & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/vanzaragaurav8/edge-gids.git
cd edge-gids
pip install -r requirements.txt
```

### 2. Stratified Data Sampling (Fixing Minority Class Support)
Extracts stratified flows across the 63 CSV files of **CIC-IoT-2023**, guaranteeing $\ge 240$ test samples per class:
```bash
python preprocess_stratified.py
```

### 3. Run Master Multi-Seed Benchmark Suite
Executes 5 independent random seeds (`42, 101, 2024, 777, 999`), fair 2-thread CPU latency profiling, 5-seed component ablation (`--ablation-only` supported), and INT8 quantization profiling:
```bash
python master_evaluator.py
```

### 4. Generate Paper Figures & Compile Manuscript
Regenerate the architecture diagram and Pareto trade-off chart from the CSV outputs:
```bash
python generate_paper_figures.py
```
Upload `main.tex`, `references.bib`, `edge_gids_architecture.png`, `pareto_tradeoff.png`, and `edge_gids_confusion_matrix.png` to Overleaf (or compile with `pdflatex` + `bibtex`) to build the IEEE-formatted PDF.

---

## 📊 Summary of Benchmark Results (5 Seeds: Mean ± Std)

![Edge-GIDS Trade-Off Analysis](pareto_tradeoff.png)

| Model | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) | False Alarm Rate (FAR %) | CPU Latency ($\mu\text{s}$) | End-to-End Delay (ms) | Memory Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 78.49 ± 0.15 | 72.20 ± 0.28 | 78.10 ± 0.16 | 3.22 ± 0.02% | 224.1 ± 27.2 $\mu\text{s}$ | 28.68 ms | 23.18 MB |
| **XGBoost** | 78.59 ± 0.00 | 72.71 ± 0.00 | 78.26 ± 0.00 | 3.21 ± 0.00% | 9.5 ± 0.5 $\mu\text{s}$ | 1.21 ms | 1.45 MB |
| **Edge-MLP** | 73.66 ± 0.23 | 63.90 ± 0.62 | 72.80 ± 0.39 | 3.92 ± 0.05% | 1.2 ± 0.1 $\mu\text{s}$ | 0.15 ms | 0.06 MB |
| **1D-CNN** | 72.51 ± 0.63 | 60.54 ± 0.82 | 71.17 ± 0.58 | 4.10 ± 0.10% | 11.3 ± 0.5 $\mu\text{s}$ | 1.45 ms | 0.10 MB |
| **Edge-GIDS v2** | **73.88 ± 0.19** | **65.18 ± 0.36** | **73.32 ± 0.14** | **3.89 ± 0.03%** | **29.1 ± 1.5 $\mu\text{s}$** | **16.53 ms** | **0.41 MB** |

> **Key Empirical Findings:**
> - **Neural vs. Neural:** Edge-GIDS v2 outperforms Edge-MLP (+1.28% Macro-F1) and 1D-CNN (+4.64% Macro-F1) with lower cross-seed variance and a compact **0.41 MB** (**0.33 MB** INT8) footprint.
> - **Tree Dominance on Tabular Flows:** XGBoost still leads overall (72.71% Macro-F1, 3.21% FAR, 9.5 $\mu\text{s}$ latency, 1.21 ms E2E delay) due to axis-aligned splits on flow-level statistics.
> - **Ablation Insight (5 Seeds):** Disabling the graph module (`Variant 1: MLP Only`) achieves 64.93 ± 0.84% Macro-F1 at 1.4 ± 0.1 $\mu\text{s}$ latency (0.19 ms E2E delay), highlighting the cost of synthesizing sliding-window graphs when true host-to-host IP topology is unavailable.

---

## 📜 Citation
If you use Edge-GIDS in your research, please cite:
```bibtex
```bibtex
@software{vanzara2026edgegids,
  author       = {Vanzara, Gaurav},
  title        = {{Edge-GIDS: Evaluating Wide-and-Deep Graph Attention Networks vs. Tree Ensembles for Edge IoT Intrusion Detection Under Fair Latency and Memory Constraints}},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25164759},
  url          = {[https://doi.org/10.5281/zenodo.25164759](https://doi.org/10.5281/zenodo.25164759)}
}
@misc{edge_gids2026,
  title={Edge-GIDS: Evaluating Wide-and-Deep Graph Attention Networks vs. Tree Ensembles for Edge IoT Intrusion Detection Under Fair Latency and Memory Constraints},
  author={Gaurav},
  year={2026}
}
```
