# AI-Driven Multimodal Phishing Detection and Response System

[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Test Suite](https://img.shields.io/badge/tests-255%20passed-brightgreen.svg)](tests/)
[![Research Stage](https://img.shields.io/badge/stage-Phase%2010%20Final%20Research%20Audit-success.svg)](#experimental-results-summary)
[![License](https://img.shields.io/badge/license-Academic%20Research%20Only-lightgrey.svg)](LICENSE)

An empirical machine-learning research framework evaluating whether fusing three distinct information modalities—**URL lexical/structural features**, **HTML/DOM content structures**, and **webpage visual screenshots**—yields statistically defensible detection gains and defensive resilience over isolated unimodal classifiers.

---

> [!NOTE]
> **Operational Research Boundary:** All models, metrics, explainability attributions, risk-scoring mechanics, and response policies reported herein are evaluated strictly offline on static benchmark data. No live web traffic was generated, no headless browser proxies were hooked to production networks, and no real-world website blocking was executed.

---

## 1. Research Motivation & Core Findings

Traditional anti-phishing defenses typically operate on isolated information channels (lexical URL heuristics, DOM inspection, or visual layout matching), each vulnerable to targeted evasion tactics such as zero-day subdomains, dynamic JavaScript rendering, and visual brand cloning. This research project conducts a systematic, reproducible evaluation of multimodal fusion on 1,853 multimodal captures from the approved **Multimodal Large Language Model (MMLLM)** benchmark and 60,228 records from **Dataset D1**.

### Authoritative Research Conclusions:
1. **Unimodal URL Dominance:** The primary unimodal URL XGBoost model ($T^*=0.55$) achieves **89.93% Accuracy**, **0.6585 F1-score**, **0.8868 ROC-AUC**, and **0.7357 PR-AUC** on the held-out test split ($N=278$). In contrast, HTML Random Forest (F1=0.3478) and Visual Random Forest (F1=0.2703) suffer from high false alarm rates.
2. **Weighted Late Fusion Operating Gains:** Validation-optimized weighted late fusion ($w_{url}=0.45, w_{html}=0.25, w_{vis}=0.30, T^*=0.39$) achieves the highest observed point-estimate test accuracy (**90.65%**), precision (**70.73%**), recall (**67.44%**), and F1-score (**0.6905**), rescuing 2 phishing attacks missed by URL alone.
3. **Statistical Inconclusiveness:** While late fusion demonstrates an observed F1 improvement of **+0.03194** (+3.19%), extensive paired bootstrap resampling ($B=1000$ iterations) reveals a 95% confidence interval of `[-0.0257, +0.0944]` that spans zero (descriptive tail proportion $\le 0$ is $0.169$). Furthermore, formal paired correctness testing via continuity-corrected McNemar's test ($\chi^2=0.1250, p=0.7237$) and two-sided exact binomial testing ($p=0.7266$) fails to reject the null hypothesis of equal error rates.
4. **Early Fusion Degradation:** Concatenating all 88 features into an early-fusion Random Forest reduces F1 to **0.5867** and Recall to **51.16%**, as uninformative and constant content features dilute tree split selection.
5. **Audited HTML Representation Limits:** 17 of 25 HTML features exhibit zero variance across all approved splits, and only 4 features vary in test (`html_length`, `visible_text_length`, `n_text_tokens`, `n_buttons`). The HTML modality functions as a document length descriptor, not a raw-DOM semantic parser.
6. **55.6% Simulated Loss Reduction:** An offline three-tier incident response policy (`ALLOW`, `WARN`, `SIMULATE_BLOCK`) achieves an illustrative enterprise loss of **754.5 units** compared to **1700.0 units** under binary blocking and **4300.0 units** under the majority-class rule.

---

## 2. Experimental Results Summary

### Primary MMLLM Test Partition ($N=278$, 235 Legitimate, 43 Phishing)

| Model Architecture | Threshold ($T^*$) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Majority-class Dummy** | 0.50 | 84.53% | 0.00% | 0.00% | **0.0000** | 0.5000 | 0.1547 | 235 | 0 | 43 | 0 |
| **URL XGBoost** | 0.55 | 89.93% | 69.23% | 62.79% | **0.6585** | 0.8868 | 0.7357 | 223 | 12 | 16 | 27 |
| **HTML Random Forest** | 0.37 | 67.63% | 25.26% | 55.81% | **0.3478** | 0.7027 | 0.3409 | 164 | 71 | 19 | 24 |
| **Visual Random Forest** | 0.40 | 70.86% | 22.06% | 34.88% | **0.2703** | 0.6280 | 0.2199 | 182 | 53 | 28 | 15 |
| **Early Fusion Random Forest** | 0.46 | 88.85% | 68.75% | 51.16% | **0.5867** | 0.8759 | 0.7051 | 225 | 10 | 21 | 22 |
| **Weighted Late Fusion** | 0.39 | **90.65%** | **70.73%** | **67.44%** | **0.6905** | 0.8832 | 0.7192 | 223 | 12 | 14 | 29 |
| **Unweighted Late Fusion** | 0.39 | 85.61% | 53.06% | 60.47% | **0.5652** | 0.8729 | 0.6825 | 212 | 23 | 17 | 26 |

*Notes on Metrics:*
- Positive class is strictly defined as `1 = Phishing` (Prevalence = 15.47%).
- Thresholds were optimized strictly on the validation split ($N=278$) and frozen prior to test evaluation.
- PR-AUC is computed via scikit-learn's weighted average precision score.

---

## 3. Multimodal Architecture Overview

```
                                  [ Webpage Capture ]
                                           │
         ┌─────────────────────────────────┼─────────────────────────────────┐
         ▼                                 ▼                                 ▼
   [ Modality 1: URL ]            [ Modality 2: HTML ]             [ Modality 3: Vision ]
   • Lexical Lengths              • Document Length / Tokens       • Canvas Dimensions
   • Character Distribution       • Visible Text Volume            • Luminance & Contrast
   • Structural Subdomains        • Button & Script Counts         • Sobel / Canny Edges
   • Shannon Entropy              • 17 Constant Zero Features      • 8-Bin RGB Histograms
   (30 Features)                  (25 Features)                    (33 Descriptors)
         │                                 │                                 │
   [ XGBoost ]                    [ Random Forest ]                [ Random Forest ]
   P(Phish|URL)                   P(Phish|HTML)                    P(Phish|Vision)
         │                                 │                                 │
         └─────────────────────────────────┼─────────────────────────────────┘
                                           │
                                           ▼
                           [ Weighted Late Fusion Engine ]
                           P_late = 0.45*P_url + 0.25*P_html + 0.30*P_vis
                                           │
         ┌─────────────────────────────────┴─────────────────────────────────┐
         ▼                                                                   ▼
   [ Explainability & XAI ]                                     [ Offline Risk Policy Engine ]
   • TreeSHAP Attributions (< 1e-4 error)                      • Uncalibrated Risk Index (100 * P_late)
   • Late Fusion Score Contributions:                          • ALLOW: [0.0, 0.1765) -> 96 samples
     C_i = w_i * P_i (Exact Linear Identity)                   • WARN:  [0.1765, 0.6097) -> 168 samples
   • Modality Dominance: URL > Visual > HTML                   • SIMULATE_BLOCK: [0.6097, 1.0] -> 14 samples
                                                               • REVIEW_REQUIRED: Missing Modality Quarantine
```

---

## 4. Repository Structure

```
.
├── configs/                    # Master experiment and logging YAML configurations
│   ├── project.yaml
│   └── logging.yaml
├── data/
│   ├── raw/                    # Raw immutable dataset archives
│   ├── processed/              # Extracted URL, HTML, and visual feature CSVs
│   └── splits/                 # Stratified train/val/test manifests (MMLLM & D1)
├── docs/                       # Architecture diagrams and research roadmaps
├── experiments/                # Serialized model predictions and tabular results
│   ├── url/                    # URL model test predictions
│   ├── html/                   # HTML model test predictions
│   ├── vision/                 # Visual model test predictions
│   ├── fusion/                 # Multimodal fusion predictions
│   ├── explainability/         # Test SHAP value CSVs
│   ├── risk_policy/            # Primary 3-tier policy configurations & decisions
│   └── robustness/             # Error analysis master tables, perturbations, bootstrap CI
├── models/                     # Serialized scikit-learn and XGBoost pipelines (.joblib)
│   ├── url/
│   ├── html/
│   ├── vision/
│   └── fusion/
├── reports/                    # Phase evaluation reports, indices, and figures
│   ├── figures/                # 44 publication-grade evaluation charts & ROC curves
│   ├── artifact_manifest.json  # Cryptographic SHA-256 hashes of 23 key artifacts
│   ├── experiment_index.md     # Traceability index mapping Phases 2-9
│   ├── final_project_report.md # Comprehensive 25-section final research submission
│   └── final_project_report.json # Complete machine-readable research report
├── scripts/                    # Fully reproducible standalone execution scripts
│   ├── run_phase2_ingestion.py
│   ├── run_phase3_feature_extraction.py
│   ├── run_phase4_url_models.py
│   ├── run_phase5a_html_models.py
│   ├── run_phase5b_visual_models.py
│   ├── run_phase6_multimodal_fusion.py
│   ├── run_phase7_explainability.py
│   ├── run_phase8_risk_policy.py
│   ├── run_phase8_response_simulation.py
│   ├── run_phase9_error_robustness.py
│   └── verify_environment.py
├── src/                        # Modular source package
│   ├── data/                   # Ingestion, validation, and splitting routines
│   ├── url/                    # URL feature extraction & modeling
│   ├── html/                   # HTML summary extraction & modeling
│   ├── vision/                 # Image descriptors & preprocessing
│   ├── fusion/                 # Early & late fusion engines
│   ├── explainability/         # TreeSHAP wrappers & probability reconstructors
│   ├── policy/                 # Risk scoring & offline response simulator
│   └── robustness/             # Error analysis, perturbations & bootstrap evaluation
├── tests/                      # Automated pytest regression suite (255 tests)
├── pyproject.toml              # Project metadata & packaging configuration
├── pytest.ini                  # Pytest test-runner configuration
├── requirements.txt            # Pinned dependency requirements
└── README.md                   # This master documentation file
```

---

## 5. Python Environment & Installation

### Prerequisites
- **Operating System:** Windows, Linux, or macOS.
- **Python Version:** Python 3.11 or 3.12 (Virtualenv recommended).

### Setup Instructions

```powershell
# 1. Clone the repository and navigate to the project root
git clone <repository-url>
cd "Information Security"

# 2. Create and activate a dedicated virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1   # On Linux/macOS: source venv/bin/activate

# 3. Upgrade packaging tools and install pinned dependencies
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

# 4. Verify system configuration, dependencies, and hardware
python scripts\verify_environment.py
```

---

## 6. Dataset Access & Reproduction Commands

### Dataset Access Requirements
The project inspects three research archives:
1. `Multimodal_LLM_Phishing_Detection-main.zip` (3.05 GB unencrypted, required for Phases 2–9).
2. `Dataset(D1).zip` (0.61 GB unencrypted, required for Phase 4 baseline and domain-grouped comparisons).
3. `phish360.zip` (4.95 GB encrypted AES-99, excluded from primary benchmarks).

*Note: For legal and ethical compliance, raw dataset archives are maintained in accordance with academic licensing and must be obtained from their respective author repositories.*

### Reproduction Commands for Completed Phases

All phases are deterministic and can be reproduced sequentially using the frozen seeds (`random_state=42`):

```powershell
# Phase 2: Ingest archives and generate stratified leakage-safe split manifests
python scripts\run_phase2_ingestion.py

# Phase 3: Extract aligned URL (30), HTML (25), and Visual (33) features
python scripts\run_phase3_feature_extraction.py

# Phase 4: Train and evaluate URL baseline models (XGBoost, RF, LR)
python scripts\run_phase4_url_models.py

# Phase 5A: Train and evaluate HTML-summary models
python scripts\run_phase5a_html_models.py

# Phase 5B: Train and evaluate Visual classical descriptor models
python scripts\run_phase5b_visual_models.py

# Phase 6: Evaluate Early Concatenation and Weighted Late Fusion
python scripts\run_phase6_multimodal_fusion.py

# Phase 7: Execute TreeSHAP attributions and probability reconstruction audits
python scripts\run_phase7_explainability.py

# Phase 8: Run offline risk scoring and response policy simulation
python scripts\run_phase8_risk_policy.py
python scripts\run_phase8_response_simulation.py

# Phase 9: Run error analysis, controlled perturbations, and bootstrap CI evaluation
python scripts\run_phase9_error_robustness.py
```

---

## 7. Automated Test Suite

The repository contains an automated regression suite with **255 unit and integration tests** verifying data ingestion, feature schemas, model pipelines, SHAP reconstructions, policy quarantines, and statistical bootstrap routines:

```powershell
# Run the complete project regression suite
pytest tests\ -v

# Verification Output:
# ======================== 255 passed, 3 warnings in 45.60s =======================
```

---

## 8. Verified Research Artifact Index

All evaluation reports, figures, and data files are accessible in the repository:
- **Comprehensive Final Research Submission:** [`reports/final_project_report.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/final_project_report.md)
- **Machine-Readable Final Submission:** [`reports/final_project_report.json`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/final_project_report.json)
- **Traceable Experiment Index:** [`reports/experiment_index.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/experiment_index.md)
- **Cryptographic SHA-256 Manifest:** [`reports/artifact_manifest.json`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/artifact_manifest.json)
- **Error Analysis & Robustness Report:** [`reports/error_robustness_analysis.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/error_robustness_analysis.md)
- **Risk Policy Evaluation Report:** [`reports/risk_policy_evaluation.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/risk_policy_evaluation.md)
- **Explainability Evaluation Report:** [`reports/explainability_evaluation.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/explainability_evaluation.md)
- **Application Repository Audit:** [`reports/application/repository_audit.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/application/repository_audit.md)
- **Application Implementation Report:** [`reports/application/implementation_report.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/application/implementation_report.md)

---

## 9. Full-Stack Web Application (FastAPI + Next.js + PostgreSQL)

An interactive web interface and REST API wrap the frozen baseline ML models without modifying or retraining any research artifacts:

- **Backend (`backend/`):** FastAPI service exposing `/health`, `/ready`, `/api/v1/analyze`, `/api/v1/history`, `/api/v1/models`, `/api/v1/metrics`, `/api/v1/robustness`, `/api/v1/dataset-insights`, `/api/v1/review-queue`, and PDF generation at `/api/v1/reports/{analysis_id}` backed by SQLAlchemy + Alembic + PostgreSQL (with SQLite fallback for offline local dev/testing).
- **Frontend (`frontend/`):** Next.js App Router + TypeScript + Tailwind CSS dashboard featuring Overview, Analyse Webpage (URL + HTML + Screenshot uploads), Per-Modality TreeSHAP Explainability, Scan History (TanStack Table), Frozen Benchmark Performance & Confusion Matrices, Robustness & Perturbations, Dataset Insights, PDF Reports, Analyst Review Queue, and Model Registry Settings.
- **Setup & Deployment Docs:** See [`docs/LOCAL_SETUP.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/docs/LOCAL_SETUP.md), [`docs/API.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/docs/API.md), [`docs/MODEL_INFERENCE.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/docs/MODEL_INFERENCE.md), [`docs/APP_ARCHITECTURE.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/docs/APP_ARCHITECTURE.md), and [`docs/SECURITY.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/docs/SECURITY.md).

```bash
# Quick start with Docker Compose (PostgreSQL + FastAPI + Next.js)
cp .env.example .env
docker compose up --build
```

---

## 10. Academic Citations & Dataset Provenance

If utilizing this codebase or its experimental findings, please cite the underlying academic benchmarks:

1. **MMLLM Benchmark:** Lee, J., Lim, K., Hooi, B., & Divakaran, D. (2024). *Multimodal Large Language Models for Phishing Webpage Detection and Identification.* Proceedings of the IEEE European Symposium on Security and Privacy Workshops (eCrime 2024).
2. **CrossPhire Study:** Almakhamreh, M., & Bozkir, A. S. (2026). *CrossPhire: Benefiting Multimodality for Robust Phishing Web Page Identification.* Applied Sciences, 16(4), 1820.
3. **Dataset D1 Literature:** Academic Anti-Phishing Literature (2023). *An Effective Detection Approach for Phishing Websites Using Machine Learning on URL and HTML Features.*
