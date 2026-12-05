# AI-Driven Multimodal Phishing Detection and Response System (PhishGuard)

[![Full-Stack CI](https://github.com/Sekhar01807/AI-Driven-Multimodal-Phishing-Detection-and-Response-System/actions/workflows/ci.yml/badge.svg)](https://github.com/Sekhar01807/AI-Driven-Multimodal-Phishing-Detection-and-Response-System/actions/workflows/ci.yml)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688.svg)](backend/app/main.py)
[![Next.js 15](https://img.shields.io/badge/frontend-Next.js%2015-000000.svg)](frontend/package.json)
[![ML Regression Suite](https://img.shields.io/badge/ML%20tests-255%20passed-brightgreen.svg)](tests/)
[![Backend API Suite](https://img.shields.io/badge/API%20tests-14%20passed-brightgreen.svg)](backend/tests/)
[![E2E Tests](https://img.shields.io/badge/Playwright%20E2E-3%20passed-brightgreen.svg)](frontend/tests/e2e/app.spec.ts)
[![Research Stage](https://img.shields.io/badge/stage-Phase%2010%20Final%20Research%20Audit-success.svg)](#2-experimental-results-summary)
[![Research Use](https://img.shields.io/badge/license-Academic%20Research-lightgrey.svg)](#9-academic-citations--dataset-provenance)

An empirical machine-learning research framework and full-stack security investigation web application (**PhishGuard**) evaluating whether fusing three distinct information modalities—**URL lexical/structural features**, **HTML/DOM content structures**, and **webpage visual screenshots**—yields statistically defensible detection gains and defensive resilience over isolated unimodal classifiers.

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

```text
.
├── .github/workflows/ci.yml    # Full-Stack CI (Python ML, FastAPI, Next.js Lint/Typecheck/Build)
├── backend/                    # FastAPI REST API, inference registry, TreeSHAP & PDF report engine
│   ├── alembic/                # SQLAlchemy database schema migrations
│   ├── app/                    # Routes, repositories, inference wrappers, upload security
│   ├── tests/                  # Backend API & scientific regression tests (14 tests)
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/                   # Next.js 15 App Router + TypeScript + Tailwind CSS (PhishGuard UI)
│   ├── app/                    # Security Operations & Research Intelligence routes
│   ├── components/             # Layout shell, charts, collapsible inspection cards
│   ├── lib/                    # Typed API client and formatting helpers
│   ├── tests/e2e/              # Playwright Chromium end-to-end tests (3 tests)
│   └── Dockerfile
├── configs/                    # Master experiment and logging YAML configurations
├── data/
│   ├── raw/                    # Raw immutable dataset placeholders
│   ├── processed/              # Extracted URL, HTML, and visual feature CSVs
│   └── splits/                 # Stratified train/val/test manifests (MMLLM & D1)
├── docs/                       # Research & application architecture documentation
├── experiments/                # Serialized model predictions, SHAP outputs, policy & robustness CSV/JSON
├── models/                     # Frozen scikit-learn and XGBoost pipelines (.joblib)
├── reports/                    # Phase evaluation reports, figures, SHA-256 manifest, app audit
├── scripts/                    # Deterministic standalone pipeline scripts (Phases 2–9 & env verification)
├── src/                        # Core modular ML research package (URL, HTML, Vision, Fusion, XAI, Policy)
├── tests/                      # Automated ML research pytest suite (255 tests)
├── docker-compose.yml          # Multi-service orchestration (PostgreSQL + FastAPI + Next.js)
├── pyproject.toml              # Package metadata, Ruff/Black/Mypy & Pytest options
├── pytest.ini                  # Pytest runner configuration (pythonpath = .)
└── requirements.txt            # Research environment Python dependencies
```

---

## 5. Full-Stack Application & Workflows (PhishGuard)

The interactive web interface wraps the frozen Phase 4–8 baseline ML models without modifying, retraining, or overriding any research artifacts or fusion thresholds.

### Application Workspaces
- **Security Operations (Default):**
  - **Overview (`/overview`):** Quick URL inspection bar, scan volume KPIs, recent investigations, and cases requiring analyst review.
  - **Analyse (`/analyze`):** Static URL validation with optional drag-and-drop `.html` and screenshot uploads showing live modality availability (`Full Multimodal` vs. `Partial / URL-Only -> REVIEW_REQUIRED`).
  - **Investigation Detail (`/analysis/[id]`):** Overall risk index (`100 × fused score`), offline policy decision (`ALLOW`, `WARN`, `SIMULATE_BLOCK`, `REVIEW_REQUIRED`), unimodal score breakdown, downloadable PDF report, and collapsible TreeSHAP attributions + collected feature evidence.
  - **Investigations & Review Queue (`/history`, `/review-queue`, `/reports`):** Searchable/filterable investigation log, `REVIEW_REQUIRED` triage workflow with CSV/JSON exports, and generated PDF archive.
- **Research & Intelligence:**
  - **Benchmarks (`/performance`), Explainability (`/explainability`), Modality Comparison (`/modality-comparison`), Robustness (`/robustness`), Datasets (`/dataset-insights`), Model Versions (`/settings`), and Methodology (`/methodology`):** Serves frozen held-out test metrics, confusion matrices, global TreeSHAP importances, perturbation sensitivity tables, split manifests, and scientific boundaries directly from [experiments/](experiments/) and [data/](data/).

### Run Locally (Development)

**1. Backend API (FastAPI + SQLite/PostgreSQL):**
```bash
python -m venv venv
source venv/Scripts/activate   # Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

# Optional: initialize PostgreSQL migrations instead of default local SQLite
# alembic -c backend/alembic.ini upgrade head

uvicorn backend.app.main:app --reload --port 8000
```

**2. Frontend UI (Next.js 15):**
```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```
Open `http://localhost:3000/overview` (API docs available at `http://localhost:8000/docs`).

### Run with Docker Compose (PostgreSQL + FastAPI + Next.js)
```bash
cp .env.example .env
docker compose up --build
```

---

## 6. Research Environment & Pipeline Reproduction

### Setup & Verification
```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python scripts/verify_environment.py
```

### Dataset Access Requirements
The offline pipeline was built around three research archives:
1. `Multimodal_LLM_Phishing_Detection-main.zip` (required to re-run Phases 2–9 from raw captures).
2. `Dataset(D1).zip` (required for Phase 4 baseline and domain-grouped comparisons).
3. `phish360.zip` (archived/excluded from primary benchmarks).

*Pre-computed feature matrices, frozen split manifests, trained `.joblib` pipelines, and evaluation artifacts are already committed under [data/](data/), [models/](models/), and [experiments/](experiments/), so all tests and the web application run immediately without external dataset downloads.*

### Deterministic Reproduction Commands (Phases 2–9, `random_state=42`)
```bash
python scripts/run_phase2_ingestion.py
python scripts/run_phase3_feature_extraction.py
python scripts/run_phase4_url_models.py
python scripts/run_phase5a_html_models.py
python scripts/run_phase5b_visual_models.py
python scripts/run_phase6_multimodal_fusion.py
python scripts/run_phase7_explainability.py
python scripts/run_phase8_risk_policy.py
python scripts/run_phase8_response_simulation.py
python scripts/run_phase9_error_robustness.py
```

---

## 7. Automated Tests & CI Workflows

Every push and pull request targeting `main` or `feat/*` runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml) across two parallel jobs:
- **Python ML & FastAPI Tests:** Compiles `src` and `backend/app`, runs the `255`-test ML research regression suite ([tests/](tests/)), and runs the `14`-test FastAPI + live inference suite ([backend/tests/](backend/tests/)).
- **Next.js Lint, Typecheck & Build:** Runs `npm run typecheck`, `npm run lint`, and production `npm run build` (`16` routes).

```bash
# 1. Python syntax, research tests (255 passed), and backend API tests (14 passed)
python -m compileall -q src backend/app
python -m pytest tests/ -q
python -m pytest backend/tests/ -v

# 2. Frontend typecheck, lint, and production build
cd frontend
npm run typecheck
npm run lint
npm run build

# 3. End-to-end Playwright Chromium tests (auto-starts backend & frontend servers)
npx playwright test
```

---

## 8. Verified Research & Application Documentation

- **Comprehensive Final Research Submission:** [reports/final_project_report.md](reports/final_project_report.md) ([JSON](reports/final_project_report.json))
- **Traceable Experiment Index & SHA-256 Manifest:** [reports/experiment_index.md](reports/experiment_index.md) · [reports/artifact_manifest.json](reports/artifact_manifest.json)
- **Phase Reports:** [Error & Robustness](reports/error_robustness_analysis.md) · [Risk Policy](reports/risk_policy_evaluation.md) · [Explainability](reports/explainability_evaluation.md)
- **Application Documentation:** [Architecture](docs/APP_ARCHITECTURE.md) · [API Reference](docs/API.md) · [Model Inference](docs/MODEL_INFERENCE.md) · [Local Setup](docs/LOCAL_SETUP.md) · [Security](docs/SECURITY.md)
- **Application Audit & Implementation Notes:** [Repository Audit](reports/application/repository_audit.md) · [Implementation Report](reports/application/implementation_report.md)

---

## 9. Academic Citations & Dataset Provenance

If utilizing this codebase or its experimental findings, please cite the underlying academic benchmarks:

1. **MMLLM Benchmark:** Lee, J., Lim, K., Hooi, B., & Divakaran, D. (2024). *Multimodal Large Language Models for Phishing Webpage Detection and Identification.* Proceedings of the IEEE European Symposium on Security and Privacy Workshops (eCrime 2024).
2. **CrossPhire Study:** Almakhamreh, M., & Bozkir, A. S. (2026). *CrossPhire: Benefiting Multimodality for Robust Phishing Web Page Identification.* Applied Sciences, 16(4), 1820.
3. **Dataset D1 Literature:** Academic Anti-Phishing Literature (2023). *An Effective Detection Approach for Phishing Websites Using Machine Learning on URL and HTML Features.*
