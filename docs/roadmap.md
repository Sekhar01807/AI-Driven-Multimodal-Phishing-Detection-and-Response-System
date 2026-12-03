# Research Development Roadmap

**Project:** AI-Driven Multimodal Phishing Detection and Response System  
**Academic Year:** Final-Semester Information Security Capstone / Research Project  
**Current Milestone:** Phase 10 Complete (Final Evaluation, Audit & Research Submission)  

---

## Roadmap Overview

```
Phase 1: Architecture & Repository Initialization  [COMPLETE]
   ↓
Phase 2: Data Audit, Integrity Validation & Leakage-Free Splitting  [COMPLETE]
   ↓
Phase 3: Unimodal Feature Extraction Pipelines (URL, HTML, Vision)  [COMPLETE]
   ↓
Phase 4: Unimodal Model Training & Baseline Benchmarking  [COMPLETE]
   ↓
Phase 5: Multimodal Fusion Engine (Early & Late Fusion)  [COMPLETE]
   ↓
Phase 6: Explainability (SHAP), Decision Tiering & Defensive Robustness  [COMPLETE]
   ↓
Phase 7–10: Final Evaluation, Statistical Audit & Research Thesis Reporting  [COMPLETE]
```

---

## Detailed Phase Breakdown

### Phase 1: Repository Architecture & Environment Verification
- [x] Standardize directory tree (`data/`, `src/`, `models/`, `configs/`, `docs/`, `tests/`, etc.).
- [x] Create project configuration files (`pyproject.toml`, `requirements.txt`, `.gitignore`).
- [x] Establish master experiment configuration (`configs/project.yaml`) and logging pipeline (`configs/logging.yaml`).
- [x] Author system architecture specification (`docs/architecture.md`) and roadmap (`docs/roadmap.md`).
- [x] Write environment verification script (`scripts/verify_environment.py`).
- [x] Implement initial test suite and sanity checks (`tests/`).

### Phase 2: Raw Data Ingestion & Leakage-Safe Splitting
- [x] Inspect raw dataset archives (`Dataset(D1).zip`, `phish360.zip`, `Multimodal_LLM_Phishing_Detection-main.zip`) without modifying originals (`reports/dataset_audit.md`).
- [x] Implement data loading utilities in `src/data/loader.py`.
- [x] Implement data schema validation and corruption checkers in `src/data/validator.py`.
- [x] Implement stratified, leakage-free data splitter in `src/data/splitter.py` (fixed seed=42; 70% train, 15% val, 15% test).
- [x] Store immutable split manifest files in `data/splits/`.

### Phase 3: Unimodal Feature Extraction Pipelines
- [x] **URL Modality:**
  - Implement lexical, structural, and Shannon entropy extractors in `src/url/feature_extractor.py` (30 features).
  - Validate extracted feature vectors on training splits.
- [x] **HTML Modality:**
  - Implement static HTML summary parsing with BeautifulSoup/lxml in `src/html/feature_extractor.py` (25 features; audited 17 constant features).
- [x] **Vision Modality:**
  - Implement classical visual descriptor extraction (33 color, luminance, geometry, and edge features) in `src/vision/feature_extractor.py`.

### Phase 4: Unimodal Baseline Training & Validation
- [x] Train URL classifiers (Logistic Regression, Random Forest, XGBoost) strictly on training data in `src/url/models.py` (`scripts/run_phase4_url_models.py`).
- [x] Train HTML classifiers (Logistic Regression, Random Forest, XGBoost) on training data in `src/html/models.py` (`scripts/run_phase5a_html_models.py`).
- [x] Train Vision classifiers (Logistic Regression, Random Forest, XGBoost) on training split in `src/vision/models.py` (`scripts/run_phase5b_visual_models.py`).
- [x] Perform threshold and model selection evaluated exclusively against validation splits.
- [x] Record unimodal baseline benchmark metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC).

### Phase 5: Multimodal Fusion Engine
- [x] Implement multimodal split alignment in `src/fusion/alignment.py`.
- [x] Implement Early Fusion (88-feature concatenation) and Weighted/Unweighted Late Fusion pipelines in `src/fusion/models.py` (`scripts/run_phase6_multimodal_fusion.py`).
- [x] Tune fusion weights ($w_{url}=0.45, w_{html}=0.25, w_{vis}=0.30$) and threshold ($T^*=0.39$) strictly on validation data.
- [x] Save trained early-fusion model checkpoints in `models/fusion/`.

### Phase 6: Explainability, Risk Thresholding & Defensive Robustness
- [x] Implement TreeSHAP feature attribution and late-fusion decomposition in `src/explainability/shap_explainer.py` and `src/explainability/late_fusion_explainer.py`.
- [x] Generate local waterfall/representative explanations and global summary plots (`scripts/run_phase7_explainability.py`).
- [x] Implement operational risk scoring and offline response policy simulation in `src/policy/` and `src/risk_scoring/` (`scripts/run_phase8_risk_policy.py`, `scripts/run_phase8_response_simulation.py`).
- [x] Implement offline error analysis, perturbation stress tests, modality ablations, and paired bootstrap/McNemar evaluations in `src/robustness/` (`scripts/run_phase9_error_robustness.py`).
- [x] Quantify multimodal vs. unimodal performance and statistical reliability.

### Phase 7–10: Final Evaluation, Artifact Preservation & Reporting
- [x] Unfreeze test split for single-pass final evaluation across all candidate models and fusion strategies.
- [x] Generate confusion matrices, ROC curves, PR curves, and metric summary plots in `reports/figures/` (44 PNG charts).
- [x] Document research findings, statistical audit, and honest limitations in `reports/final_project_report.md`, `reports/final_project_report.json`, and `reports/AI_Driven_Multimodal_Phishing_Detection_Project_Report_REVISED.docx`.
- [x] Preserve all experiment configurations, random seeds, SHA-256 artifact manifests (`reports/artifact_manifest.json`), and evaluation JSONs in `experiments/` and `reports/`.
