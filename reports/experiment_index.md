# AI-Driven Multimodal Phishing Detection and Response System: Experiment Index

This document provides a comprehensive, traceable index of all experimental phases (Phases 2 through 9), documenting their entry-point reproduction scripts, inputs, outputs, evaluation reports, associated test suites, dependencies, and audit verification status.

---

## Master Experiment Matrix

| Phase | Title / Objective | Reproduction Script | Primary Inputs | Primary Outputs | Evaluation Report | Test Module | Dependencies | Audit Status |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| **Phase 2** | Dataset Ingestion, Validation & Leakage-Safe Splitting | `scripts/run_phase2_ingestion.py` | `Dataset(D1).zip`, `Multimodal_LLM_Phishing_Detection-main.zip`, `phish360.zip` | `data/splits/mmllm/*.csv`, `data/splits/d1/*.csv` | `reports/dataset_audit.md`, `reports/dataset_audit.json` | `tests/test_dataset_ingestion.py` | None (Raw archives) | **Independently Audited & Verified** (255/255 tests pass) |
| **Phase 3** | Feature Engineering & Multimodal Dataset Alignment | `scripts/run_phase3_feature_extraction.py` | Split manifests (`train.csv`, `val.csv`, `test.csv`), raw HTML, screenshots | `data/processed/url_features_*.csv`, `data/processed/html_features_*.csv`, `data/processed/visual_features_*.csv` | `reports/feature_engineering_report.md`, `reports/feature_engineering_report.json` | `tests/test_feature_extraction.py`, `tests/test_visual_features.py` | Phase 2 | **Independently Audited & Verified** (Zero schema drift) |
| **Phase 4** | URL-Only Baseline Classification (XGBoost, RF, LR) | `scripts/run_phase4_url_models.py` | `data/processed/url_features_*.csv`, split manifests | `models/url/*.joblib`, `experiments/url/*.csv` | `reports/url_model_evaluation.md`, `reports/url_model_evaluation.json` | `tests/test_url_models.py` | Phases 2, 3 | **Independently Audited & Verified** (XGBoost $T^*=0.55$) |
| **Phase 5A** | HTML-Summary Content Classification | `scripts/run_phase5a_html_models.py` | `data/processed/html_features_mmllm.csv`, split manifests | `models/html/*.joblib`, `experiments/html/*.csv` | `reports/html_model_evaluation.md`, `reports/html_model_evaluation.json` | `tests/test_html_models.py` | Phases 2, 3 | **Independently Audited & Verified** (RF $T^*=0.37$; 17 constant features) |
| **Phase 5B** | Classical Visual Screenshot Descriptors Classification | `scripts/run_phase5b_visual_models.py` | `data/processed/visual_features_mmllm.csv`, split manifests | `models/vision/*.joblib`, `experiments/vision/*.csv` | `reports/visual_model_evaluation.md`, `reports/visual_model_evaluation.json` | `tests/test_visual_models.py` | Phases 2, 3 | **Independently Audited & Verified** (RF $T^*=0.40$; 33 classical cues) |
| **Phase 6** | Feature-Level and Decision-Level Multimodal Fusion | `scripts/run_phase6_multimodal_fusion.py` | Unimodal predictions, early feature concatenations | `models/fusion/*.joblib`, `experiments/fusion/*.csv` | `reports/multimodal_fusion_evaluation.md`, `reports/multimodal_fusion_evaluation.json` | `tests/test_multimodal_fusion.py` | Phases 4, 5A, 5B | **Independently Audited & Verified** (Weights $w=[0.45, 0.25, 0.30]$, $T^*=0.39$) |
| **Phase 7** | Explainability & SHAP Feature Attribution Analysis | `scripts/run_phase7_explainability.py` | Serialized model pipelines, test feature sets | `experiments/explainability/*.csv`, attribution plots | `reports/explainability_evaluation.md`, `reports/explainability_evaluation.json` | `tests/test_explainability.py` | Phases 4, 5A, 5B, 6 | **Independently Audited & Verified** (Exact probability reconstruction $< 10^{-4}$) |
| **Phase 8** | Phishing Risk Scoring & Offline Policy Simulation | `scripts/run_phase8_risk_policy.py`, `scripts/run_phase8_response_simulation.py` | `experiments/fusion/mmllm_test_predictions.csv`, cost configurations | `experiments/risk_policy/*.csv`, `experiments/policy/*.csv` | `reports/risk_policy_evaluation.md`, `reports/response_policy_simulation.md` | `tests/test_risk_scoring_response_simulation.py` | Phase 6 | **Independently Audited & Verified** (Primary 3-tier + review policy: $T_{warn}=0.1765, T_{block}=0.6097$) |
| **Phase 9** | Error Analysis, Robustness & Distribution Shifts | `scripts/run_phase9_error_robustness.py` | Test predictions, master feature tables, perturbation suites | `experiments/robustness/*.csv`, `experiments/robustness/*.json` | `reports/error_robustness_analysis.md`, `reports/error_robustness_analysis.json` | `tests/test_error_robustness.py` | Phases 4, 5A, 5B, 6, 7, 8 | **Independently Audited & Verified** (Paired bootstrap CI $[-0.0257, 0.0944]$, McNemar $p=0.7266$) |

---

## Detailed Phase Execution Specifications

### Phase 2: Ingestion, Validation, and Partitioning
- **Entry-Point Script:** [`scripts/run_phase2_ingestion.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase2_ingestion.py)
- **Primary Inputs:**
  - `Dataset(D1).zip` (60,252 candidate samples, 0.606 GB)
  - `Multimodal_LLM_Phishing_Detection-main.zip` (1,855 candidate samples, 3.046 GB)
  - `phish360.zip` (10,748 samples, 4.951 GB, AES-99 encrypted)
- **Primary Outputs:**
  - `data/splits/mmllm/train.csv` (1,297 samples: 1,095 legit, 202 phish)
  - `data/splits/mmllm/val.csv` (278 samples: 235 legit, 43 phish)
  - `data/splits/mmllm/test.csv` (278 samples: 235 legit, 43 phish)
  - `data/splits/d1/` (Random split: 42,158 train, 9,035 val, 9,035 test; Domain-grouped split: 42,158 train, 9,035 val, 9,035 test)
- **Evaluation Report:** [`reports/dataset_audit.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/dataset_audit.md), [`reports/dataset_audit.json`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/dataset_audit.json)
- **Test Suite:** [`tests/test_dataset_ingestion.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_dataset_ingestion.py)
- **Audit Verification:** Confirmed that duplicate URLs with conflicting labels were deduplicated (12 in D1, 1 in MMLLM). Stratified random splitting verified across random seed 42.

### Phase 3: Feature Extraction and Preprocessing Alignment
- **Entry-Point Script:** [`scripts/run_phase3_feature_extraction.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase3_feature_extraction.py)
- **Primary Inputs:** Split manifests (`data/splits/mmllm/*.csv`), raw HTML files, screenshot PNGs.
- **Primary Outputs:**
  - `data/processed/url_features_mmllm.csv` (30 lexical, structural, and entropy features)
  - `data/processed/html_features_mmllm.csv` (25 document length and text-summary features)
  - `data/processed/visual_features_mmllm.csv` (33 classical color, luminance, and edge descriptors)
- **Evaluation Report:** [`reports/feature_engineering_report.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/feature_engineering_report.md)
- **Test Suite:** [`tests/test_feature_extraction.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_feature_extraction.py), [`tests/test_visual_features.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_visual_features.py)
- **Audit Verification:** Confirmed strict feature ordering alignment and zero data leakage across split boundaries.

### Phase 4: URL Baseline Classification
- **Entry-Point Script:** [`scripts/run_phase4_url_models.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase4_url_models.py)
- **Primary Inputs:** `data/processed/url_features_mmllm.csv`, `data/splits/mmllm/*.csv`
- **Primary Outputs:**
  - `models/url/mmllm_xgboost.joblib`
  - `models/url/mmllm_random_forest.joblib`
  - `models/url/mmllm_logistic_regression.joblib`
  - `experiments/url/mmllm_test_predictions.csv`
- **Evaluation Report:** [`reports/url_model_evaluation.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/url_model_evaluation.md)
- **Test Suite:** [`tests/test_url_models.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_url_models.py)
- **Audit Verification:** Verified test performance of primary XGBoost classifier ($T^*=0.55$ selected on validation split): Accuracy 89.93%, Precision 69.23%, Recall 62.79%, F1 0.6585, ROC-AUC 0.8868, PR-AUC 0.7357.

### Phase 5A: HTML-Summary Baseline Classification
- **Entry-Point Script:** [`scripts/run_phase5a_html_models.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase5a_html_models.py)
- **Primary Inputs:** `data/processed/html_features_mmllm.csv`, `data/splits/mmllm/*.csv`
- **Primary Outputs:**
  - `models/html/mmllm_random_forest.joblib`
  - `experiments/html/mmllm_test_predictions.csv`
- **Evaluation Report:** [`reports/html_model_evaluation.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/html_model_evaluation.md)
- **Test Suite:** [`tests/test_html_models.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_html_models.py)
- **Audit Verification:** Confirmed that 17 of 25 HTML features exhibit zero variance across all splits. Primary Random Forest ($T^*=0.37$ selected on validation): Accuracy 67.63%, Precision 25.26%, Recall 55.81%, F1 0.3478, ROC-AUC 0.7027, PR-AUC 0.3409.

### Phase 5B: Visual Screenshot Descriptors Classification
- **Entry-Point Script:** [`scripts/run_phase5b_visual_models.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase5b_visual_models.py)
- **Primary Inputs:** `data/processed/visual_features_mmllm.csv`, `data/splits/mmllm/*.csv`
- **Primary Outputs:**
  - `models/vision/mmllm_random_forest.joblib`
  - `experiments/vision/mmllm_test_predictions.csv`
- **Evaluation Report:** [`reports/visual_model_evaluation.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/visual_model_evaluation.md)
- **Test Suite:** [`tests/test_visual_models.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_visual_models.py)
- **Audit Verification:** Verified that classical visual descriptors (33 cues) achieve: Accuracy 70.86%, Precision 22.06%, Recall 34.88%, F1 0.2703, ROC-AUC 0.6280, PR-AUC 0.2199 at $T^*=0.40$.

### Phase 6: Multimodal Fusion
- **Entry-Point Script:** [`scripts/run_phase6_multimodal_fusion.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase6_multimodal_fusion.py)
- **Primary Inputs:** Unimodal test predictions (`experiments/url/*.csv`, `experiments/html/*.csv`, `experiments/vision/*.csv`), concatenated features (88 dimensions).
- **Primary Outputs:**
  - `models/fusion/early_fusion_random_forest.joblib`
  - `experiments/fusion/mmllm_test_predictions.csv`
  - `experiments/fusion/mmllm_val_predictions.csv`
- **Evaluation Report:** [`reports/multimodal_fusion_evaluation.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/multimodal_fusion_evaluation.md)
- **Test Suite:** [`tests/test_multimodal_fusion.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_multimodal_fusion.py)
- **Audit Verification:** Reconciled validation-selected weights ($w_{url}=0.45, w_{html}=0.25, w_{vis}=0.30$) and frozen threshold ($T^*=0.39$): Accuracy 90.65%, Precision 70.73%, Recall 67.44%, F1 0.6905, ROC-AUC 0.8832, PR-AUC 0.7192 (TN=223, FP=12, FN=14, TP=29). Preserved earlier candidate weighting ($w=[0.40, 0.30, 0.30]$, TN=222, FP=13, FN=14, TP=29) as a separate historical search point.

### Phase 7: Explainable AI & Attributions
- **Entry-Point Script:** [`scripts/run_phase7_explainability.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase7_explainability.py)
- **Primary Inputs:** Serialized pipelines, background reference data ($N=100$, train split), test samples ($N=278$).
- **Primary Outputs:**
  - `experiments/explainability/url_test_shap_values.csv`
  - `experiments/explainability/html_test_shap_values.csv`
  - `experiments/explainability/visual_test_shap_values.csv`
  - `experiments/explainability/early_fusion_test_shap_values.csv`
- **Evaluation Report:** [`reports/explainability_evaluation.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/explainability_evaluation.md)
- **Test Suite:** [`tests/test_explainability.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_explainability.py)
- **Audit Verification:** Probability reconstruction verified across all 278 test samples ($|\sum \phi_i + \phi_0 - P_{pred}| < 10^{-4}$). Exact linear score decomposition confirmed for late fusion ($C_i = w_i P_i$).

### Phase 8: Risk Scoring and Offline Response Simulation
- **Entry-Point Scripts:**
  - Primary Policy: [`scripts/run_phase8_risk_policy.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase8_risk_policy.py)
  - Enterprise 4-Tier Policy: [`scripts/run_phase8_response_simulation.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase8_response_simulation.py)
- **Primary Inputs:** `experiments/fusion/mmllm_test_predictions.csv`, cost configurations.
- **Primary Outputs:**
  - `experiments/risk_policy/test_policy_decisions.csv` (Primary policy, $N=278$)
  - `experiments/risk_policy/policy_configuration.json` ($T_{warn}=0.1765, T_{block}=0.6097, T_{ref}=0.3900$)
  - `experiments/policy/test_sample_risk_decisions.csv` (4-tier policy)
- **Evaluation Reports:** [`reports/risk_policy_evaluation.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/risk_policy_evaluation.md), [`reports/response_policy_simulation.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/response_policy_simulation.md)
- **Test Suite:** [`tests/test_risk_scoring_response_simulation.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_risk_scoring_response_simulation.py)
- **Audit Verification:** Confirmed that decisions represent offline simulations on static data, not live blockings. Primary policy yields: ALLOW = 96, WARN = 168, SIMULATE_BLOCK = 14, REVIEW_REQUIRED = 0.

### Phase 9: Error Analysis and Robustness Evaluation
- **Entry-Point Script:** [`scripts/run_phase9_error_robustness.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/scripts/run_phase9_error_robustness.py)
- **Primary Inputs:** Frozen predictions from Phases 4, 5A, 5B, 6, and perturbation generators.
- **Primary Outputs:**
  - `experiments/robustness/test_error_analysis_master.csv` ($N=278$)
  - `experiments/robustness/bootstrap_ci_results.json` ($B=1000$ paired bootstrap iterations)
  - `experiments/robustness/modality_ablation_results.csv`
  - `experiments/robustness/subgroup_performance.csv`
  - `experiments/robustness/url_perturbation_summary.csv`
- **Evaluation Report:** [`reports/error_robustness_analysis.md`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/error_robustness_analysis.md), [`reports/error_robustness_analysis.json`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/error_robustness_analysis.json)
- **Test Suite:** [`tests/test_error_robustness.py`](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/tests/test_error_robustness.py)
- **Audit Verification:** Confirmed that observed F1 difference ($+0.03194$) has a 95% bootstrap CI of `[-0.0257, +0.0944]` spanning zero; descriptive tail proportions ($0.169$ and $0.338$) labeled non-inferential; McNemar exact binomial test yields $p=0.7266$ (statistically inconclusive). Missing-modality safeguards verified with 100% quarantine accuracy.
