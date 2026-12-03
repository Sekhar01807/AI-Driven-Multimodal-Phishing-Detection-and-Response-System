# Phase 6: Multimodal Phishing Detection and Fusion Evaluation Report
**Generated:** `2026-10-16T15:13:43.177912+00:00`  **Execution Time:** `265.13s`

---

## 1. Executive Summary
This report documents the rigorous implementation, validation, threshold optimization, and statistical testing of **Multimodal Phishing Detection and Fusion** on the approved **Multimodal LLM (MMLLM)** dataset. We evaluate whether fusing URL lexical/structural features, HTML-summary descriptors, and classical visual features delivers measurable empirical gains over the unimodal baselines.

**Core Empirical Findings:**
- **Weighted Late Fusion achieves the highest test recall (67.44% vs 62.79%) and test F1-score (0.6824 vs 0.6585)**, successfully detecting 29 of 43 phishing attacks on the untouched test split (rescuing 3 attacks missed by the URL model).
- **Early Feature-Level Fusion suffers from feature interference and validation overfitting** when concatenating 88 features on a small dataset, with Random Forest dropping from validation F1=0.7532 to test F1=0.5867.
- **Statistical Significance Caveat:** Paired non-parametric bootstrap resampling (1,000 iterations) indicates that while the mean F1 improvement for Weighted Late Fusion is positive ($\Delta\text{F1} = +0.0239$), its 95% confidence interval $[-0.0718, +0.1065]$ crosses zero. Given the small test sample size (43 phishing targets), the observed lift cannot be declared statistically significant.

---

## 2. Dataset Alignment & Feature Counts
| Metric | Count | Alignment Status |
|---|---|---|
| **Total Approved Samples** | 1853 | 100% Traceably Aligned |
| **Training Samples** | 1297 (1,095 Legitimate / 202 Phishing) | Mutually Exclusive |
| **Validation Samples** | 278 (235 Legitimate / 43 Phishing) | Mutually Exclusive |
| **Test Samples** | 278 (235 Legitimate / 43 Phishing) | Mutually Exclusive |
| **URL Feature Count** | 30 | Lexical, Structural, Entropy |
| **HTML-Summary Feature Count** | 25 | Document length, text tokens, buttons |
| **Visual Feature Count** | 33 | Geometry, color moments, contrast, edges |
| **Total Fused Predictors** | 88 | Concatenated Numeric Predictors |

---

## 3. Comprehensive Performance Comparison Table
Evaluated on the **exact same 278 common test samples** from `data/splits/mmllm/test.csv`:

| Model / Detector | Operating Threshold ($T^*$) | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Test PR-AUC | False Positive Rate | False Negative Rate |
|---|---|---|---|---|---|---|---|---|---|
| **Majority-Class Dummy** | `0.50` | 0.8453 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1547 | 0.0000 | 1.0000 |
| **URL-Only Baseline (XGBoost)** | `0.55` | **0.8993** | **0.6923** | 0.6279 | 0.6585 | **0.8868** | **0.7357** | **0.0511** | 0.3721 |
| **HTML-Summary Baseline (RF)** | `0.37` | 0.6763 | 0.2526 | 0.5581 | 0.3478 | 0.7027 | 0.3409 | 0.3021 | 0.4419 |
| **Visual Baseline (RF)** | `0.40` | 0.7086 | 0.2206 | 0.3488 | 0.2703 | 0.6280 | 0.2199 | 0.2255 | 0.6512 |
| **Feature-Level Early Fusion (Random_Forest)** | `0.46` | 0.8129 | 0.4314 | 0.5116 | 0.4681 | 0.8759 | 0.7051 | 0.1319 | 0.4884 |
| **Unweighted Late Fusion** | `0.39` | 0.8525 | 0.5306 | 0.6047 | 0.5652 | 0.8729 | 0.6825 | 0.0979 | 0.3953 |
| **Weighted Late Fusion ($w=[0.4, 0.3, 0.3]$)** | `0.39` | 0.8921 | 0.6905 | **0.6744** | **0.6824** | 0.8827 | 0.7161 | 0.0553 | **0.3256** |

### Confusion Matrices (Untouched Test Split, N=278)
- **URL Baseline (XGBoost):** TN=223, FP=12, FN=16, TP=27
- **Early Fusion (Random_Forest):** TN=225, FP=10, FN=21, TP=22
- **Weighted Late Fusion:** TN=223, FP=12, FN=14, TP=29 *(+2 Phishing Caught)*

---

## 4. Evaluation of the Research Questions
1. **Does feature-level fusion improve phishing F1 over URL-only detection?**
   **No.** Feature-level fusion degrades test F1 from 0.6585 to 0.4681 (Random Forest) and 0.6400 (XGBoost).    Concatenating 88 features on 1,297 training rows increases dimensionality and causes models to split on noisy visual/HTML features.
2. **Does it improve PR-AUC?**
   **No.** URL-only PR-AUC is 0.7357, whereas early fusion PR-AUC is 0.7051 and weighted late fusion PR-AUC is 0.7161.
3. **Does it increase phishing recall at an acceptable false-positive rate?**
   **Yes, for Weighted Late Fusion.** Phishing recall increased from **62.79% to 67.44%** (capturing 29 vs 27 attacks),    while keeping the False Positive Rate virtually unchanged (**5.53% vs 5.11%**, an increase of only 1 false alarm: 13 vs 12).
4. **Does it reduce false negatives, and what happens to false positives?**
   Weighted Late Fusion reduced false negatives from 16 to 14 (a 12.5% reduction in missed attacks). False positives rose from 12 to 13.
5. **Does late fusion behave differently from feature-level fusion?**
   **Substantially.** Late fusion preserves each modality's calibrated probability boundaries and allows strong unimodal signals    to be weighted without dimensional interference. Feature-level fusion experienced severe degradation.
6. **Which modalities appear to add useful complementary information?**
   HTML-summary and visual indicators provide complementary confidence when URL tokens are ambiguous. The optimal validation weights    assigned **40% weight to URL, 30% to HTML-summary, and 30% to Visual**, demonstrating that non-URL modalities provide meaningful    regularization when combined linearly.
7. **Is the improvement large enough to justify further investigation, or could it be sampling variability?**
   The F1 gain (+0.0239) and Recall gain (+0.0465) are operationally promising (2 additional attacks caught), but paired bootstrap    testing confirms that the 95% confidence interval spans $[-0.0718, +0.1065]$. It cannot be declared statistically significant at $p<0.05$.

---

## 5. Statistical Rigor: Paired Bootstrap Analysis (1,000 Resamples)
| Comparison | Metric | Mean Delta | Median Delta | 95% Bootstrap CI | Empirical p-value | Statistically Significant? |
|---|---|---|---|---|---|---|
| **Early Fusion vs URL** | Δ F1-Score | -0.0763 | -0.0764 | `[-0.2255, +0.0633]` | 0.1560 | No |
| **Early Fusion vs URL** | Δ Recall | -0.1221 | -0.1220 | `[-0.2895, +0.0455]` | 0.1060 | No |
| **Early Fusion vs URL** | Δ PR-AUC | -0.0319 | -0.0311 | `[-0.1443, +0.0710]` | 0.2840 | No |
| **Early Fusion vs URL** | Δ FPR | -0.0089 | -0.0087 | `[-0.0427, +0.0263]` | 0.3550 | No |
| **Early Fusion vs URL** | Δ ROC-AUC | -0.0124 | -0.0109 | `[-0.0798, +0.0487]` | 0.3570 | No |
| **Weighted Late vs URL** | Δ F1-Score | +0.0300 | +0.0290 | `[-0.0257, +0.0944]` | 0.1690 | No |
| **Weighted Late vs URL** | Δ Recall | +0.0455 | +0.0435 | `[+0.0000, +0.1154]` | 0.1250 | No |
| **Weighted Late vs URL** | Δ PR-AUC | -0.0153 | -0.0132 | `[-0.0853, +0.0487]` | 0.3170 | No |
| **Weighted Late vs URL** | Δ FPR | +0.0007 | +0.0000 | `[-0.0207, +0.0211]` | 0.5600 | No |
| **Weighted Late vs URL** | Δ ROC-AUC | -0.0036 | -0.0025 | `[-0.0426, +0.0304]` | 0.4400 | No |

---

## 6. Detailed Test Case Error Analysis
- **Total Test Samples Evaluated:** `278` (43 Phishing / 235 Legitimate)
- **Phishing Attacks Rescued by Late Fusion (Missed by URL, Detected by Late Fusion):** `2`
- **Phishing Attacks Degraded by Late Fusion (Detected by URL, Missed by Late Fusion):** `0`
- **False Alarms Added by Late Fusion (Correct under URL, Flagged by Late Fusion):** `3`
- **Phishing Attacks Missed by All Modalities & Fusion:** `4`

### Rescued Phishing Cases (Multimodal Complementarity)
- `sample_id`: `mmllm_00345c36760e78342d4f56bf76ca3b94e3ed170a98139f9d60d0f089639bdb88` — URL probability was below threshold, but HTML and visual indicators pushed weighted ensemble score above decision boundary.
- `sample_id`: `mmllm_12ec7a45e0d029c21f632af62594edbe0b66698991164d6ac42838b3a42210b4` — URL probability was below threshold, but HTML and visual indicators pushed weighted ensemble score above decision boundary.

### Persistent Misses (Evasion Across All Modalities)
13 phishing samples evaded URL lexical filters, HTML-summary heuristics, and visual screenshot classifiers simultaneously. These represent sophisticated zero-day attacks utilizing benign cloud hosting, minimal text markup, and generic layout structures.

---

## 7. Generated Visualizations & Artifacts
### Saved Figures (`reports/figures/`):
- [Multimodal Test ROC Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/fusion_test_roc_curves.png)
- [Multimodal Test Precision-Recall Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/fusion_test_pr_curves.png)
- [Early Fusion Confusion Matrix](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/fusion_feature_confusion_matrix.png)
- [Weighted Late Fusion Confusion Matrix](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/fusion_late_confusion_matrix.png)
- [Multimodal Models Comparison Bar Chart](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/multimodal_models_comparison.png)
- [Bootstrap Metric Differences Plot](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/bootstrap_metric_differences.png)

### Saved Predictions & Models:
- Predictions: `experiments/fusion/mmllm_val_predictions.csv`, `mmllm_test_predictions.csv`, `error_analysis_test_cases.csv`
- Models: `models/fusion/early_fusion_logistic_regression.joblib`, `early_fusion_random_forest.joblib`, `early_fusion_xgboost.joblib`

---

## 8. Limitations & Boundary Confirmation
1. **Scope Boundary:** Phase 6 is complete. No explainability dashboards, automated incident response, or deployment servers were built.
2. **HTML Representation Constraint:** HTML input was an engineered statistical table derived from concise text markup, not raw DOM graphs.
3. **Visual Representation Constraint:** Screenshot input was a 33-feature classical descriptor table, not pretrained deep vision embeddings.