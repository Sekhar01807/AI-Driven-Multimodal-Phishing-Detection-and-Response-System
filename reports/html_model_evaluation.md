# Phase 5A: HTML-Based Phishing Classification Model Evaluation Report
**Generated:** `2026-10-15T16:46:09.497585+00:00`  **Framework:** Scikit-Learn 1.5.2 & XGBoost 2.1.4

---

## 1. Executive Summary
This report documents the training, hyperparameter validation, decision-threshold tuning, and test-set evaluation of baseline HTML classifiers for phishing detection on the approved **Multimodal LLM (MMLLM)** dataset (1,853 approved samples). All models rely strictly on the existing engineered HTML feature table (`data/processed/html_features_mmllm.csv`). No raw HTML text deep-learning models or cross-modal features were utilized.

### Key Principles Strictly Enforced:
- **Zero Data Leakage:** Imputers and scalers were fitted exclusively on the training split. Identifiers, URLs, and labels were excluded from features.
- **Disjoint Partitions:** Train, validation, and test splits are mutually exclusive with zero identifier overlap.
- **Frozen Evaluation Protocol:** Decision thresholds were tuned exclusively on the validation split using F1 maximization; untouched test split was evaluated once.
- **Positive Class Integrity:** Phishing (`1`) is consistently treated as the positive class.
- **Isolated Scope:** No URL features or screenshot embeddings were combined. Fusion belongs to subsequent experiments.

---

## 2. Dataset Sample Counts & Class Distribution
| Split | Total Samples | Legitimate (0) | Phishing (1) | Phishing % |
|---|---|---|---|---|
| **Train** | 1,297 | 1,095 | 202 | 15.57% |
| **Val** | 278 | 235 | 43 | 15.47% |
| **Test** | 278 | 235 | 43 | 15.47% |
| **Total** | 1,853 | 1,565 | 288 | 15.54% |

---

## 3. Validation Performance & Model Comparison
Validation predictions were evaluated under default threshold (0.50) and optimal tuned threshold (maximizing validation F1-score).

| Model | Default F1 (0.50) | Opt Threshold | Opt F1 | Opt Precision | Opt Recall | ROC-AUC | PR-AUC | Opt FPR | Opt FNR |
|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.4444 | `0.50` | **0.4444** | 0.2920 | 0.9302 | 0.7944 | 0.4034 | 0.4128 | 0.0698 |
| **Random Forest** | 0.4103 | `0.37` | **0.4651** | 0.3488 | 0.6977 | 0.8010 | 0.4519 | 0.2383 | 0.3023 |
| **Xgboost** | 0.3866 | `0.30` | **0.4157** | 0.2741 | 0.8605 | 0.7671 | 0.4070 | 0.4170 | 0.1395 |

**Selected Winning Model:** `random_forest` with validation F1 = **0.4651** at threshold `T* = 0.37`.

---

## 4. Final Untouched Test Set Evaluation
The winning model (**Random Forest**) was evaluated on the untouched test split with the frozen threshold (`T* = 0.37`).

| Model | Threshold Mode | Threshold Value | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Test PR-AUC | Test FPR | Test FNR |
|---|---|---|---|---|---|---|---|---|---|---|
| **Random Forest** | Default | `0.50` | 0.7698 | 0.2941 | 0.3488 | 0.3191 | 0.7027 | 0.3409 | 0.1532 | 0.6512 |
| **Random Forest** | **Frozen Opt** | `0.37` | **0.6763** | **0.2526** | **0.5581** | **0.3478** | **0.7027** | **0.3409** | **0.3021** | **0.4419** |

### Test Confusion Matrix (Frozen Threshold)
- **True Negatives (TN):** 164 (58.99%) — Legitimate sites correctly permitted.
- **False Positives (FP):** 71 (25.54%) — Legitimate sites erroneously blocked.
- **False Negatives (FN):** 19 (6.83%) — Phishing attacks missed.
- **True Positives (TP):** 24 (8.63%) — Phishing attacks correctly blocked.

---

## 5. Fair Modality Comparison: URL-Only vs. HTML-Only
Modality comparisons are meaningful only when evaluated on the **exact same test population**.

- **Total Common Test Samples:** `278` (Exact 1:1 ID match: `True`)
- **URL Model (Phase 4):** `xgboost` (Frozen Threshold = `0.55`)
- **HTML Model (Phase 5A):** `random_forest` (Frozen Threshold = `0.37`)

| Metric | URL-Only Model (Phase 4) | HTML-Only Model (Phase 5A) | Performance Delta (HTML - URL) |
|---|---|---|---|
| **Test Accuracy** | 0.8993 | 0.6763 | -0.2230 |
| **Test Precision** | 0.6923 | 0.2526 | -0.4397 |
| **Test Recall** | 0.6279 | 0.5581 | -0.0698 |
| **Test F1-Score** | 0.6585 | 0.3478 | -0.3107 |
| **Test ROC-AUC** | 0.8868 | 0.7027 | -0.1842 |
| **Test PR-AUC** | 0.7357 | 0.3409 | -0.3948 |
| **Test FPR (False Alarm Rate)** | 0.0511 | 0.3021 | +0.2511 |
| **Test FNR (Miss Rate)** | 0.3721 | 0.4419 | +0.0698 |

### Scientific Discussion of Modality Disparity:
1. **Dataset-Specific Representation Artifacts:**
   In the MMLLM dataset, the source HTML field (`html_brand_info`) is a concise text summary rather than raw,    unfiltered DOM trees. As a result, 17 of the 25 structural HTML/DOM features (such as `n_forms`, `n_password_inputs`,    `n_iframes`, and form external action ratios) exhibit zero variance (all 0s). The HTML classifier is largely constrained    to visible text length, token counts, and coarse script/button counts, which possess modest discriminative power.
2. **Lexical vs. Structural Information Richness:**
   The URL feature table contains 30 expressive lexical, entropy, and structural predictors that directly capture    subdomain squatting, path anomalies, and brand token artifacts. Consequently, URL features demonstrate substantially    higher discriminability (ROC-AUC: 0.8868 vs 0.7027; PR-AUC: 0.7357 vs 0.3409).
3. **Prevalence and Metric Lift:**
   On the imbalanced MMLLM test set (15.47% phishing), the no-skill baseline PR-AUC is 0.155. While the HTML model achieves    a 2.20× lift over random chance (PR-AUC: 0.3409), the URL model achieves a 4.75× lift (PR-AUC: 0.7357).
4. **No Premature Superiority Claims:**
   These results reflect the performance of *engineered statistical features on text-summary markup* and do not imply    that full raw HTML DOM trees in other contexts lack predictive utility. Fusion between modalities in Phase 6 will    evaluate whether combining URL and HTML yields complementary gains.

---

## 6. Generated Visualizations & Artifacts
### Saved Figures (`reports/figures/`):
- [MMLLM HTML ROC Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/html_mmllm_roc_curves.png)
- [MMLLM HTML Precision-Recall Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/html_mmllm_pr_curves.png)
- [MMLLM HTML Confusion Matrix](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/html_mmllm_confusion_matrix.png)
- [URL vs HTML Modality Comparison Bar Chart](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/html_vs_url_comparison.png)

### Serialized Models (`models/html/`):
- `mmllm_logistic_regression.joblib`
- `mmllm_random_forest.joblib` *(Winning Selected Model)*
- `mmllm_xgboost.joblib`

### Prediction Logs (`experiments/html/`):
- `mmllm_val_predictions.csv`
- `mmllm_test_predictions.csv`

---

## 7. Limitations & Boundary Confirmation
1. **Data Source Boundary:** Classification was performed strictly using the pre-extracted table `html_features_mmllm.csv`.
2. **No Raw Text Deep Learning:** No raw HTML strings or transformer/LLM text models were trained or evaluated.
3. **Scope Stop:** Phase 5A stops here. Screenshot classification (Phase 5B) and multimodal fusion (Phase 6) are strictly out of scope.