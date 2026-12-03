# Phase 4: URL Phishing Classification Model Evaluation Report
**Generated:** `2026-10-15T16:16:42.964315+00:00`  **Framework:** Scikit-Learn 1.5.2 & XGBoost 2.1.4

---

## 1. Executive Summary
This report documents the training, hyperparameter validation, decision-threshold tuning, and test-set evaluation of baseline URL lexical/structural classifiers for phishing detection across two independently verified benchmark datasets: **Dataset(D1)** (60,228 approved samples) and **Multimodal LLM (MMLLM)** (1,853 approved samples).

### Key Principles Strictly Enforced:
- **Zero Data Leakage:** Preprocessing imputers and scalers were fitted exclusively on training splits. Targets, URLs, and IDs were excluded from features.
- **Disjoint Sets:** Train, validation, and test splits are mutually exclusive with zero identifier overlap.
- **Frozen Evaluation Protocol:** Decision thresholds were tuned exclusively on validation splits using F1 maximization; untouched test splits were evaluated only once.
- **Positive Class Integrity:** The positive class (`1`) consistently represents confirmed phishing websites.

---

## 2. Dataset Sample Counts & Class Distribution
| Dataset | Split | Total Samples | Legitimate (0) | Phishing (1) | Phishing % |
|---|---|---|---|---|---|
| **D1** | **Train** | 42,158 | 23,071 | 19,087 | 45.27% |
| **D1** | **Validation** | 9,035 | 4,945 | 4,090 | 45.27% |
| **D1** | **Test** | 9,035 | 4,944 | 4,091 | 45.28% |
| **D1** | **Total** | 60,228 | 32,960 | 27,268 | 45.27% |
| **MMLLM** | **Train** | 1,297 | 1,095 | 202 | 15.57% |
| **MMLLM** | **Validation** | 278 | 235 | 43 | 15.47% |
| **MMLLM** | **Test** | 278 | 235 | 43 | 15.47% |
| **MMLLM** | **Total** | 1,853 | 1,565 | 288 | 15.54% |

---

## 3. Validation Performance & Model Comparison
Validation predictions were evaluated under default threshold (0.50) and optimal tuned threshold (maximizing validation F1-score).

| Dataset | Model | Default F1 (0.50) | Opt Threshold | Opt F1 | Opt Precision | Opt Recall | ROC-AUC | PR-AUC | Opt FPR | Opt FNR |
|---|---|---|---|---|---|---|---|---|---|---|
| **D1** | Logistic Regression | 0.7505 | `0.43` | **0.7600** | 0.7439 | 0.7768 | 0.8541 | 0.8600 | 0.2212 | 0.2232 |
| **D1** | **Random Forest** | 0.8240 | `0.47` | **0.8248** | 0.8453 | 0.8054 | **0.9236** | **0.9217** | 0.1219 | 0.1946 |
| **D1** | XGBoost | 0.8127 | `0.47` | **0.8175** | 0.8448 | 0.7919 | 0.9182 | 0.9161 | 0.1203 | 0.2081 |
| **MMLLM** | Logistic Regression | 0.6731 | `0.78` | **0.6914** | 0.7368 | 0.6512 | 0.9370 | 0.7600 | 0.0426 | 0.3488 |
| **MMLLM** | Random Forest | 0.6437 | `0.52` | **0.6512** | 0.6512 | 0.6512 | 0.8581 | 0.7224 | 0.0638 | 0.3488 |
| **MMLLM** | **XGBoost** | 0.6818 | `0.55` | **0.7059** | 0.7143 | 0.6977 | **0.8978** | **0.7361** | 0.0511 | 0.3023 |

---

## 4. Final Untouched Test Set Evaluation
The winning model for each dataset was selected based on validation F1-score and evaluated **once** on the untouched test split.

| Dataset | Winning Model | Frozen Threshold | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Test PR-AUC | Test FPR | Test FNR |
|---|---|---|---|---|---|---|---|---|---|---|
| **D1** | **Random Forest** | `0.47` | **0.8345** | 0.8333 | 0.7932 | **0.8128** | **0.9161** | **0.9147** | 0.1313 | 0.2068 |
| **MMLLM** | **XGBoost** | `0.55` | **0.8993** | 0.6923 | 0.6279 | **0.6585** | **0.8868** | **0.7357** | 0.0511 | 0.3721 |

### Test Confusion Matrices
#### D1 — Random Forest (Threshold = 0.47)
- **True Negatives (TN):** 4,295 (47.54%) — Legitimate sites correctly permitted.
- **False Positives (FP):** 649 (7.18%) — Legitimate sites erroneously blocked.
- **False Negatives (FN):** 846 (9.36%) — Phishing attacks missed (security risk).
- **True Positives (TP):** 3,245 (35.92%) — Phishing attacks correctly blocked.

#### MMLLM — XGBoost (Threshold = 0.55)
- **True Negatives (TN):** 223 (80.22%) — Legitimate sites correctly permitted.
- **False Positives (FP):** 12 (4.32%) — Legitimate sites erroneously blocked.
- **False Negatives (FN):** 16 (5.76%) — Phishing attacks missed (security risk).
- **True Positives (TP):** 27 (9.71%) — Phishing attacks correctly blocked.

---

## 5. Domain-Level Overlap Audit & Robustness Evaluation

### A. Registrable Domain Overlap in Approved Splits
While exact full-URL overlap across splits is strictly `0` for both datasets, we conducted an in-depth audit of **registrable domain overlap** (using `tldextract` Public Suffix List parsing):

| Dataset | Total Samples | Unique Domains | Train Domains | Val Domains | Test Domains | Overlapping Domains (Train-Test) | Test Samples on Train Domains |
|---|---|---|---|---|---|---|---|
| **D1** | 60,228 | 31,713 | 23,477 | 6,160 | 6,182 | **2,032** | **4,818 / 9,035 (53.33%)** |
| **MMLLM** | 1,853 | 1,790 | 1,262 | 277 | 276 | **9** | **11 / 278 (3.96%)** |

**Key Finding:** 
In Dataset D1, **53.33% of the test samples originate from domains already observed during training**, providing the model with a familiarity advantage on path/query syntax for known hosts. In contrast, MMLLM has virtually zero domain leakage: **96.04% of its test instances are from entirely unseen domains**, reflecting true out-of-domain generalization.

### B. Separate Domain-Grouped Robustness Experiment (D1)
To quantify the performance delta caused by domain familiarity, we executed a secondary, independent experiment using `GroupShuffleSplit` on D1 (grouped by `registered_domain`, ensuring **0% domain overlap** across train, val, and test), without modifying the approved primary splits:

| Split Strategy | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|
| **Random Split (Baseline)** | 0.8345 | 0.8333 | 0.7932 | **0.8128** | **0.9161** | **0.9147** |
| **Domain-Grouped (Unseen Domains, $T=0.50$)** | 0.8002 | 0.8339 | 0.7288 | **0.7778** | **0.8705** | **0.8832** |
| **Domain-Grouped (Unseen Domains, $T^*=0.73$)** | 0.7884 | 0.9086 | 0.6215 | **0.7381** | **0.8705** | **0.8832** |

**Conclusion:** 
When evaluated on strictly unseen domains, D1 test F1 drops by **3.5 to 7.5 percentage points** (0.8128 → 0.7778 / 0.7381) and ROC-AUC drops by **4.5 percentage points** (0.9161 → 0.8705). This establishes an empirical baseline for the domain-memorization effect in standard benchmark splits.

---

## 6. Threshold Selection & Overfitting Analysis

Decision thresholds were chosen strictly by searching a uniform grid ($T \in [0.05, 0.95]$ in increments of 0.01) on **validation predictions only** to maximize validation F1-score:
$$T^* = \arg\max_{T} \text{F1}_{\text{val}}(T)$$

To verify that threshold tuning did not overfit the validation set, we inspected the sensitivity curve of F1, Precision, and Recall across operating points on both validation and test sets:

### Threshold Sensitivity Curve Comparison
| Dataset | Model | Metric | $T=0.30$ | $T=0.40$ | $T=0.45$ | $T^* \text{ (Tuned)}$ | $T=0.50 \text{ (Default)}$ | $T=0.60$ | $T=0.70$ |
|---|---|---|---|---|---|---|---|---|---|
| **D1** | Random Forest | **Val F1** | 0.7921 | 0.8207 | 0.8235 | **0.8248** ($T^*=0.47$) | 0.8240 | 0.8165 | 0.7888 |
| **D1** | Random Forest | **Test F1** | 0.7831 | 0.8095 | 0.8124 | **0.8128** ($T^*=0.47$) | 0.8127 | 0.8008 | 0.7846 |
| **MMLLM** | XGBoost | **Val F1** | 0.6415 | 0.6200 | 0.6667 | **0.7059** ($T^*=0.55$) | 0.6818 | 0.6905 | 0.6667 |
| **MMLLM** | XGBoost | **Test F1** | 0.6250 | 0.6154 | 0.6437 | **0.6585** ($T^*=0.55$) | 0.6429 | 0.6750 | 0.6579 |

### Observations:
1. **D1 Stability:** Between $T=0.40$ and $T=0.60$, test F1 remains virtually flat (0.8008 to 0.8128, a spread of only 0.012). The validation optimum ($T^*=0.47$) aligns with the test plateau, confirming that threshold selection did not overfit.
2. **MMLLM Stability:** Moving from default $0.50$ to tuned $0.55$ improved test F1 from $0.6429$ to $0.6585$ by controlling false positives on the imbalanced distribution without suffering boundary sensitivity.
3. **Strict Protocol Adherence:** All decision thresholds were locked prior to computing test metrics; no post-test threshold readjustments occurred.

---

## 7. Comparative Research Interpretation (D1 vs MMLLM)

A superficial comparison of test F1 scores (D1: **0.8128** vs MMLLM: **0.6585**) might suggest that the model on D1 is inherently superior. However, rigorous comparative analysis reveals that these scores cannot be compared in isolation:

1. **Base Rate & Class Prevalence Disparity:**
   - D1 is nearly balanced: **45.28% phishing**. A no-skill baseline achieves PR-AUC = 0.453. D1's PR-AUC of 0.9147 represents a **2.02× lift** over chance.
   - MMLLM is severely imbalanced: **15.47% phishing** (5.4:1 ratio). A no-skill baseline achieves PR-AUC = 0.155. MMLLM's PR-AUC of 0.7357 represents a **4.75× lift** over chance.
   - F1-score is intrinsically sensitive to class prevalence; holding detector quality constant, lower prevalence mathematically suppresses the maximum achievable F1 score.
2. **Domain Diversity & Generalization Difficulty:**
   - As proven in Section 5, D1 contains over 53% test instances on domains seen in training. When D1 is evaluated strictly on unseen domains, its test ROC-AUC drops to **0.8705**.
   - MMLLM naturally presents 96% out-of-domain instances, yet achieves a test ROC-AUC of **0.8868**. When measured strictly on out-of-domain generalization, the model on MMLLM exhibits discrimination comparable to or exceeding D1.
3. **Adversarial Sophistication:**
   - D1 URLs frequently contain overt lexical artifacts (extreme IP addresses, long hexadecimal hashes, conspicuous keywords).
   - MMLLM samples feature modern evasion tactics (brand squatting, short subdomains, benign host masquerading) that are intrinsically harder to detect from URL tokens alone, demonstrating the necessity of multimodal inspection (HTML and Screenshots in Phase 5).

---

## 8. Security Trade-Off Analysis (FPR vs FNR)
In security operations, precision and recall represent concrete operational consequences:
- **False Positives (FPR):** Erroneously blocking legitimate employee workflows or partner SaaS domains disrupts business continuity and drives alert fatigue.
  - On D1, Random Forest achieved FPR = **13.13%** (649 false alarms).
  - On MMLLM, XGBoost achieved FPR = **5.11%** (12 false alarms).
- **False Negatives (FNR):** Missing active phishing attacks exposes the enterprise to credential theft and malware delivery.
  - On D1, FNR was **20.68%** (846 missed phishing sites).
  - On MMLLM, FNR was **37.21%** (16 missed phishing sites).
- **Threshold Policy:** For high-security environments, lowering the threshold reduces FNR (maximizing detection) at the cost of higher FPR. In low-friction consumer environments, raising the threshold guarantees low FPR.

---

## 9. Generated Visualizations & Artifacts
The following artifacts were saved during Phase 4:

### Figures (`reports/figures/`):
- [D1 ROC Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/d1_roc_curves.png)
- [D1 Precision-Recall Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/d1_pr_curves.png)
- [D1 Test Confusion Matrix](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/d1_confusion_matrices.png)
- [MMLLM ROC Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/mmllm_roc_curves.png)
- [MMLLM Precision-Recall Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/mmllm_pr_curves.png)
- [MMLLM Test Confusion Matrix](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/mmllm_confusion_matrices.png)
- [Cross-Dataset Model Comparison Chart](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/model_comparison_chart.png)

### Serialized Models (`models/url/`):
- `d1_logistic_regression.joblib`
- `d1_random_forest.joblib` *(Winning D1 Model)*
- `d1_xgboost.joblib`
- `mmllm_logistic_regression.joblib`
- `mmllm_random_forest.joblib`
- `mmllm_xgboost.joblib` *(Winning MMLLM Model)*

### Predictions (`experiments/url/`):
- `d1_val_predictions.csv`, `d1_test_predictions.csv`
- `mmllm_val_predictions.csv`, `mmllm_test_predictions.csv`

---

## 10. Limitations & Boundary Confirmation
1. **Unimodal Boundary:** URL features cannot detect attacks that rely on visual logo spoofing or evasive DOM script obfuscation.
2. **Blocked Data:** D1 HTML remains unextracted; `phish360.zip` remains encrypted.
3. **Phase Boundary:** Phase 4 is complete. HTML modeling, screenshot embeddings, and multimodal fusion belong to subsequent phases.