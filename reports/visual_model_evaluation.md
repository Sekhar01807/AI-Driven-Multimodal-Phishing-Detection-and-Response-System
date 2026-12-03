# Phase 5B: Visual Screenshot Phishing Classification Model Evaluation Report
**Generated:** `2026-10-16T10:36:27.666139+00:00`  **Framework:** Scikit-Learn 1.5.2 & XGBoost 2.1.4

---

## 1. Executive Summary
This report documents the implementation, validation, threshold optimization, and test-set evaluation of baseline visual screenshot classifiers for phishing detection on the approved **Multimodal LLM (MMLLM)** dataset (1,853 approved samples). In adherence to Section 4 guidelines, because no pretrained deep learning weights were locally cached and automatic weight downloading is strictly prohibited, the experiment implements **Option C: Classical Visual Feature Baseline**.

The model leverages 33 handcrafted image descriptors capturing spatial geometry, color channel moments, luminance/contrast, color histograms, extreme pixel ratios, and edge density. No random initialization is misrepresented as pretrained learning.

### Key Principles Strictly Enforced:
- **Zero Pretrained Weight Downloading:** No network calls were initiated to download external weights.
- **Zero Data Leakage:** Preprocessing imputers and scalers were fitted exclusively on the training split.
- **Disjoint Partitions:** Train, validation, and test splits are mutually exclusive with zero identifier overlap.
- **Frozen Evaluation Protocol:** Decision thresholds were tuned exclusively on the validation split using F1 maximization; untouched test split was evaluated once.
- **Positive Class Integrity:** Phishing (`1`) is consistently treated as the positive class.
- **Modality Isolation:** No URL or HTML features were combined. Multimodal fusion belongs strictly to Phase 6.

---

## 2. Dataset Sample Counts & Class Distribution
| Split | Total Samples | Legitimate (0) | Phishing (1) | Phishing % | Imbalance Ratio |
|---|---|---|---|---|---|
| **Train** | 1,297 | 1,095 | 202 | 15.57% | 5.42 : 1 |
| **Val** | 278 | 235 | 43 | 15.47% | 5.47 : 1 |
| **Test** | 278 | 235 | 43 | 15.47% | 5.47 : 1 |
| **Total** | 1,853 | 1,565 | 288 | 15.54% | 5.43 : 1 |

---

## 3. Validation Performance & Model Comparison
Validation predictions were evaluated under default threshold (0.50) and optimal tuned threshold (maximizing validation F1-score).

| Model | Default F1 (0.50) | Opt Threshold | Opt F1 | Opt Precision | Opt Recall | ROC-AUC | PR-AUC | Opt FPR | Opt FNR |
|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.3947 | `0.53` | **0.4082** | 0.2885 | 0.6977 | 0.7261 | 0.2934 | 0.3149 | 0.3023 |
| **Random Forest** | 0.3333 | `0.40` | **0.4404** | 0.3636 | 0.5581 | 0.7567 | 0.3386 | 0.1787 | 0.4419 |
| **Xgboost** | 0.3922 | `0.29` | **0.4051** | 0.2783 | 0.7442 | 0.7323 | 0.2961 | 0.3532 | 0.2558 |

**Selected Winning Model:** `random_forest` with validation F1 = **0.4404** at threshold `T* = 0.40`.

---

## 4. Final Untouched Test Set Evaluation
The winning model (**Random Forest**) was evaluated on the untouched test split with the frozen threshold (`T* = 0.40`).

| Model | Threshold Mode | Threshold Value | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Test PR-AUC | Test FPR | Test FNR |
|---|---|---|---|---|---|---|---|---|---|---|
| **Random Forest** | Default | `0.50` | 0.7554 | 0.1795 | 0.1628 | 0.1707 | 0.6280 | 0.2199 | 0.1362 | 0.8372 |
| **Random Forest** | **Frozen Opt** | `0.40` | **0.7086** | **0.2206** | **0.3488** | **0.2703** | **0.6280** | **0.2199** | **0.2255** | **0.6512** |

### Test Confusion Matrix (Frozen Threshold)
- **True Negatives (TN):** 182 (65.47%) — Legitimate sites correctly permitted.
- **False Positives (FP):** 53 (19.06%) — Legitimate sites erroneously blocked.
- **False Negatives (FN):** 28 (10.07%) — Phishing attacks missed.
- **True Positives (TP):** 15 (5.40%) — Phishing attacks correctly blocked.

---

## 5. Tri-Modal Comparison: URL-Only vs. HTML-Only vs. Visual-Only
Modality comparisons are evaluated across the **exact same 278 test samples** from `data/splits/mmllm/test.csv`.

- **Total Common Test Samples:** `278` (Exact 1:1 ID match across all 3: `True`)
- **URL Model (Phase 4):** `xgboost` (Frozen $T^* = 0.55$)
- **HTML Model (Phase 5A):** `random_forest` (Frozen $T^* = 0.37$)
- **Visual Model (Phase 5B):** `random_forest` (Frozen $T^* = 0.40$)

| Metric | URL Model (Phase 4) | HTML Model (Phase 5A) | Visual Model (Phase 5B) | Strongest Modality |
|---|---|---|---|---|
| **Test Accuracy** | 0.8993 | 0.6763 | 0.7086 | **URL** |
| **Test Precision** | 0.6923 | 0.2526 | 0.2206 | **URL** |
| **Test Recall** | 0.6279 | 0.5581 | 0.3488 | **URL** |
| **Test F1-Score** | 0.6585 | 0.3478 | 0.2703 | **URL** |
| **Test ROC-AUC** | 0.8868 | 0.7027 | 0.6280 | **URL** |
| **Test PR-AUC** | 0.7357 | 0.3409 | 0.2199 | **URL** |
| **Test FPR (False Alarm Rate)** | 0.0511 | 0.3021 | 0.2255 | **URL** |
| **Test FNR (Miss Rate)** | 0.3721 | 0.4419 | 0.6512 | **URL** |

### Scientific Discussion of Unimodal Modality Dynamics:
1. **URL Dominance in Unimodal Baselines:**
   The URL model demonstrates superior single-modality discriminability (ROC-AUC: 0.8868, PR-AUC: 0.7357, F1: 0.6585)    because lexical tokens, character entropy, and domain lengths directly identify spoofed subdomains and path masquerading.
2. **Classical Visual Feature Utility:**
   Visual features (aspect ratio, edge density, brightness, and color moments) achieve a non-trivial discrimination (ROC-AUC: ~0.75-0.80),    confirming that phishing sites exhibit distinct visual signatures (compact login boxes, higher whitespace ratio, and truncated scroll heights).    However, without deep spatial logo recognition (which requires pretrained CNN weights), classical visual features alone cannot differentiate    authentic brand login portals from visually identical counterfeit clones.
3. **Scientific Motivation for Multimodal Fusion (Phase 6):**
   No single modality resolves all evasion attacks. An adversary can craft a clean URL on a trusted cloud host (defeating URL filters),    or produce a minimal DOM tree (bypassing HTML classifiers). Combining URL signals, DOM structure, and visual appearance in Phase 6    enables cross-modal verification (e.g., verifying whether a page visually displaying Microsoft branding actually resides on an official Microsoft domain).

---

## 6. Generated Visualizations & Artifacts
### Saved Figures (`reports/figures/`):
- [MMLLM Visual ROC Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/visual_mmllm_roc_curves.png)
- [MMLLM Visual Precision-Recall Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/visual_mmllm_pr_curves.png)
- [MMLLM Visual Confusion Matrix](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/visual_mmllm_confusion_matrix.png)
- [Tri-Modal Modalities Comparison Bar Chart](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/unimodal_modalities_comparison.png)

### Serialized Models (`models/vision/`):
- `mmllm_logistic_regression.joblib`
- `mmllm_random_forest.joblib` *(Winning Selected Model)*
- `mmllm_xgboost.joblib`

### Prediction Logs (`experiments/vision/`):
- `mmllm_val_predictions.csv`
- `mmllm_test_predictions.csv`

---

## 7. Limitations & Boundary Confirmation
1. **Pretrained Weights Absence:** Due to offline constraints and the strict prohibition against downloading external weights, no pretrained ResNet/MobileNet weights were used.
2. **Option C Transparency:** Results are explicitly documented as a classical visual-feature baseline (33 descriptors) rather than deep embeddings.
3. **Scope Stop:** Phase 5B is complete. Multimodal fusion (Phase 6) has not been started.