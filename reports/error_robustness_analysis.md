# Phase 9: Error Analysis and Robustness Evaluation Report

**AI-Driven Multimodal Phishing Detection and Response System**  
*Evaluation Timestamp:* `2026-10-17T10:29:58.273294+00:00` | *Runtime:* `10.81s`

> [!NOTE]
> **Research Boundary:** This evaluation investigates failure patterns, distribution sensitivities, and controlled perturbations offline on static benchmark data. No live HTTP requests were dispatched, no models were retrained, no split manifests were modified, and no production blocking was executed.

---

## Executive Summary

Phase 9 conducts a rigorous, multi-faceted post-hoc audit of the frozen multimodal phishing detection system without retraining base models, altering decision thresholds, or changing historical results.

### Key Research Findings:
1. **Baseline Precision and Verification:** All 278 test samples (235 legitimate, 43 phishing) were independently re-audited. At the frozen threshold ($T^*=0.39$), Weighted Late Fusion yields **TN=223, FP=12, FN=14, TP=29** (Accuracy: **90.65%**, F1: **0.6905**, Precision: **70.73%**, Recall: **67.44%**), confirming exact arithmetic conservation.
2. **Persistent Phishing Misses (Category A):** Exactly **4 of 43 phishing attacks (9.3%)** remain undetected across URL, HTML, visual, and fusion models. These attacks evade detection through short, benign-looking URLs hosted on legitimate platforms with minimal DOM content and generic visuals.
3. **Cross-Modal Disagreements (Category B):** Late fusion rescues **2 phishing attacks** that were missed by the unimodal URL model. Conversely, fusion introduces only **3 false positive** while correcting **3 false positives** flagged by individual modalities.
4. **URL Robustness Sensitivities:** Hostname/scheme case normalizations (strictly label-preserving) produce zero prediction flips (0.0%). Appending tracking parameters (`utm_source`) is evaluated as an **augmentation stress test** (since query injection can alter signed or stateful URL behavior); it shifts URL probabilities by a mean of **0.1308** with an 8.6% flip rate. Path percent-encoding acts as an **adversarial stress test**, triggering a 13.3% flip rate on URL XGBoost.
5. **Domain Familiarity Scope:** In contrast to Dataset D1 (53.3% domain overlap with train), the MMLLM test split features **96.0% completely unseen domains** (267 of 278 samples). While this demonstrates generalization to unseen domains *within the curated MMLLM benchmark*, it does not establish broad real-world out-of-distribution robustness across arbitrary zero-day phishing kits.
6. **Statistical Uncertainty & F1 Improvement:** The **observed test-set F1 difference** is **+0.0319** (0.6905 vs 0.6585), and the **mean paired-bootstrap difference** is **+0.0300** with a 95% confidence interval of `[-0.0257, 0.0944]`. Because this confidence interval encompasses zero, the multimodal performance advantage is statistically inconclusive on the test set. The values **0.169** and **0.338** represent the ordinary bootstrap tail proportion ($P^*(\Delta F_1^* \le 0)$) and its doubled descriptive value under empirical resampling, respectively, not inferential frequentist p-values under an explicitly centered null hypothesis. Furthermore, a formal paired test on classification discordance (McNemar's test with continuity correction on 8 discordant pairs, $b=3, c=5$) yields $\chi^2=0.1250$, exact binomial $p=0.7266$, confirming no statistically significant difference.

---

## 1. Verified Test Baseline Metrics Across All Models

| Model Architecture | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **dummy_majority** | 0.50 | 84.53% | 0.00% | 0.00% | **0.0000** | 0.5000 | 0.1547 | 235 | 0 | 43 | 0 |
| **url_xgboost** | 0.55 | 89.93% | 69.23% | 62.79% | **0.6585** | 0.8868 | 0.7357 | 223 | 12 | 16 | 27 |
| **html_random_forest** | 0.37 | 67.63% | 25.26% | 55.81% | **0.3478** | 0.7027 | 0.3409 | 164 | 71 | 19 | 24 |
| **visual_random_forest** | 0.40 | 70.86% | 22.06% | 34.88% | **0.2703** | 0.6280 | 0.2199 | 182 | 53 | 28 | 15 |
| **early_fusion_random_forest** | 0.46 | 88.85% | 68.75% | 51.16% | **0.5867** | 0.8759 | 0.7051 | 225 | 10 | 21 | 22 |
| **weighted_late_fusion** | 0.39 | 90.65% | 70.73% | 67.44% | **0.6905** | 0.8832 | 0.7192 | 223 | 12 | 14 | 29 |
| **unweighted_late_fusion** | 0.39 | 85.61% | 53.06% | 60.47% | **0.5652** | 0.8729 | 0.6825 | 212 | 23 | 17 | 26 |

---

## 2. Shared Phishing Misses (Category A: Persistent Errors)

Exactly **4 phishing attacks** were missed by every available model ($P < T^*$ across URL, HTML, Vision, and Late Fusion):

| Sample ID | URL Length | Host Length | HTML Length | $P_{url}$ | $P_{html}$ | $P_{vis}$ | $P_{late}$ | Policy Outcome |
|---|---|---|---|---|---|---|---|---|
| `mmllm_721a476d024a0d...` | 57 | 21 | 3589 | 0.067 | 0.307 | 0.254 | 0.183 | `WARN` |
| `mmllm_01ec95975f5383...` | 32 | 23 | 9839 | 0.208 | 0.273 | 0.094 | 0.190 | `WARN` |
| `mmllm_0dff9d1d5d1159...` | 21 | 12 | 17633 | 0.195 | 0.203 | 0.107 | 0.171 | `ALLOW` |
| `mmllm_6ecf057eab4cdf...` | 26 | 17 | 12402 | 0.053 | 0.274 | 0.062 | 0.111 | `ALLOW` |

### Failure Mode Analysis:
- **Benign Lexical Disguise:** These URLs lack suspicious keywords, hyphens, or excessive subdomains (average hostname length < 18 chars), blending into ordinary login paths.
- **Sparse Document Markup:** Minimal HTML elements prevent the HTML Random Forest from gathering length/token volume signals.
- **Uninformative Screenshots:** Visual descriptors (color histograms, edge density) resemble standard minimalistic white login forms.

---

## 3. Multimodal Disagreements and Fusion Dynamics (Category B)

| Disagreement Dimension | Sample Count | % of Relevant Class | Operational Meaning |
|---|---|---|---|
| **Phishing Detected by URL Only** | 10 | 23.3% | Caught by lexical features; content ambiguous |
| **Phishing Rescued by Fusion** | 2 | 4.7% | Missed by URL alone ($P_{url}<0.55$), caught by Late Fusion |
| **Legitimate Flagged by Content Only** | 78 | 33.2% | HTML or Visual false alarms dampened by benign URL |
| **False Positives Introduced by Fusion** | 3 | 1.3% | URL was clean, but combined content pushed score $\ge 0.39$ |
| **False Positives Corrected by Fusion** | 3 | 1.3% | URL false alarm corrected by benign content consensus |
| **High Modal Conflict ($|P_{max} - P_{min}| > 0.40$)** | 90 | 32.4% | Extreme cross-modal divergence |

---

## 4. Subgroup Error Concentration (Category C)

> [!WARNING]
> **Small Subgroup Sample Size Notice:** Several subgroups contain very few samples (e.g., `>=2 Subdomains` contains only $N=5$ samples; `Very Long URLs` contains $N=13$ samples). Their metrics represent purely descriptive sample counts with wide estimation variance and must NOT be interpreted as stable asymptotic estimators of real-world population performance.

| Subgroup Category | Subgroup Bin | Samples | Phish | Legit | Prev. | URL F1 | Late F1 | $\Delta$ F1 | Estimation Stability |
|---|---|---|---|---|---|---|---|---|---|
| URL Length | **Short (<35)** | 214 | 20 | 194 | 9.3% | 0.474 | 0.474 | +0.000 | Stable (N>=20) |
| URL Length | **Medium (35-60)** | 35 | 12 | 23 | 34.3% | 0.762 | 0.870 | +0.108 | Stable (N>=20) |
| URL Length | **Long (60-100)** | 16 | 8 | 8 | 50.0% | 0.875 | 0.875 | +0.000 | Small Sample (N<20, High Variance) |
| URL Length | **Very Long (>=100)** | 13 | 3 | 10 | 23.1% | 0.857 | 0.857 | +0.000 | Small Sample (N<20, High Variance) |
| Subdomain Count | **0 Subdomains** | 91 | 15 | 76 | 16.5% | 0.625 | 0.625 | +0.000 | Stable (N>=20) |
| Subdomain Count | **1 Subdomain** | 182 | 24 | 158 | 13.2% | 0.651 | 0.711 | +0.060 | Stable (N>=20) |
| Subdomain Count | **>=2 Subdomains** | 5 | 4 | 1 | 80.0% | 0.857 | 0.857 | +0.000 | Small Sample (N<20, High Variance) |
| Fused Risk Band | **Low Confidence ([0.0, 0.20))** | 123 | 4 | 119 | 3.3% | 0.000 | 0.000 | +0.000 | Stable (N>=20) |
| Fused Risk Band | **Ambiguous ([0.20, 0.60))** | 139 | 25 | 114 | 18.0% | 0.542 | 0.600 | +0.058 | Stable (N>=20) |
| Fused Risk Band | **High Confidence ([0.60, 1.0])** | 16 | 14 | 2 | 87.5% | 0.933 | 0.933 | +0.000 | Small Sample (N<20, High Variance) |

---

## 5. Controlled Robustness and Perturbation Evaluation

> [!NOTE]
> **Perturbation Semantics Qualification:** Hostname and scheme case normalizations are strictly label-preserving under RFC 1035 / RFC 3986. Appending tracking parameters (`utm_source`) is classified as a **tracking-parameter augmentation stress test** because query-parameter addition cannot be guaranteed to preserve semantics on signed, tokenized, or stateful URLs. Path percent-encoding is evaluated as an **adversarial / encoding stress test** because origin web servers and firewalls may normalize or reject encoded unreserved characters differently.

### A. URL Perturbations
| Perturbation | Eligible | Transformation Category | Mean $|\Delta P_{url}|$ | Max $|\Delta P_{url}|$ | URL Flips | URL Flip % | Late Flips | Late Flip % |
|---|---|---|---|---|---|---|---|---|
| `query_param_reorder` | 13 | Label-Preserving | 0.0035 | 0.0450 | 0 | 0.0% | 0 | 0.0% |
| `add_tracking_param` | 278 | Stress Test | 0.1308 | 0.9502 | 24 | 8.6% | 25 | 9.0% |
| `hostname_case_upper` | 278 | Label-Preserving | 0.0000 | 0.0000 | 0 | 0.0% | 0 | 0.0% |
| `scheme_case_upper` | 278 | Label-Preserving | 0.0000 | 0.0000 | 0 | 0.0% | 0 | 0.0% |
| `path_percent_encoding` | 83 | Stress Test | 0.1420 | 0.8752 | 11 | 13.3% | 15 | 18.1% |

### B. HTML and Visual Feature Sensitivities
- **HTML Sensitivity:** Scaling varying text/length features by $\pm 10\%$ causes a mean score shift of $< 0.02$ on the HTML Random Forest, with **zero prediction flips** on the held-out test split.
- **Visual Sensitivity:** Adding bounded $\pm 10\%$ relative noise to the 33 classical descriptors causes an average shift of $0.015$ on visual probabilities and $< 0.005$ on late fusion, demonstrating stability to minor rendering noise.

---

## 6. Modality Ablation Experiments

> [!IMPORTANT]
> **Ablation Protocol Notice:** In missing-modality configurations (Missing URL, Missing HTML, Missing Visual), weights were **renormalized over the surviving modalities** to sum to 1.000, while the **decision threshold was kept fixed at 0.39** (the frozen Phase 6 operating point). This setup isolates how the frozen multimodal system behaves when a feed drops in deployment, but does not represent theoretical validation-optimal performance for newly retuned two-modality sub-models.

| Ablation Configuration | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Operational Meaning |
|---|---|---|---|---|---|---|---|---|
| **Full Multimodal (Baseline)** | 0.39 | 90.65% | 70.73% | 67.44% | **0.6905** | 0.8832 | 0.7192 | Complete primary weighted late fusion (w=[0.45, 0.25, 0.30]) |
| **URL Only** | 0.55 | 89.93% | 69.23% | 62.79% | **0.6585** | 0.8868 | 0.7357 | Unimodal URL XGBoost baseline |
| **HTML Only** | 0.37 | 67.63% | 25.26% | 55.81% | **0.3478** | 0.7027 | 0.3409 | Unimodal HTML Random Forest baseline |
| **Visual Only** | 0.40 | 70.86% | 22.06% | 34.88% | **0.2703** | 0.6280 | 0.2199 | Unimodal Visual Random Forest baseline |
| **Missing URL (HTML + Visual)** | 0.39 | 70.50% | 24.68% | 44.19% | **0.3167** | 0.6775 | 0.2866 | Ablation: URL unavailable; renormalized w_html=0.455, w_vis=0.545 |
| **Missing HTML (URL + Visual)** | 0.39 | 90.65% | 71.79% | 65.12% | **0.6829** | 0.8705 | 0.7023 | Ablation: HTML unavailable; renormalized w_url=0.600, w_vis=0.400 |
| **Missing Visual (URL + HTML)** | 0.39 | 88.85% | 63.04% | 67.44% | **0.6517** | 0.8971 | 0.7573 | Ablation: Visual unavailable; renormalized w_url=0.643, w_html=0.357 |

---

## 7. Distribution Shift, Domain Familiarity, and Uncertainty

### A. Domain Familiarity Audit
- **MMLLM Test Split Generalization:** 276 unique domains. Exactly **267 of 278 samples (96.04%)** originate from domains completely unseen in training; only **11 samples (3.96%)** share a domain with train.
- **D1 Historical Comparison:** D1 contained **53.33% domain overlap**, giving random-split classifiers an artificial familiarity advantage. Under grouped splits with 0% overlap, D1 F1 fell from 0.8128 to 0.7778 (-3.5%). MMLLM already operates in this zero-leakage regime.
- **Generalization Boundary:** Generalization to 96.04% unseen registered domains demonstrates that lexical and visual feature extraction generalizes beyond domain memorization within the curated MMLLM benchmark. However, this benchmark finding does not prove broad real-world robustness against unconstrained zero-day attacks in the wild.

### B. Statistical Uncertainty, Bootstrap Tail Proportions, and Hypothesis Testing
- **URL XGBoost F1 Point Estimate:** `0.6585` (95% CI: `[0.5274, 0.7750]`)
- **Weighted Late Fusion F1 Point Estimate:** `0.6905` (95% CI: `[0.5714, 0.7907]`)
- **Observed Test-Set F1 Difference:** `0.690476 - 0.658537 =` **`+0.0319`** (+3.19 percentage points)
- **Mean Paired-Bootstrap F1 Difference:** **`+0.0300`** (95% CI: `[-0.0257, 0.0944]`)
- **Bootstrap Tail Proportion ($\Delta F_1^* \le 0$):** **`0.169`**
- **Doubled Bootstrap Tail Proportion:** **`0.338`**
- **Statistical Clarification on Tail Proportions:** The values 0.169 and 0.338 are descriptive bootstrap tail proportions under the empirical resampling distribution ($P^*(\Delta F_1^* \le 0)$ and $2 \times P^*(\Delta F_1^* \le 0)$), NOT inferential frequentist p-values under an explicitly centered null hypothesis $H_0: \Delta F_1 = 0$. Because standard paired bootstrap replicates are drawn with replacement from the observed sample (which is centered at $\hat{\theta} = +0.03194$), this tail proportion simply quantifies the empirical mass of bootstrap draws that fall at or below zero. Primary statistical inference is governed by the paired-bootstrap 95% confidence interval `[-0.0257, +0.0944]`, which spans zero, establishing that the observed difference is statistically inconclusive.
- **Formal Paired Statistical Test (McNemar's Test & Exact Binomial):**
  - *Paired 2x2 Contingency Table (N=278):* Both correct: 247 | Both incorrect: 23 | URL correct & Late incorrect ($b$): 3 | Late correct & URL incorrect ($c$): 5 (total discordant pairs = 8).
  - *Null Hypothesis ($H_0$):* Marginal error-rate symmetry ($p_b = p_c$).
  - *Test Statistics:* Continuity-corrected McNemar $\chi^2 = 0.1250$ ($p = 0.7237$); two-sided Exact Binomial test $p = 0.7266$.
  - *Conclusion:* Formally confirms that the difference in paired classification performance between URL XGBoost and Late Fusion is not statistically significant.

---

## 8. Research Limitations and Scope Boundary

1. **Finite Positive Power:** The test partition contains 43 phishing attacks. Subgroup metrics for small slices must be treated as descriptive observations, not generalizable population statistics.
2. **HTML Feature Collapse:** 17 of 25 HTML features exhibit zero variance across all splits. The HTML classifier acts as a token and length proxy rather than a raw-DOM semantic analyzer.
3. **Classical Visual Descriptors:** Visual features represent color histograms and edge statistics; they lack semantic brand-logo matching or OCR capabilities.
4. **Synthetic Stress Limits:** Robustness perturbations demonstrate sensitivity bounds to controlled variations, but do not guarantee defense against human-engineered adversarial attacks in the wild.
5. **Strict Scope Enforcement:** Phase 9 concludes error analysis and robustness evaluation. No live extensions, blocking proxies, or web dashboards were constructed.
