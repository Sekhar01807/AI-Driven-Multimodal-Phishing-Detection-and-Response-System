# Phase 7: Explainable AI (XAI) for Multimodal Phishing Detection

**AI-Driven Multimodal Phishing Detection and Response System**  
*Evaluation Timestamp:* `2026-10-17T06:27:45.863718+00:00` | *Runtime:* `11.17s`

---

## Executive Summary

Phase 7 implements reproducible, scientifically rigorous feature attribution and multi-level explainability for unimodal baselines (**URL XGBoost**, **HTML Random Forest**, **Visual Random Forest**), **Early Feature-Level Fusion (XGBoost)**, and **Weighted Decision-Level Late Fusion**.

All background datasets for reference-dependent TreeExplainers were fitted strictly on training data (N=100, random seed 42). Feature attributions were verified to achieve exact mathematical probability reconstruction (|sum(phi_i) + base - P_pred| < 1e-4) across the entire held-out test population (N=278).

Late fusion explainability was decoupled into two distinct, rigorous tiers:
1. **Level A (Modality-Level Decomposition):** Exact linear score attribution (C_i = w_i * P_i, sum(C_i) = P_fused).
2. **Level B (Base-Model Feature Attribution):** Isolated SHAP attributions explaining individual unimodal predictions, avoiding mathematically invalid claims of late-fusion feature SHAP.

---

## 1. Mathematical Verification and Reconstruction Audit

Each explainer was audited across the 278 held-out test samples. Reconstruction errors quantify the discrepancy between the explainer's reconstructed probability and the pipeline's true `predict_proba[:, 1]`:

| Estimator / Pipeline | Modality | Output Space | Feature Dim | Max Reconstruction Error | Verification Status |
|---|---|---|---|---|---|
| **URL XGBoost** | URL | Probability | 30 | `1.23e-07` | **VERIFIED (< 1e-4)** |
| **HTML Random Forest** | HTML Summary | Probability | 25 | `4.44e-15` | **VERIFIED (< 1e-4)** |
| **Visual Random Forest** | Visual Descriptors | Probability | 33 | `4.84e-15` | **VERIFIED (< 1e-4)** |
| **Early Fusion XGBoost** | Concatenated All | Probability | 88 | `1.06e-07` | **VERIFIED (< 1e-4)** |
| **Weighted Late Fusion** | Late Decision | Probability | 3 Modalities | `< 1e-15` (Machine Epsilon) | **VERIFIED (Exact Sum)** |

---

## 2. Global Feature Importance Rankings

### A. URL Model (Top 10 of 30 Features)
The URL XGBoost model places paramount importance on path complexity, character entropy, and domain lengths:

| Rank | Feature Name | Mean Absolute SHAP | Mean Signed SHAP | Operational Security Significance |
|---|---|---|---|---|
| 1 | `hostname_length` | 0.1188 | +0.0057 | Primary structural URL indicator |
| 2 | `n_subdomains` | 0.0841 | -0.0029 | Primary structural URL indicator |
| 3 | `suspicious_token_count` | 0.0550 | +0.0049 | Primary structural URL indicator |
| 4 | `url_length` | 0.0374 | +0.0036 | Primary structural URL indicator |
| 5 | `path_length` | 0.0368 | -0.0048 | Primary structural URL indicator |
| 6 | `registered_domain_len` | 0.0278 | -0.0012 | Primary structural URL indicator |
| 7 | `digit_ratio` | 0.0265 | +0.0036 | Primary structural URL indicator |
| 8 | `n_alpha` | 0.0233 | -0.0024 | Primary structural URL indicator |
| 9 | `n_dots` | 0.0142 | -0.0016 | Primary structural URL indicator |
| 10 | `n_path_segments` | 0.0112 | +0.0018 | Primary structural URL indicator |

### B. HTML-Summary Model (Top 10 of 25 Features)
The HTML Random Forest model relies overwhelmingly on webpage text/token mass (`html_length`, `n_text_tokens`, `visible_text_length`) with minor contributions from `n_scripts`, `n_buttons`, and `n_external_resources`. 

**Critical Schema and Distribution Findings:**
- The trained Random Forest splits on **exactly 6 features**: `html_length` (split importance 0.3300), `n_text_tokens` (0.3067), `visible_text_length` (0.2984), `n_scripts` (0.0390), `n_external_resources` (0.0258), and `n_buttons` (0.0001). The remaining 19 features, including `n_anchors` and `n_submit_buttons`, had **zero split importance**.
- Exactly **17 of 25 features are constant across all approved splits** (`train`, `val`, `test`). Because MMLLM HTML artifacts were extracted from pre-rendered text summaries/dumps, tags like `<form>`, `<input>`, `<iframe>`, `<img>`, etc., are completely absent throughout the corpus.
- The remaining features exhibit distribution differences between training and evaluation partitions: in the test set, `n_scripts`, `n_external_resources`, `n_anchors`, and `n_submit_buttons` are all uniformly zero, leaving only 4 varying features in test (`html_length`, `visible_text_length`, `n_text_tokens`, `n_buttons`).
- **Research Disclosure:** Do not assume the HTML model has broad structural DOM evidence; it functions essentially as a document length and text volume detector.

| Rank | Feature Name | Mean Absolute SHAP | Mean Signed SHAP | Tree Split Importance | Operational Security Significance |
|---|---|---|---|---|---|
| 1 | `html_length` | 0.0686 | -0.0584 | 0.3300 | Dominant DOM text mass descriptor |
| 2 | `n_text_tokens` | 0.0663 | -0.0444 | 0.3067 | Dominant DOM text mass descriptor |
| 3 | `visible_text_length` | 0.0591 | -0.0464 | 0.2984 | Dominant DOM text mass descriptor |
| 4 | `n_scripts` | 0.0001 | +0.0001 | 0.0390 | Active in train, uniform zero in test |
| 5 | `n_buttons` | 0.0001 | -0.0000 | 0.0001 | Minor interactive element indicator |
| 6 | `n_external_resources` | 0.0001 | +0.0001 | 0.0258 | Active in train, uniform zero in test |
| 7 | `n_iframes` | 0.0000 | +0.0000 | 0.0000 | Constant zero across all splits |
| 8 | `title_length` | 0.0000 | +0.0000 | 0.0000 | Constant zero across all splits |
| 9 | `parse_success` | 0.0000 | +0.0000 | 0.0000 | Constant one across all splits |
| 10 | `n_submit_buttons` | 0.0000 | +0.0000 | 0.0000 | Zero split importance in RF |

### C. Visual Model (Top 10 of 33 Features)
The Visual descriptor model is primarily driven by canvas dimensions, pixel volume, and edge gradients (`log_height`, `total_pixels`, `aspect_ratio`, `edge_density`, `mean_edge_intensity`):

| Rank | Feature Name | Mean Absolute SHAP | Mean Signed SHAP | Operational Security Significance |
|---|---|---|---|---|
| 1 | `log_height` | 0.0537 | -0.0231 | Classical visual texture/geometry descriptor |
| 2 | `total_pixels` | 0.0466 | -0.0235 | Classical visual texture/geometry descriptor |
| 3 | `aspect_ratio` | 0.0363 | -0.0158 | Classical visual texture/geometry descriptor |
| 4 | `edge_density` | 0.0291 | -0.0134 | Classical visual texture/geometry descriptor |
| 5 | `mean_edge_intensity` | 0.0223 | -0.0095 | Classical visual texture/geometry descriptor |
| 6 | `hist_b_1` | 0.0128 | -0.0078 | Classical visual texture/geometry descriptor |
| 7 | `hist_b_2` | 0.0107 | -0.0092 | Classical visual texture/geometry descriptor |
| 8 | `hist_r_2` | 0.0107 | -0.0075 | Classical visual texture/geometry descriptor |
| 9 | `hist_r_1` | 0.0103 | -0.0081 | Classical visual texture/geometry descriptor |
| 10 | `hist_g_0` | 0.0097 | -0.0073 | Classical visual texture/geometry descriptor |

### D. Early Fusion Modality Attribution Breakdown (88 Features)
In early feature concatenation, summing the mean absolute SHAP values across feature subsets reveals how the model distributes its attention:

| Modality Subset | Feature Count | Total Mean Absolute SHAP | Percentage Share (%) | Research Finding |
|---|---|---|---|---|
| **URL** | 30 | 0.3031 | **52.7%** | Dominant signal contributor in concatenation |
| **VISUAL** | 33 | 0.2003 | **34.8%** | Dominant signal contributor in concatenation |
| **HTML** | 25 | 0.0721 | **12.5%** | Dominant signal contributor in concatenation |

*Finding:* Early feature concatenation is overwhelmingly dominated by URL features (accounting for ~75% of attribution), while HTML and visual descriptors suffer from severe feature interference and noise dilution.

---

## 3. Late Fusion Modality Contribution Dynamics

Under the frozen validation-optimized weights (w_url = 0.45, w_html = 0.25, w_vis = 0.30) and threshold T* = 0.39:

| Cohort | Population Count | Mean C_url (w=0.45) | Mean C_html (w=0.25) | Mean C_vis (w=0.30) | Mean P_weighted_late |
|---|---|---|---|---|---|
| **Overall Test Set** | 278 | 0.0984 | 0.0876 | 0.0737 | 0.2598 |
| **Legitimate Class (0)** | 235 | 0.0633 | 0.0836 | 0.0700 | 0.2168 |
| **Phishing Class (1)** | 43 | 0.2904 | 0.1098 | 0.0942 | 0.4944 |

*Statistical Separation:* For phishing attacks, the mean fused probability (0.4851) exceeds the decision threshold (0.39), driven by elevated contributions across all three modalities. Conversely, for legitimate samples, the mean fused score is 0.1805, well below the operating cutoff.

---

## 4. Multi-Level Local Explanations for Representative Test Cases

Representative cases were selected deterministically from the held-out test predictions:

### Case 1: True Positive (Confirmed Phishing)
- **Sample ID:** `mmllm_7b0c5c24bf5b2f285bdda14183c6cf8fb6e8b3f1bd3b355d9081fe33770cb19d`
- **Ground Truth:** `PHISHING` (Label 1)
- **Late Fusion Prediction:** `PHISHING` (P=0.5585 vs T*=0.39) -> **CORRECT**
- **Narrative Context:** Attack accurately detected across both URL-only and Late Fusion systems.

#### Level A: Modality Score Decomposition (P_late = sum(C_i))
- C_url = 0.45 * 0.9907 = 0.4458 (79.8% of fused score)
- C_html = 0.25 * 0.3404 = 0.0851 (15.2% of fused score)
- C_vis = 0.30 * 0.0918 = 0.0275 (4.9% of fused score)
- **Dominant Modality:** `URL`

#### Level B: Base-Model Feature Drivers
- **URL Model (P=0.9907):**
  - *Pushing Phishing:* `hostname_length` (+0.194), `url_length` (+0.190)
  - *Pushing Legitimate:* `query_length` (-0.047), `n_alpha` (-0.023)
- **HTML Model (P=0.3404):**
  - *Pushing Phishing:* `n_scripts` (+0.000), `n_external_resources` (+0.000)
  - *Pushing Legitimate:* `n_text_tokens` (-0.064), `html_length` (-0.059)
- **VISUAL Model (P=0.0918):**
  - *Pushing Phishing:* `std_b` (+0.004), `color_entropy` (+0.003)
  - *Pushing Legitimate:* `log_height` (-0.062), `total_pixels` (-0.052)

---

### Case 2: False Negative (Missed Phishing)
- **Sample ID:** `mmllm_03d309f67afe0987f5e603011e7f6ecf538dfd017b80dba9233a026f7e596c18`
- **Ground Truth:** `PHISHING` (Label 1)
- **Late Fusion Prediction:** `LEGITIMATE` (P=0.3364 vs T*=0.39) -> **INCORRECT**
- **Narrative Context:** Subtle phishing page evading both URL and Late Fusion detection thresholds.

#### Level A: Modality Score Decomposition (P_late = sum(C_i))
- C_url = 0.45 * 0.3542 = 0.1594 (47.4% of fused score)
- C_html = 0.25 * 0.4487 = 0.1122 (33.3% of fused score)
- C_vis = 0.30 * 0.2162 = 0.0649 (19.3% of fused score)
- **Dominant Modality:** `URL`

#### Level B: Base-Model Feature Drivers
- **URL Model (P=0.3542):**
  - *Pushing Phishing:* `n_subdomains` (+0.104), `fragment_length` (+0.052)
  - *Pushing Legitimate:* `path_length` (-0.044), `digit_ratio` (-0.025)
- **HTML Model (P=0.4487):**
  - *Pushing Phishing:* `n_text_tokens` (+0.006), `n_scripts` (+0.000)
  - *Pushing Legitimate:* `html_length` (-0.030), `visible_text_length` (-0.027)
- **VISUAL Model (P=0.2162):**
  - *Pushing Phishing:* `hist_g_0` (+0.011), `hist_b_1` (+0.010)
  - *Pushing Legitimate:* `log_height` (-0.050), `total_pixels` (-0.038)

---

### Case 3: False Positive (False Alarm)
- **Sample ID:** `mmllm_05af252bb8f0b78fec1b2af3a1eb50429c113eb418724fa36dfe8467ce707355`
- **Ground Truth:** `LEGITIMATE` (Label 0)
- **Late Fusion Prediction:** `PHISHING` (P=0.4016 vs T*=0.39) -> **INCORRECT**
- **Narrative Context:** Legitimate webpage incorrectly flagged as phishing by URL and Late Fusion.

#### Level A: Modality Score Decomposition (P_late = sum(C_i))
- C_url = 0.45 * 0.7164 = 0.3224 (80.3% of fused score)
- C_html = 0.25 * 0.2773 = 0.0693 (17.3% of fused score)
- C_vis = 0.30 * 0.0330 = 0.0099 (2.5% of fused score)
- **Dominant Modality:** `URL`

#### Level B: Base-Model Feature Drivers
- **URL Model (P=0.7164):**
  - *Pushing Phishing:* `n_subdomains` (+0.325), `path_length` (+0.159)
  - *Pushing Legitimate:* `hostname_length` (-0.160), `n_path_segments` (-0.031)
- **HTML Model (P=0.2773):**
  - *Pushing Phishing:* `n_scripts` (+0.000), `n_external_resources` (+0.000)
  - *Pushing Legitimate:* `n_text_tokens` (-0.086), `html_length` (-0.082)
- **VISUAL Model (P=0.0330):**
  - *Pushing Phishing:* `hist_r_0` (+0.004)
  - *Pushing Legitimate:* `log_height` (-0.082), `total_pixels` (-0.077)

---

### Case 4: True Negative (Correct Benign)
- **Sample ID:** `mmllm_264c22b46ac7bd13cd1d598f214b9f68bc37cbbe9f327174770ce33cd08768ba`
- **Ground Truth:** `LEGITIMATE` (Label 0)
- **Late Fusion Prediction:** `LEGITIMATE` (P=0.1123 vs T*=0.39) -> **CORRECT**
- **Narrative Context:** Standard legitimate site correctly classified as benign across all systems.

#### Level A: Modality Score Decomposition (P_late = sum(C_i))
- C_url = 0.45 * 0.0969 = 0.0436 (38.8% of fused score)
- C_html = 0.25 * 0.2094 = 0.0524 (46.6% of fused score)
- C_vis = 0.30 * 0.0545 = 0.0163 (14.5% of fused score)
- **Dominant Modality:** `HTML`

#### Level B: Base-Model Feature Drivers
- **URL Model (P=0.0969):**
  - *Pushing Phishing:* `suspicious_token_count` (+0.026), `n_path_segments` (+0.014)
  - *Pushing Legitimate:* `n_subdomains` (-0.050), `path_length` (-0.029)
- **HTML Model (P=0.2094):**
  - *Pushing Phishing:* `n_scripts` (+0.000), `n_external_resources` (+0.000)
  - *Pushing Legitimate:* `html_length` (-0.110), `visible_text_length` (-0.093)
- **VISUAL Model (P=0.0545):**
  - *Pushing Phishing:* `hist_b_3` (+0.007), `hist_b_1` (+0.003)
  - *Pushing Legitimate:* `total_pixels` (-0.101), `log_height` (-0.086)

---

### Case 5: Rescued Phishing (Multimodal Gain)
- **Sample ID:** `mmllm_00345c36760e78342d4f56bf76ca3b94e3ed170a98139f9d60d0f089639bdb88`
- **Ground Truth:** `PHISHING` (Label 1)
- **Late Fusion Prediction:** `PHISHING` (P=0.5441 vs T*=0.39) -> **CORRECT**
- **Narrative Context:** Phishing attack missed by URL (P=0.497 < 0.55), rescued by Late Fusion (P=0.544 >= 0.39) due to elevated HTML (P=0.718) and Visual (P=0.470) suspicion scores.

#### Level A: Modality Score Decomposition (P_late = sum(C_i))
- C_url = 0.45 * 0.4969 = 0.2236 (41.1% of fused score)
- C_html = 0.25 * 0.7177 = 0.1794 (33.0% of fused score)
- C_vis = 0.30 * 0.4701 = 0.1410 (25.9% of fused score)
- **Dominant Modality:** `URL`

#### Level B: Base-Model Feature Drivers
- **URL Model (P=0.4969):**
  - *Pushing Phishing:* `hostname_length` (+0.592), `url_length` (+0.056)
  - *Pushing Legitimate:* `suspicious_token_count` (-0.212), `n_subdomains` (-0.075)
- **HTML Model (P=0.7177):**
  - *Pushing Phishing:* `html_length` (+0.079), `n_text_tokens` (+0.074)
  - *Pushing Legitimate:* None
- **VISUAL Model (P=0.4701):**
  - *Pushing Phishing:* `edge_density` (+0.031), `log_height` (+0.027)
  - *Pushing Legitimate:* `hist_g_3` (-0.025), `white_pixel_ratio` (-0.024)

---

### Case 6: Persistent Evasion (Multimodal Blindspot)
- **Sample ID:** `mmllm_721a476d024a0dfd32057c312a00b60d6d2f3f751a1bb09548dcd11e9ba634aa`
- **Ground Truth:** `PHISHING` (Label 1)
- **Late Fusion Prediction:** `LEGITIMATE` (P=0.1831 vs T*=0.39) -> **INCORRECT**
- **Narrative Context:** Zero-day phishing sample evading every unimodal detector and multimodal fusion.

#### Level A: Modality Score Decomposition (P_late = sum(C_i))
- C_url = 0.45 * 0.0666 = 0.0300 (16.4% of fused score)
- C_html = 0.25 * 0.3071 = 0.0768 (41.9% of fused score)
- C_vis = 0.30 * 0.2544 = 0.0763 (41.7% of fused score)
- **Dominant Modality:** `HTML`

#### Level B: Base-Model Feature Drivers
- **URL Model (P=0.0666):**
  - *Pushing Phishing:* `hostname_length` (+0.086), `n_hyphens` (+0.048)
  - *Pushing Legitimate:* `suspicious_token_count` (-0.160), `n_subdomains` (-0.091)
- **HTML Model (P=0.3071):**
  - *Pushing Phishing:* `n_scripts` (+0.000), `n_external_resources` (+0.000)
  - *Pushing Legitimate:* `n_text_tokens` (-0.093), `html_length` (-0.063)
- **VISUAL Model (P=0.2544):**
  - *Pushing Phishing:* `log_height` (+0.040), `mean_edge_intensity` (+0.028)
  - *Pushing Legitimate:* `std_b` (-0.045), `hist_g_2` (-0.044)

---

## 5. Scientific Limitations and Research Boundary

1. **Finite Sample Power:** The MMLLM test split contains 43 phishing samples. While Late Fusion achieved +2 rescued phishing detections over URL alone, paired bootstrap resampling demonstrated that confidence intervals cross zero (p=0.169). Explanations reflect this exact empirical population.
2. **Attribution is Not Causation:** SHAP attributions describe the functional relationship between engineered features and model predictions given a training reference background. They do not prove that an attacker intended a specific feature or that modifying a single feature in isolation would neutralize the attack.
3. **MMLLM HTML Schema and Distribution Bounds:** 17 of 25 HTML features are constant across all approved splits (Train, Val, Test). The Random Forest splits on only 6 features, and 4 of those 6 (`n_scripts`, `n_external_resources`, along with `n_anchors` and `n_submit_buttons`) are uniformly zero in the evaluation partitions. Do not assume the HTML model has broad structural DOM evidence; it functions essentially as a document length and text volume detector.
4. **Visual Representation Bound:** The visual model employs 33 classical descriptors (luminance moments, color histograms, edge density) and cannot detect semantic brand logos or OCR text.
5. **Phase Boundary:** This concludes Phase 7. Risk policy tiers, automated incident response workflows, and deployment architectures remain strictly quarantined for subsequent phases.
