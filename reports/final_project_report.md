# AI-Driven Multimodal Phishing Detection and Response System: Final Research Report

**Academic Context:** Final-Semester Information Security Research Project  
**Investigation Framework:** Machine Learning & Cybersecurity Research (Offline Evaluation Only)  
**Report Version:** `1.0.0-final` | **Evaluation Date:** `October 2026`  

> [!NOTE]
> **Operational Research Boundary:** This study investigates machine learning classifiers, feature representations, explainability attributions, risk-scoring mechanics, and offline policy simulations strictly on frozen benchmark data. No live network traffic was dispatched, no automated web crawlers or browser extensions were deployed, no production web proxies or firewalls were modified, and no real-world website access was blocked.

---

## Abstract

Automated phishing detection is increasingly challenged by adversaries who craft sophisticated evasions across individual information channels, including lexical URL obfuscation, cloaked or dynamic Document Object Model (DOM) elements, and high-fidelity visual mimicry of trusted brand interfaces. While conventional security tooling relies predominantly on isolated unimodal heuristics, recent research has advocated for multimodal fusion architectures that synthesize signals across Uniform Resource Locators (URLs), HTML markup, and webpage screenshot imagery. In this study, we present a rigorous, reproducible, end-to-end empirical evaluation of multimodal phishing detection and risk scoring across 1,853 multimodal webpage captures from the approved Multimodal Large Language Model (MMLLM) benchmark, complemented by 60,228 samples from the historical Dataset D1. We systematically develop, audit, and compare unimodal baselines (URL XGBoost, HTML Random Forest, and Classical Visual Random Forest), early feature-level concatenation (88 dimensions), and decision-level late fusion (weighted and unweighted convex combinations).

On the held-out MMLLM test partition ($N=278$, 235 legitimate, 43 phishing), our validation-optimized weighted late fusion model ($w_{url}=0.45, w_{html}=0.25, w_{vis}=0.30$) operates at a frozen threshold ($T^*=0.39$), achieving **90.65% Accuracy**, **70.73% Precision**, **67.44% Recall**, **0.6905 F1-score**, **0.8832 ROC-AUC**, and **0.7192 PR-AUC** (TN=223, FP=12, FN=14, TP=29). In point-estimate comparison to the primary unimodal URL XGBoost baseline ($T^*=0.55$, F1=0.6585), weighted late fusion yields an observed test-set F1 improvement of $+0.03194$ (+3.19 percentage points). However, extensive paired bootstrap resampling ($B=1000$ iterations) reveals a 95% percentile confidence interval of `[-0.0257, +0.0944]` that spans zero, with a descriptive bootstrap tail proportion of $0.169$ falling at or below zero. Furthermore, formal paired hypothesis testing via continuity-corrected McNemar's test ($\chi^2 = 0.1250, p = 0.7237$) and exact binomial testing ($p = 0.7266$) on the 8 discordant test predictions demonstrates no statistically significant difference in classification accuracy.

Post-hoc explainability audits using TreeSHAP confirm that early concatenation is heavily dominated by URL signals (52.7% attribution share), whereas late fusion cleanly isolates modality-level score contributions. Comprehensive error analysis reveals that exactly 4 of 43 phishing attacks (9.3%) remain undetected across all classifiers due to benign lexical disguise and sparse content. Controlled perturbation stress tests demonstrate that query-parameter injection and path percent-encoding alter URL model probabilities by 0.1308 and 0.1420 on average, while label-preserving case normalizations exhibit perfect invariance. Simulated offline response-policy evaluations show that a three-tier risk policy reduces illustrative enterprise loss by 55.6% relative to binary blocking. We conclude that while multimodal late fusion provides operational flexibility and valuable operating-point trade-offs, the empirical evidence does not establish statistically reliable superiority over an optimized URL classifier on this benchmark.

---

## 2. Introduction and Research Motivation

Phishing remains a primary initial access vector in modern enterprise security breaches, serving as the conduit for credential harvesting, financial fraud, and unauthorized corporate network penetration. The economics of phishing attacks have shifted dramatically: automated phishing kits, reverse-proxy frameworks (e.g., Evilginx, Modlishka), and hosting on shared cloud infrastructures (e.g., Azure Blob Storage, AWS S3, Cloudflare Workers, Firebase) allow threat actors to deploy deceptive campaigns rapidly at minimal cost.

To defend against these campaigns, automated detection architectures have traditionally focused on single-modality channels:
1. **Lexical and Structural URL Analyzers:** Examine domain naming patterns, character distributions, Shannon entropy, and security heuristics. While computationally lightweight and deployable inline within DNS or HTTP proxies, URL-based models struggle against legitimate domain abuse, compromised subdomains, and obfuscated tracking links.
2. **HTML / DOM Analyzers:** Inspect static source code, Document Object Model (DOM) node hierarchies, script-to-content ratios, form action targets, and hidden elements. However, modern phishing kits circumvent static DOM analysis through heavy client-side JavaScript rendering, base64 obfuscation, dynamic DOM injection, or iframe redirection.
3. **Visual Screenshot Analyzers:** Capture rendered webpage screenshots to inspect visual layouts, brand logo presence, color schemes, and credential input forms. While immune to code-level obfuscation, visual models face severe challenges differentiating genuine minimalist login portals from unauthorized replicas.

Given the respective weaknesses of each isolated modality, security researchers have hypothesized that a **multimodal architecture**—combining lexical, structural, and visual signals—can achieve superior detection accuracy, reduce single-modality false alarms, and demonstrate defensive resilience against targeted evasion tactics.

---

## 3. Problem Statement

Despite widespread interest in multimodal architectures, contemporary anti-phishing research suffers from several critical methodological vulnerabilities:
- **Presumption of Multimodal Superiority:** Many studies presume that combining modalities inherently produces superior performance without evaluating whether the observed gains are statistically reliable or merely artifacts of small evaluation sample sizes.
- **Evaluation Leakage and Shared Domain Artifacts:** Random splitting of web datasets frequently allows samples sharing the exact same registered domain to appear in both training and evaluation partitions, granting models an artificial familiarity advantage that inflates reported accuracy.
- **Lack of Rigorous Post-Hoc Auditing:** Machine learning evaluations often omit probability calibration audits, detailed classification error breakdowns, and controlled perturbation tests, leading to overconfident deployment recommendations.
- **Disregard for Operational Economics:** Standard binary evaluation metrics (e.g., F1 at threshold 0.50) fail to account for asymmetric enterprise costs where false positives disrupt business workflows and false negatives cause catastrophic breach events.

This study addresses these fundamental challenges by subjecting a multimodal phishing detection framework to rigorous post-hoc auditing, formal hypothesis testing, transparent feature-schema verification, and offline risk-policy simulation.

---

## 4. Objectives and Research Questions

The primary objective of this project is to implement, evaluate, and critically audit an AI-driven multimodal phishing detection and response framework across URL, HTML, and visual modalities.

### Formal Research Questions:
- **RQ1 (Detection Efficacy):** Does fusing URL, HTML, and visual modalities demonstrate measurable predictive improvement over an optimized unimodal URL classifier on a held-out benchmark?
- **RQ2 (Statistical Reliability):** Is the observed performance difference between weighted late fusion and unimodal baselines statistically significant under paired bootstrap resampling and formal paired discordance tests?
- **RQ3 (Interpretability & Attribution):** How do feature-level and modality-level attributions distribute across modalities in early concatenation versus late fusion architectures?
- **RQ4 (Defensive Robustness & Sensitivity):** How vulnerable are unimodal and multimodal predictions to controlled URL, HTML, and visual perturbations?
- **RQ5 (Operational Risk Policy):** Can a validation-tuned, multi-tier offline response policy reduce expected enterprise losses relative to hard binary blocking?

---

## 5. Contributions

This research report delivers the following core scientific contributions:
1. **Unified Multimodal Benchmark Implementation:** We construct an aligned multimodal dataset of 1,853 complete triplets (URL string, HTML content, screenshot image) from the MMLLM benchmark, ensuring 100% sample-ID traceability and zero cross-partition leakage.
2. **Comparative Multimodal Architecture Evaluation:** We implement and compare five classifier families: majority-class dummy, unimodal URL XGBoost, unimodal HTML Random Forest, unimodal Classical Visual Random Forest, early feature concatenation (88 dimensions), and late decision fusion (weighted and unweighted).
3. **Defensible Statistical Audit:** We provide a transparent statistical reconciliation of test performance, demonstrating that while late fusion achieves an observed test F1 gain of $+0.03194$, the paired bootstrap 95% confidence interval `[-0.0257, +0.0944]` crosses zero and McNemar's exact test ($p=0.7266$) fails to reject the null hypothesis of equal error rates.
4. **Rigorous Feature Representation Auditing:** We identify and document a critical structural constraint in the MMLLM HTML modality: 17 of 25 features are constant across all approved splits, demonstrating that the HTML model functions primarily as a document length descriptor rather than a semantic DOM parser.
5. **Offline Response Policy Engine:** We simulate a three-outcome offline security policy (`ALLOW`, `WARN`, `SIMULATE_BLOCK`) that reduces illustrative enterprise losses by 55.6% without executing disruptive live network actions.
6. **Comprehensive Reproducibility Artifacts:** We establish an end-to-end audit trail, complete with SHA-256 artifact manifests, reproduction instructions, and a 255-test regression suite.

---

## 6. Related Work

Our investigation builds upon and intersects with three foundational bodies of literature in automated phishing detection:

### 1. Lexical and Structural URL Detection
Extensive research has demonstrated that lexical properties of Uniform Resource Locators—such as string length, token counts, character entropy, and domain hierarchy—contain discriminative signals for detecting malicious sites (e.g., Almakhamreh & Bozkir, 2026; Academic anti-phishing literature benchmarking URL and static HTML/DOM features). In our historical experiments on Dataset D1 (60,228 samples), URL XGBoost achieved an F1 of 0.8128 under random splits. However, when evaluated under domain-grouped splitting (0% domain overlap), performance dropped to 0.7778, establishing that lexical models are vulnerable to domain memorization artifacts.

### 2. Content and Visual Webpage Analysis
Content-based anti-phishing systems analyze webpage DOM trees, tag structures, and form actions. However, attackers increasingly bypass static parsers through cloaking or rendering evasion. Visual approaches capture rendered screenshots to identify visual mimicry. Recent work by Lee, Lim, Hooi, and Divakaran (eCrime 2024, *'Multimodal Large Language Models for Phishing Webpage Detection and Identification'*) introduced the MMLLM dataset, evaluating vision-language models on web captures. While deep multimodal LLMs offer expressive reasoning, their computational overhead hinders high-throughput inline inspection, motivating the study of efficient classical and ensemble alternatives.

### 3. Multimodal Decision Fusion
Recent security literature, such as the *CrossPhire* framework (Almakhamreh & Bozkir, Applied Sciences, 2026), explores combining URL, HTML, and visual evidence. Prior works frequently report substantial F1 improvements from multimodal fusion. However, these studies rarely subject their reported gains to paired bootstrap confidence interval estimation, McNemar discordance tests, or probability calibration audits—methodological gaps directly resolved by our study.

---

## 7. Dataset and Data Governance

The project inspected three primary research dataset archives stored in the workspace:

| Dataset Archive | Raw Size (Compressed) | Total Candidate Records | Modalities Present | Integrity & Accessibility Status | Primary Use in Study |
|---|---|---|---|---|---|
| `Multimodal_LLM_Phishing_Detection-main.zip` | 3.05 GB (3,270,517,935 B) | 1,855 captures | URL, HTML Brand Summary, Screenshots | **Verified Unencrypted (100% Complete)** | **Primary Benchmark** (Phases 2–9) |
| `Dataset(D1).zip` | 0.61 GB (650,730,282 B) | 60,252 records | URL, Static HTML Source | **Verified Unencrypted (URL/HTML only)** | Historical Baseline & Domain Audit (Phase 4) |
| `phish360.zip` | 4.95 GB (5,315,934,869 B) | 10,748 directories | URL, HTML, Screenshots | **Encrypted (AES-99)** | Archived / Excluded (Password protected) |

### Data Governance and Privacy Considerations:
- **Raw Immutability:** Raw archive files were treated as read-only cryptographic sources. All processing was output to dedicated `data/splits/` and `data/processed/` directories.
- **Confidentiality & Credential Safety:** No live credentials, authentication tokens, API secrets, or PII were collected or stored. Static HTML and screenshots were inspected offline in local environments.

---

## 8. Dataset Validation and Splitting

In Phase 2, the candidate MMLLM dataset was subjected to strict data validation:
1. **Deduplication:** A single URL (`https://disqus.com/`) existed in both benign and phishing source folders with conflicting labels. In accordance with defensive audit protocol, conflicting records were pruned, reducing the candidate corpus from 1,855 to **1,853 verified samples** (1,565 legitimate, 288 phishing).
2. **Stratified Splitting:** The 1,853 samples were partitioned into **Train (70%)**, **Validation (15%)**, and **Test (15%)** splits using a stratified random split (random seed 42) to preserve class prevalence across all splits (~15.5% phishing):

| Partition | Total Samples | Legitimate ($y=0$) | Phishing ($y=1$) | Phishing Prevalence | Partition Role in Methodology |
|---|---|---|---|---|---|
| **Train** | 1,297 | 1,095 | 202 | 15.57% | Feature scaling, preprocessor fitting, model training |
| **Validation** | 278 | 235 | 43 | 15.47% | Operating threshold selection, fusion weight search, policy cost tuning |
| **Test** | 278 | 235 | 43 | 15.47% | **Strictly held-out frozen evaluation** (evaluated once) |
| **Total** | **1,853** | **1,565** | **288** | **15.54%** | Full aligned benchmark corpus |

3. **Disjointness & Alignment:** Split manifests store SHA-256 hashes of sample IDs. Zero sample IDs overlap between train, validation, and test partitions.

---

## 9. Feature Engineering

Phase 3 engineered 88 tabular features across the three modalities:

### A. URL Lexical & Structural Modality (30 Features)
- **Length Descriptors:** `url_length`, `hostname_length`, `path_length`, `query_length`, `registered_domain_len`.
- **Character Distribution & Ratios:** `digit_ratio`, `alpha_ratio`, `special_ratio`, `vowel_ratio`.
- **Structural Counts:** `n_dots`, `n_hyphens`, `n_subdomains`, `n_slashes`, `n_path_segments`, `n_query_params`.
- **Entropy & Heuristics:** Shannon character entropy (`url_entropy`, `hostname_entropy`), `is_ip_address`, `is_punycode`, `suspicious_token_count`.

### B. HTML-Summary Modality (25 Features & Critical Audit Finding)
- **Engineered Features:** `html_length`, `visible_text_length`, `n_text_tokens`, `n_buttons`, `n_scripts`, `n_external_resources`, `n_anchors`, `n_submit_buttons`, `n_forms`, `n_inputs`, `n_password_fields`, `n_hidden`, `has_empty_title`, etc.
- **Audited Limitation:** Phase 7 and Phase 8 audits revealed that **17 of 25 HTML features are constant across all approved splits** (e.g., `n_forms=0`, `n_inputs=0`, `n_password_fields=0`, `n_hidden=0`). This occurred because the MMLLM HTML artifacts were extracted from pre-rendered text summaries rather than raw DOM trees. Only 8 features vary in training, and only **4 features vary in the held-out test split** (`html_length`, `visible_text_length`, `n_text_tokens`, `n_buttons`).
- **Scientific Boundary:** The HTML model functions as a document length and text mass descriptor, not a raw-DOM structural analyzer.

### C. Visual Screenshot Modality (33 Classical Descriptors)
- **Canvas Dimensions:** `width`, `height`, `aspect_ratio`, `total_pixels`, `log_height`.
- **Luminance & Contrast:** Mean grayscale luminance, standard deviation, RMS contrast.
- **Edge Texture:** Canny edge density (`edge_density`), Sobel gradient intensity (`mean_edge_intensity`, `std_edge_intensity`).
- **Color Histograms:** Normalized 8-bin RGB histograms (`hist_r_0`..`7`, `hist_g_0`..`7`, `hist_b_0`..`7`).
- **Scientific Boundary:** Features capture classical geometric and color statistics; they do not utilize pretrained deep visual embeddings (e.g., CLIP), OCR, or semantic brand logo recognizers.

---

## 10. Model Architectures and Training Methodology

To prevent data leakage, all preprocessing pipelines (imputation, `RobustScaler`) were fitted strictly on the training partition and applied identically to validation and test partitions.

### Evaluated Classifiers:
1. **Dummy Majority Baseline:** Constant prediction predicting the majority class (legitimate), establishing the operational baseline for precision, recall, and ROC-AUC.
2. **URL XGBoost:** Gradient boosted decision trees (`n_estimators=200`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`).
3. **HTML Random Forest:** Ensemble of decision trees (`n_estimators=200`, `max_depth=10`, `min_samples_leaf=2`).
4. **Visual Random Forest:** Ensemble of decision trees (`n_estimators=200`, `max_depth=10`, `min_samples_leaf=2`).
5. **Early Fusion Random Forest:** Single Random Forest trained on the 88 concatenated features.
6. **Unweighted Late Fusion:** Equal-weighted average of unimodal probabilities ($P_{late} = rac{1}{3} P_{url} + rac{1}{3} P_{html} + rac{1}{3} P_{vis}$).
7. **Weighted Late Fusion:** Convex linear combination of unimodal probabilities ($P_{late} = w_{url} P_{url} + w_{html} P_{html} + w_{vis} P_{vis}$). Weights were tuned strictly on validation data via grid search ($w_{url}=0.45, w_{html}=0.25, w_{vis}=0.30$).

---

## 11. Evaluation Methodology and Metric Definitions

All classifiers were evaluated on the held-out test split ($N=278$). In accordance with experimental rigor, **decision thresholds were tuned strictly on the validation split** to maximize validation F1-score and frozen prior to test evaluation.

### Metric Definitions (Class 1 = Phishing, Class 0 = Legitimate):
- **Accuracy:** $(TP + TN) / (TP + TN + FP + FN)$
- **Precision:** $TP / (TP + FP)$
- **Recall (Detection Rate):** $TP / (TP + FN)$
- **F1-Score:** $2 \cdot (	ext{Precision} \cdot 	ext{Recall}) / (	ext{Precision} + 	ext{Recall})$
- **ROC-AUC:** Area under the Receiver Operating Characteristic curve computed over continuous prediction probabilities.
- **PR-AUC (Average Precision):** Area under the Precision-Recall curve computed via `sklearn.metrics.average_precision_score` (step-function weighted precision), baseline equals phishing prevalence ($43/278 = 0.1547$).

---

## 12. Primary Experimental Results: Unimodal and Multimodal Models

The table below presents the verified test-set performance across all evaluated models on the held-out MMLLM test split ($N=278$):

| Model Architecture | Threshold ($T^*$) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Majority-class Dummy** | 0.50 | 84.53% | 0.00% | 0.00% | **0.0000** | 0.5000 | 0.1547 | 235 | 0 | 43 | 0 |
| **URL XGBoost** | 0.55 | 89.93% | 69.23% | 62.79% | **0.6585** | 0.8868 | 0.7357 | 223 | 12 | 16 | 27 |
| **HTML Random Forest** | 0.37 | 67.63% | 25.26% | 55.81% | **0.3478** | 0.7027 | 0.3409 | 164 | 71 | 19 | 24 |
| **Visual Random Forest** | 0.40 | 70.86% | 22.06% | 34.88% | **0.2703** | 0.6280 | 0.2199 | 182 | 53 | 28 | 15 |
| **Early Fusion Random Forest** | 0.46 | 88.85% | 68.75% | 51.16% | **0.5867** | 0.8759 | 0.7051 | 225 | 10 | 21 | 22 |
| **Weighted Late Fusion** | 0.39 | **90.65%** | **70.73%** | **67.44%** | **0.6905** | 0.8832 | 0.7192 | 223 | 12 | 14 | 29 |
| **Unweighted Late Fusion** | 0.39 | 85.61% | 53.06% | 60.47% | **0.5652** | 0.8729 | 0.6825 | 212 | 23 | 17 | 26 |

![ROC & PR Curves](figures/fusion_test_roc_curves.png)

### Key Findings from Baseline & Fusion Evaluation:
1. **Unimodal URL Dominance:** The unimodal URL XGBoost model is the strongest individual modality by a substantial margin (F1=0.6585, ROC-AUC=0.8868, PR-AUC=0.7357). HTML (F1=0.3478) and Visual (F1=0.2703) models suffer from high false alarm rates (71 and 53 false positives, respectively).
2. **Early Fusion Degradation:** Early feature concatenation underperforms the URL unimodal baseline across all metrics (F1 0.5867 vs. 0.6585, Recall 51.16% vs. 62.79%). Concatenating 58 noisy/constant HTML and visual features with 30 URL features dilutes the tree split selection.
3. **Weighted Late Fusion Point-Estimate Gains:** Weighted late fusion achieves the highest observed Accuracy (90.65%), Precision (70.73%), Recall (67.44%), and F1-score (0.6905). It detects 2 additional phishing attacks (TP=29 vs. 27) with identical false positive counts (FP=12) at its selected threshold.
4. **Trade-Offs in Ranking Metrics:** While weighted late fusion achieves higher point-estimate F1 at $T^*=0.39$, its overall ROC-AUC (0.8832) and PR-AUC (0.7192) are marginally lower than the unimodal URL model (ROC-AUC 0.8868, PR-AUC 0.7357). This demonstrates that multimodal fusion improves operating-point thresholding rather than global score separation.

---

## 13. Statistical Audit and Hypothesis Testing

To determine whether the observed F1 gain of $+0.03194$ represents a statistically significant breakthrough or random sampling variance, we conducted paired bootstrap resampling and formal paired correctness testing:

### A. Paired Bootstrap Resampling ($B=1000$ iterations, seed=42)
- **Observed Test-Set F1 Difference:**
  $$\Delta F_{1,\text{observed}} = F_{1,\text{late}} - F_{1,\text{url}} = 0.690476 - 0.658537 = \mathbf{+0.03194} \quad (+3.19\%)$$
- **Mean Paired-Bootstrap Difference:** $\mathbb{E}[\Delta F_1^*] = \mathbf{+0.0300}$ (Median: $+0.0290$).
- **Reported 95% Percentile Bootstrap Interval:** `[-0.0257, +0.0944]`.
- **Descriptive Bootstrap Tail Proportions:**
  - `bootstrap_tail_proportion_le_zero`: **`0.169`** (fraction of bootstrap replicates where $\Delta F_1^* \le 0$).
  - `doubled_bootstrap_tail_proportion`: **`0.338`** ($2 \times 0.169$).
- **Statistical Clarification:** In ordinary paired bootstrap resampling, replicates are drawn with replacement from the observed sample distribution $\hat{F}_n$ (centered at $\hat{\theta}=+0.03194$), not a null-hypothesis distribution. The values 0.169 and 0.338 represent descriptive tail proportions under empirical data resampling, NOT inferential frequentist p-values under an explicitly centered null hypothesis $H_0: \Delta F_1 = 0$. Because the 95% confidence interval crosses zero ($-0.0257 \le 0 \le +0.0944$), the observed F1 improvement is **statistically inconclusive** at $\alpha = 0.05$.

### B. Formal Paired Hypothesis Testing (McNemar's Test & Exact Binomial)
McNemar's test assesses marginal error-rate symmetry on the paired binary predictions of URL XGBoost and Weighted Late Fusion across the $N=278$ test instances:

| Paired Correctness Outcome | Sample Count | Operational Interpretation |
|---|---:|---|
| **Both models correct** | 247 | Concordant correct predictions (88.8% of test set) |
| **Both models incorrect** | 23 | Concordant incorrect predictions (8.3% of test set) |
| **URL correct, Late Fusion incorrect ($b$)** | 3 | Errors introduced by multimodal fusion |
| **URL incorrect, Late Fusion correct ($c$)** | 5 | Errors rescued by multimodal fusion |
| **Total Discordant Pairs ($b + c$)** | 8 | Pairs where models disagree on correct classification |

- **Continuity-Corrected McNemar Statistic:** $\chi^2 = \frac{(|b - c| - 1)^2}{b + c} = \frac{(|3 - 5| - 1)^2}{8} = \mathbf{0.1250}, \quad p = \mathbf{0.7237}$ (df=1).
- **Exact Binomial Test (Two-Sided):** For $b+c=8$, the exact two-sided binomial test under $H_0: p=0.5$ yields $p = \mathbf{0.7266}$.
- **Test Interpretation:** McNemar's test assesses marginal symmetry in paired 0/1 correctness outcomes, effectively testing a difference in marginal accuracy. It does not directly test F1 or ROC-AUC. Under both asymptotic and exact tests, the discordance between models fails to reach statistical significance ($p \approx 0.72$).

> [!IMPORTANT]
> **Authoritative Statistical Conclusion:**
> *The observed F1 score of weighted late fusion is higher than that of URL-only detection on this test set. However, the paired-bootstrap confidence interval includes zero, and the reported McNemar tests do not identify a statistically significant difference in marginal accuracy. These results do not establish statistically reliable superiority of the multimodal model.*

---

## 14. Explainability and SHAP Feature Attribution Analysis

Phase 7 implemented model-agnostic and TreeSHAP explainability across all unimodal and fusion pipelines:

### A. Attribution Mathematical Verification
Using training reference backgrounds ($N=100$), SHAP values were verified to achieve exact mathematical probability reconstruction across all 278 test samples:
- **URL XGBoost:** Maximum reconstruction error = `1.23e-07` (< 1e-4).
- **HTML Random Forest:** Maximum reconstruction error = `4.44e-15` (< 1e-4).
- **Visual Random Forest:** Maximum reconstruction error = `4.84e-15` (< 1e-4).
- **Early Fusion XGBoost:** Maximum reconstruction error = `1.06e-07` (< 1e-4).
- **Weighted Late Fusion:** Level A exact linear score decomposition ($C_i = w_i P_i$, $\sum C_i = P_{late}$) achieves exact identity ($< 10^{-15}$).

### B. Global Feature Importance Drivers:
- **URL Modality:** Driven by `hostname_length` (mean |SHAP| 0.1188), `n_subdomains` (0.0841), `suspicious_token_count` (0.0550), and `url_length` (0.0374).
- **HTML Modality:** Dominated by document mass (`html_length` 0.0686, `n_text_tokens` 0.0663, `visible_text_length` 0.0591). Features such as `n_anchors` and `n_submit_buttons` have zero split importance.
- **Visual Modality:** Governed by canvas geometry and edge texture (`log_height` 0.0537, `total_pixels` 0.0466, `aspect_ratio` 0.0363, `edge_density` 0.0291).
- **Early Fusion Modality Breakdown:** In early concatenation, feature attribution is partitioned as: **URL: 52.7%**, **Visual: 34.8%**, **HTML: 12.5%**, confirming that early fusion is overwhelmingly dominated by URL signals.

---

## 15. Risk Scoring and Offline Response-Policy Simulation

Phase 8 implemented a risk-scoring engine and offline incident response policy simulator built upon the frozen weighted late-fusion model:

### A. Risk Score Definition and Probability Calibration
The primary risk index is defined as:
$$\text{risk\_score} = 100 \times P_{fused\_phishing} \in [0.0, 100.0]$$
- **Calibration Finding:** Brier score is `0.0946` (vs naive baseline `0.1308`), log loss is `0.3399` (vs baseline `0.4307`), and Expected Calibration Error (ECE) is `15.01%` on test.
- **Operational Interpretation:** The risk score represents an uncalibrated, model-derived suspicion index under the engineered multimodal distributions, not an empirical frequentist probability of real-world compromise.

### B. Primary Three-Outcome Response Policy Evaluation
The primary policy thresholds were tuned strictly on validation data ($T_{warn} = 0.1765, T_{block} = 0.6097, T_{ref} = 0.3900$) and evaluated offline on the 278 test instances:

| Policy Action / Outcome | Fused Score Interval | Total Decisions | Legitimate ($y=0$) | Phishing ($y=1$) | Class Routing Share | Operational Meaning (Simulated) |
|---|---|---:|---:|---:|---:|---|
| `ALLOW` | $[0.0, 0.1765)$ | 96 | 94 | 2 | 40.0% of legit, 4.7% of phish | Cleared with zero user friction |
| `WARN` | $[0.1765, 0.6097)$ | 168 | 139 | 29 | 59.1% of legit, 67.4% of phish | Step-up warning banner / isolation |
| `SIMULATE_BLOCK` | $[0.6097, 1.0]$ | 14 | 2 | 12 | 0.9% of legit, 27.9% of phish | High-confidence automated blocking |
| `REVIEW_REQUIRED` | Incomplete / Invalid Data | 0 | 0 | 0 | 0.0% of total | Quarantine for missing modality feeds |

### Operational Consequences:
- **Simulated Loss Reduction:** Under an illustrative asymmetric cost matrix (False Negative=100, False Block=50, Warning Friction=1), the three-tier policy incurs **754.5 loss units**, compared to **1700.0 units** under binary blocking ($T^*=0.39$) and **4300.0 units** under the majority-class rule—a **55.6% reduction in operational cost**.
- **High Block Precision:** Automated blocking achieves **85.7% precision** (12 phishing vs. 2 false blocks).
- **Alternative 4-Tier Policy:** Evaluated separately (`ALLOW`=92, `ISOLATE_MFA`=145, `SOC_ESCALATE`=27, `AUTOMATED_BLOCK`=14). Both policies represent offline simulations; no real websites were blocked.

---

## 16. Error Analysis, Robustness, and Distribution Sensitivity

Phase 9 conducted a comprehensive post-hoc audit of model errors and robustness to controlled input perturbations:

### A. Category A: Persistent Shared Phishing Errors
Exactly **4 of 43 phishing attacks (9.3%)** evaded detection across URL, HTML, visual, and fusion models ($P < T^*$ across all):
- `mmllm_721a476d02...` ($P_{url}=0.067, P_{html}=0.307, P_{vis}=0.254, P_{late}=0.183$) $\to$ `WARN`
- `mmllm_01ec95975f...` ($P_{url}=0.208, P_{html}=0.273, P_{vis}=0.094, P_{late}=0.190$) $\to$ `WARN`
- `mmllm_0dff9d1d5d...` ($P_{url}=0.195, P_{html}=0.203, P_{vis}=0.107, P_{late}=0.171$) $\to$ `ALLOW` (Unmitigated leakage)
- `mmllm_6ecf057eab...` ($P_{url}=0.053, P_{html}=0.274, P_{vis}=0.062, P_{late}=0.111$) $\to$ `ALLOW` (Unmitigated leakage)
- *Root Cause:* These attacks leverage short, benign-looking URLs, sparse text dumps, and minimalistic white login layouts that lack distinctive phishing signals.

### B. Category B: Cross-Modal Disagreements
- **Phishing Rescued by Fusion:** Exactly **2 attacks** missed by URL XGBoost were caught by late fusion due to strong HTML/visual evidence.
- **False Positive Dynamics:** Fusion introduced **3 new false positives** on legitimate samples while correcting **3 false positives** flagged by individual modalities.
- **High Modal Conflict:** Exactly 90 of 278 samples (32.4%) exhibit high modal conflict ($|P_{max} - P_{min}| > 0.40$), indicating frequent divergence between lexical and content signals.

### C. Controlled Robustness Perturbations

| Perturbation Test | Transformation Category | Eligible Samples | Mean $|\Delta P_{url}|$ | Max $|\Delta P_{url}|$ | URL Flips (%) | Late Flips (%) | Operational Impact |
|---|---|---:|---:|---:|---:|---:|---|
| `hostname_case_upper` | Strictly Label-Preserving | 278 | 0.0000 | 0.0000 | 0.0% | 0.0% | Perfect invariance (RFC 1035 / RFC 3986) |
| `scheme_case_upper` | Strictly Label-Preserving | 278 | 0.0000 | 0.0000 | 0.0% | 0.0% | Perfect invariance (RFC 3986) |
| `query_param_reorder` | Strictly Label-Preserving | 13 | 0.0035 | 0.0450 | 0.0% | 0.0% | High stability to query order |
| `add_tracking_param` | Augmentation Stress Test | 278 | 0.1308 | 0.9502 | 8.6% (24) | 9.0% (25) | Moderate sensitivity to tracking parameters |
| `path_percent_encoding` | Adversarial Stress Test | 83 | 0.1420 | 0.8752 | 13.3% (11) | 18.1% (15) | Substantial sensitivity to encoded unreserved characters |

### D. Modality Ablation Experiments (Weights Renormalized, Threshold Frozen at 0.39)
- **Missing URL (HTML + Visual):** $F_1 = 0.3167$, Accuracy = 70.50%, ROC-AUC = 0.6775.
- **Missing HTML (URL + Visual):** $F_1 = 0.6829$, Accuracy = 90.65%, ROC-AUC = 0.8705.
- **Missing Visual (URL + HTML):** $F_1 = 0.6517$, Accuracy = 88.85%, ROC-AUC = 0.8971.
- *Finding:* The URL modality is the foundational backbone of the system; omitting URL leads to a 54% collapse in F1, whereas omitting HTML or Visual causes only minor degradation.

### E. Domain Generalization Scope Boundary
- **Benchmark Reality:** In the MMLLM test split, **96.04% of samples (267 of 278)** originate from registered domains unseen during training (only 11 samples share a domain).
- **Boundary on Claims:** While this confirms that lexical and visual features generalize beyond domain memorization within the curated MMLLM benchmark, it does **not** prove universal out-of-distribution robustness against zero-day phishing kits or uncurated web ecosystems.

---

## 17. Discussion

### Does Multimodal Fusion Add Value Beyond URL-Only Detection?
Our findings provide a nuanced answer to this central research question:
1. **Operating-Point Utility:** Weighted late fusion offers practical security benefits at specific operating thresholds. By incorporating HTML and visual probabilities, late fusion rescues 2 phishing attacks missed by URL alone, reduces unmitigated phishing leakage from 16 to 14, and provides a multi-signal foundation for confidence scoring and explainable reason codes.
2. **Statistical Inconclusiveness:** When evaluated against rigorous statistical standards, the observed F1 gain of $+0.03194$ is not statistically significant. The paired-bootstrap confidence interval crosses zero (`[-0.0257, 0.0944]`), and McNemar's paired discordance test yields $p=0.7266$. Furthermore, the URL baseline achieves superior global ranking metrics (ROC-AUC 0.8868 vs 0.8832, PR-AUC 0.7357 vs 0.7192).
3. **Operational Cost vs. Benefit:** In a resource-constrained enterprise deployment, an optimized URL classifier delivers ~90% accuracy with sub-millisecond latency and zero DOM-rendering overhead. Multimodal pipelines require heavy asset fetching, headless browser rendering, and multi-model coordination, which may not be justified by the marginal, statistically inconclusive accuracy gains on benchmark data.

---

## 18. Threats to Validity

1. **Internal Validity:** Potential threats include feature extraction bugs, threshold selection leakage, and class alignment errors. We mitigated these threats by selecting all thresholds strictly on validation data, freezing all model parameters prior to test evaluation, verifying probability reconstruction (< 1e-4) in Phase 7, and executing 255 automated unit tests.
2. **External Validity:** The MMLLM dataset comprises 1,853 curated captures. While it provides complete multimodal triplets, its distribution may not fully reflect the dynamic, adversarial, and ephemeral nature of wild phishing campaigns.
3. **Construct Validity:** Offline simulated response policies evaluate theoretical loss reductions under static cost weights. Real-world security operations involve human SOC triage, user fatigue, and complex business friction not captured by synthetic unit costs.

---

## 19. Ethical and Security Considerations

- **Dual-Use Considerations:** The perturbation and sensitivity findings documented in Phase 9 could theoretically be leveraged by adversaries to craft evasion strategies (e.g., appending tracking parameters or percent-encoding paths). However, responsibly documenting these failure modes is essential for defenders to harden feature extractors and deploy normalization safeguards.
- **Defensive Containment:** No live web scrapers, automated blocking proxies, or external DNS sinks were implemented. All experiments were conducted strictly offline on archived datasets to ensure zero interference with external network assets.

---

## 20. Limitations

1. **Finite Test Sample Size:** The MMLLM test partition contains exactly 43 positive phishing cases ($N=278$ total). This small positive sample size limits statistical power and results in wide confidence intervals for subgroup evaluations.
2. **HTML Representation Constraints:** As confirmed by our audit, 17 of 25 HTML features exhibit zero variance across all splits due to pre-rendered text summary extraction. The HTML model lacks raw-DOM structural tags such as `<form>`, `<input>`, and `<iframe>`.
3. **Classical Visual Descriptors:** Visual features represent classical color, texture, and edge statistics rather than semantic deep embeddings, OCR, or brand-logo recognizers.
4. **Synthetic Stress Limits:** Perturbation evaluations test sensitivity to controlled variations, but do not guarantee defense against human-engineered adversarial attacks in the wild.

---

## 21. Conclusion and Future Work

This study completed an exhaustive, reproducible research evaluation of an AI-driven multimodal phishing detection and response framework. By unifying URL, HTML, and visual evidence, the system achieved a test-set accuracy of 90.65% and an F1-score of 0.6905 under validation-optimized late fusion.

Crucially, our statistical audit demonstrates that extra architectural complexity must not be assumed to yield superior detection: the observed F1 improvement of $+0.03194$ over URL-only detection is statistically inconclusive under paired bootstrap resampling and McNemar testing. Rather than broad superiority, multimodal fusion offers valuable operational flexibility for tiered incident response, step-up authentication, and multi-signal explainability.

### Directions for Future Work:
1. Evaluating raw-DOM semantic parsers and transformer-based HTML representations to overcome text-summary limitations.
2. Integrating fine-tuned vision-language models (e.g., CLIP, multimodal LLMs) with OCR and brand-logo matching.
3. Benchmarking on dynamic, zero-day threat feeds with large-scale longitudinal tracking.

---

## 22. Reproducibility Guide

### Environment Setup:
```powershell
# Activate project virtual environment
.\venv\Scripts\Activate.ps1

# Verify dependencies and environment
python scripts\verify_environment.py
```

### Sequential Reproduction Commands:
```powershell
# Phase 2: Ingestion & Splitting
python scripts\run_phase2_ingestion.py

# Phase 3: Feature Extraction
python scripts\run_phase3_feature_extraction.py

# Phase 4: URL Baseline Models
python scripts\run_phase4_url_models.py

# Phase 5A: HTML Baseline Models
python scripts\run_phase5a_html_models.py

# Phase 5B: Visual Baseline Models
python scripts\run_phase5b_visual_models.py

# Phase 6: Multimodal Fusion
python scripts\run_phase6_multimodal_fusion.py

# Phase 7: Explainable AI & SHAP
python scripts\run_phase7_explainability.py

# Phase 8: Risk Scoring & Response Policy
python scripts\run_phase8_risk_policy.py
python scripts\run_phase8_response_simulation.py

# Phase 9: Error Analysis & Robustness
python scripts\run_phase9_error_robustness.py
```

### Automated Regression Testing:
```powershell
pytest tests\ -v
```

---

## 23. References

1. **Lee, J., Lim, K., Hooi, B., & Divakaran, D. (2024).** *Multimodal Large Language Models for Phishing Webpage Detection and Identification.* Proceedings of the IEEE European Symposium on Security and Privacy Workshops (eCrime 2024). Association: `Multimodal_LLM_Phishing_Detection-main.zip`.
2. **Almakhamreh, M., & Bozkir, A. S. (2026).** *CrossPhire: Benefiting Multimodality for Robust Phishing Web Page Identification.* Applied Sciences, 16(4), 1820. Association: `CrossPhire Benefiting Multimodality for Robust Phishing Web.pdf`, `phish360.zip`.
3. **Academic Anti-Phishing Literature (2023).** *An Effective Detection Approach for Phishing Websites Using Machine Learning on URL and HTML Features.* Association: `An effective detection approach.pdf`, `Dataset(D1).zip`.
4. **Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions.* Advances in Neural Information Processing Systems (NeurIPS 2017), 30, 4765–4774.
5. **Chen, T., & Guestrin, C. (2016).** *XGBoost: A Scalable Tree Boosting System.* Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2016), 785–794.
6. **Breiman, L. (2001).** *Random Forests.* Machine Learning, 45(1), 5–32.
7. **McNemar, Q. (1947).** *Note on the sampling error of the difference between correlated proportions or percentages.* Psychometrika, 12(2), 153–157.
8. **Efron, B., & Tibshirani, R. J. (1993).** *An Introduction to the Bootstrap.* Chapman and Hall/CRC, New York.
9. **Berners-Lee, T., Fielding, R., & Masinter, L. (2005).** *Uniform Resource Identifier (URI): Generic Syntax.* Internet Engineering Task Force (IETF), RFC 3986.
