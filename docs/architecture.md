# Research Architecture Specification

**Project Title:** AI-Driven Multimodal Phishing Detection and Response System  
**Academic Context:** University Final-Semester Information Security Research Project  
**Author:** Information Security Research Group  
**Repository Version:** 0.1.0  

---

## 1. Executive Summary & Research Hypothesis

Phishing remains one of the primary attack vectors in modern cybersecurity. Traditional automated countermeasures typically rely on single-modality signals—either analyzing the Uniform Resource Locator (URL) string, inspecting static HTML/DOM properties, or evaluating visual webpage appearance. However, adversaries routinely circumvent single-modality defenses through tactics such as:
- URL shorteners, typosquatting, and zero-day subdomains (bypassing static URL heuristics).
- Heavily obfuscated scripts, dynamic DOM injection, or external iframe cloaking (bypassing static HTML/DOM parsers).
- Visual mimicry of legitimate brands using canvas rendering or CSS tricks without matching text (deceiving visual inspection).

### Central Research Hypothesis
> **Empirical Hypothesis:** Combining information signals across three orthogonal modalities—(1) URL lexical/structural characteristics, (2) HTML/DOM content structures, and (3) Webpage visual screenshots—yields statistically significant improvements in classification accuracy, ROC-AUC, and robustness against single-modality evasion tactics compared to any isolated unimodal classifier.

Crucially, in accordance with scientific rigor, this project **does not presume** multimodal superiority. All claims must be substantiated strictly through empirical measurement against unimodal baselines under standardized evaluation splits.

---

## 2. System Architecture Diagram

```mermaid
flowchart TD
    subgraph Input["Webpage Input Artifacts"]
        U["URL String"]
        H["Static HTML File"]
        S["Screenshot Image"]
    end

    subgraph Modality1["Modality 1: URL Analysis"]
        U --> FE_U["URL Feature Extractor<br/>(Lexical, Structural, Entropy)"]
        FE_U --> CLF_U["URL Classifier<br/>(XGBoost / LightGBM)"]
        CLF_U --> P_U["URL Phishing Probability: P(Y|URL)"]
    end

    subgraph Modality2["Modality 2: HTML/DOM Analysis"]
        H --> FE_H["DOM & Content Extractor<br/>(Tag Counts, External Ratios, Forms)"]
        FE_H --> CLF_H["HTML Classifier<br/>(XGBoost / Random Forest)"]
        CLF_H --> P_H["HTML Phishing Probability: P(Y|HTML)"]
    end

    subgraph Modality3["Modality 3: Visual Analysis"]
        S --> FE_V["Vision Preprocessor & Backbone<br/>(ResNet18 / Visual Layout)"]
        FE_V --> CLF_V["Visual Classifier / Linear Head"]
        CLF_V --> P_V["Visual Phishing Probability: P(Y|Vision)"]
    end

    subgraph FusionEngine["Multimodal Fusion Engine"]
        P_U & P_H & P_V --> LF_Meta["Late Fusion Meta-Classifier<br/>(Trained on Leakage-Safe OOF CV)"]
        FE_U & FE_H & FE_V -. Early Fusion Concat .-> EF_CLF["Early Fusion Baseline"]
    end

    subgraph Decision["Explainability & Defensive Tiers"]
        LF_Meta --> P_Final["Calibrated Phishing Score"]
        P_Final --> XAI["SHAP Attribution & Explanations"]
        P_Final --> Tier["Decision Policy Engine"]
        Tier -->|Score < 0.25| Allow["Safe (Allow)"]
        Tier -->|0.25 <= Score < 0.70| Flag["Suspicious (Quarantine / Alert)"]
        Tier -->|Score >= 0.70| Block["Phishing (Block Access)"]
    end
```

---

## 3. Modality Specifications

### Modality 1: URL Lexical and Structural Characteristics
- **Input:** Raw URL string.
- **Feature Space:**
  - *Lexical Features:* Total length, domain length, path length, query length, number of dots, hyphens, underscores, slashes, `@` symbols, `%` encoding ratios.
  - *Structural Features:* Subdomain depth, IP address format detection, presence of port numbers, TLD validity.
  - *Statistical & Entropy:* Shannon entropy of URL string, character distribution ratios.
  - *Security Heuristics:* Presence of sensitive authentication keywords (e.g., `login`, `verify`, `banking`, `secure`, `update`).
- **Baseline Models:** Logistic Regression, Random Forest, XGBoost.

### Modality 2: HTML/DOM Structure and Content
- **Input:** Static HTML source file (offline parsing with BeautifulSoup / lxml; no JavaScript execution).
- **Feature Space:**
  - *Tag & Hierarchy Statistics:* Total element counts, ratio of `<script>`, `<iframe>`, `<embed>`, `<form>` tags.
  - *Hyperlink Behavior:* Ratio of external links vs. internal links in `<a>` and `<form action="...">`, null/hash anchors (`href="#"`).
  - *Obfuscation Markers:* Presence of hidden `<div>` containers, excessive inline styling, suspicious obfuscated strings.
  - *Text Content Statistics:* Word count, title-to-body consistency, sensitive keyword frequency.
- **Baseline Models:** Random Forest, XGBoost.

### Modality 3: Visual & Screenshot Characteristics
- **Input:** Webpage rendering screenshot (RGB image, standard 224x224 or multi-scale).
- **Feature Space:**
  - *Deep Visual Features:* Feature representations extracted from a pretrained convolutional backbone (e.g., ResNet18) fine-tuned on training splits.
  - *Statistical Visual Cues:* Color histograms, visual layout density, structural entropy.
- **Baseline Models:** Linear classification head over frozen/fine-tuned embeddings.

---

## 4. Multimodal Fusion Methodologies

To investigate whether combining modalities yields advantages, the repository implements two primary fusion paradigms:

### 4.1 Early Fusion (Feature Concatenation)
- Extracted feature vectors from URL ($f_u$), HTML ($f_h$), and Visual embeddings ($f_v$) are standardized and concatenated into a unified vector:
  $$\mathbf{z} = [f_u \,\|\, f_h \,\|\, f_v]$$
- A single comprehensive classifier (e.g., XGBoost) is trained directly on $\mathbf{z}$.
- *Advantages:* Allows the model to learn cross-modal interaction terms directly.
- *Risks:* High dimensionality, vulnerability to missing modality artifacts during inference.

### 4.2 Late Fusion (Decision-Level Stacking)
- Unimodal models output calibrated probability estimates: $\hat{p}_u, \hat{p}_h, \hat{p}_v$.
- A meta-classifier (e.g., regularized Logistic Regression or shallow gradient booster) learns the optimal fusion mapping:
  $$\hat{y}_{fusion} = g(\hat{p}_u, \hat{p}_h, \hat{p}_v)$$
- **Strict Data Leakage Prevention Protocol:**
  To prevent optimistic bias and training leakage, meta-classifier training inputs must **never** be generated from in-sample predictions. The system enforces $K$-fold Out-Of-Fold (OOF) cross-validation on the training set:
  1. Training set $\mathcal{D}_{train}$ is partitioned into $K$ disjoint folds.
  2. For fold $k \in \{1, \dots, K\}$, unimodal models are trained on all other folds and evaluated on fold $k$.
  3. The aggregated out-of-fold predictions form the training set for the meta-classifier.
  4. Only after meta-classifier training are unimodal models refit on the full $\mathcal{D}_{train}$.

---

## 5. Decision Thresholds and Defensive Tiers

Rather than relying purely on an arbitrary 0.5 binary threshold, the system defines risk tiers aligned with operational information security response policies:

| Risk Tier | Score Range | Operational Response | Security Objective |
| :--- | :--- | :--- | :--- |
| **Tier 1: Safe** | $[0.00, 0.25)$ | Direct access permitted | Minimize user friction; ensure low False Positive Rate (FPR). |
| **Tier 2: Suspicious** | $[0.25, 0.70)$ | Warning banner, sandboxed proxy, step-up MFA | Quarantine ambiguous samples; trigger human triage. |
| **Tier 3: Phishing** | $[0.70, 1.00]$ | Immediate access block; domain blacklisting alert | Block active threats with high confidence. |

---

## 6. Explainability Architecture (XAI)

For cybersecurity practitioners and incident responders, black-box predictions are inadequate. The system integrates SHAP (SHapley Additive exPlanations):
- Computes game-theoretic marginal feature attributions for unimodal and fusion decisions.
- Outputs top-$k$ risk drivers (e.g., *"+34% risk driven by external form action targeting third-party domain"*, *"+22% risk driven by zero-day high-entropy subdomain"*).
- Produces waterfall and summary plots for reproducible scientific reporting.

---

## 7. Defensive Robustness Evaluation Suite

To assess model resilience against active adversarial evasion, the framework tests models against controlled offline perturbations:
1. **URL Perturbations:** Subdomain prepending, typosquatting, path padding.
2. **HTML Perturbations:** Benign text injection, zero-font cloaking, external resource relinking.
3. **Visual Perturbations:** Image compression artifacts, Gaussian noise, slight aspect ratio shifts.
Performance degradation is explicitly measured and documented.
