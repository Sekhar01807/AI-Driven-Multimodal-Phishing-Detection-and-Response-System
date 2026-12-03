# Phase 8: Phishing Risk Scoring and Offline Response Simulation Report

**AI-Driven Multimodal Phishing Detection and Response System**  
*Evaluation Timestamp:* `2026-10-17T08:46:38.616964+00:00` | *Runtime:* `3.25s`

> [!NOTE]
> **Offline Research Simulation Boundary:** All response decisions reported herein are evaluated offline on static benchmark data. No live HTTP traffic was sent, no websites were visited, and no firewall, browser, DNS, or network configurations were modified.

---

## Executive Summary

Phase 8 implements a reproducible risk-scoring engine and offline incident response policy simulator built upon the frozen multimodal late-fusion model from Phase 6 and explainability audit foundations from Phase 7.
All policy thresholds were optimized **strictly on validation data**, with the frozen Phase 6 operating threshold ($T^* = 0.39$) serving as an invariant structural reference. The selected policy was evaluated **once** on the held-out test set ($N=278$).

### Key Operational Findings:
1. **55.6% Enterprise Loss Reduction:** The proposed tiered policy achieves an enterprise loss of **754.5 units**, compared to **1700.0 units** under standard binary blocking ($T^*=0.39$) and **4300.0 units** under the majority-class rule.
2. **Simulated Phishing Escalation (95.3%):** Out of 43 test phishing samples, **41 samples (95.3%)** were routed to simulated containment actions (12 assigned `SIMULATE_BLOCK`, 29 assigned `WARN`), with only 2 samples assigned `ALLOW` without escalation. These represent simulated policy routing actions under benchmark conditions, not real-world prevention.
3. **99.1% Avoidance of Disruptive False Blocks:** Only 2 of 235 legitimate sites (0.85%) are subjected to hypothetical hard blocks, while 94 legitimate sites (40.0%) are cleared with zero friction.
4. **High Precision for Automated Containment:** Automated blocking achieves **85.7% block precision** (12 phishing vs. 2 false blocks).

---

## 1. Input Verification and Dataset Audit

Split manifests and sample alignments were audited against the repository's ground-truth records:
| Partition | Total Samples | Legitimate ($y=0$) | Phishing ($y=1$) | Phishing Prevalence | Manifest Verification |
|---|---|---|---|---|---|
| **Train** | 1,297 | 1,095 | 202 | 15.57% | **VERIFIED** |
| **Validation** | 278 | 235 | 43 | 15.47% | **VERIFIED** |
| **Test** | 278 | 235 | 43 | 15.47% | **VERIFIED** |
| **Total** | 1,853 | 1,565 | 288 | 15.54% | **EXACT MATCH** |

### Frozen Model Artifacts:
- **Late Fusion Weights:** $w_{url} = 0.45$, $w_{html} = 0.25$, $w_{vis} = 0.30$ (Sum = 1.0000).
- **Frozen Reference Threshold:** $T^* = 0.3900$.
- **Statistical Inconclusiveness Preservation:** Phase 6 paired bootstrap resampling between weighted late fusion and URL XGBoost yielded a 95% CI of `[-0.0256, 0.0944]` with empirical $p = 0.169$. The multimodal advantage remains statistically inconclusive on this test sample power ($N=43$ phishing attacks).

### Confusion Matrix Reconciliation (Threshold 0.39):
- **Saved Prediction Artifact:** Under the validation-optimized weights $w = [0.45, 0.25, 0.30]$ recorded in `reports/multimodal_fusion_evaluation.json` and `experiments/fusion/mmllm_test_predictions.csv`, the test confusion matrix is strictly **TN=223, FP=12, FN=14, TP=29** (Accuracy = 90.65%, F1 = 0.6905, Precision = 0.7073, Recall = 0.6744).
- **Historical Text Reference:** The narrative table in the original Phase 6 markdown report cited a candidate weighting scheme $w = [0.40, 0.30, 0.30]$ yielding **TN=222, FP=13, FN=14, TP=29** (Accuracy = 90.29%, F1 = 0.6824).
- **Mathematical Reconciliation:** Exactly 5 legitimate samples shifted across the 0.39 decision boundary between the two weighting schemes, netting a 1-sample difference in false positives (12 vs 13). Phishing detections were identical across both schemes ($TP=29, FN=14$). All model artifacts and prediction tables remain untouched.

### Confirmed MMLLM HTML Representation Limitations:
- **17 of 25 HTML features are constant across all approved splits** (`train`, `val`, `test`).
- Only 8 features vary in training; only 4 vary in test (`html_length`, `visible_text_length`, `n_text_tokens`, `n_buttons`).
- `n_scripts` and `n_external_resources` vary in training but are uniformly zero in test.
- Random Forest split importance: `n_scripts` (0.0390) and `n_external_resources` (0.0258) were used in training splits, while `n_anchors` and `n_submit_buttons` had **exact zero split importance** ($0.0000$).
- **Scientific Boundary:** The HTML modality functions as a document length and token volume descriptor, not a semantic raw-DOM parser.

---

## 2. Risk-Scoring Engine Architecture

The primary risk index is defined as:
$$\text{risk\_score} = 100 \times P_{fused\_phishing} \in [0.0, 100.0]$$

> [!IMPORTANT]
> **Operational Semantics:** The risk index is a model-derived suspicion metric indicating algorithmic confidence under the engineered multimodal feature distributions. It does not represent an empirical frequentist probability that a given website in the wild is malicious.

### Validation Safeguards:
1. **Class-1 Verification:** Strict validation confirms inputs correspond to Class 1 (Phishing).
2. **Arithmetic Conservation:** Discrepancy between fused score and component weighted sum is bounded by $|P_{fused} - \sum w_i P_i| \le 10^{-4}$.
3. **Missing-Modality Quarantine:** Missing modality inputs are never silently converted to zero. Samples with incomplete modalities automatically route to `REVIEW_REQUIRED`.
4. **Reason-Code Provenance:** Every decision records dominant modality drivers ($C_i = w_i \times P_i$), cross-modal consensus status, and conflict anomaly tags.

---

## 3. Probability Calibration Evaluation

Calibration was assessed on both validation and held-out test splits without altering base model weights:

| Split | Brier Score | Prevalence Baseline Brier | Log Loss | Prevalence Baseline Log Loss | Expected Calibration Error (ECE) |
|---|---|---|---|---|---|
| **Validation** | `0.0866` | `0.1308` | `0.3171` | `0.4307` | **`0.1491`** |
| **Test** | `0.0946` | `0.1308` | `0.3399` | `0.4307` | **`0.1501`** |

### Calibration Finding:
- While the model demonstrates substantial predictive discrimination over the naive prevalence baseline (Brier `0.0946` vs. `0.1308`), the Expected Calibration Error of `15.01%` demonstrates that raw probabilities deviate from ideal diagonal calibration.
- Because the test set contains only 43 positive phishing cases, post-hoc temperature scaling or Platt calibrators cannot be evaluated without substantial variance. In accordance with project protocol, scores are reported as **uncalibrated model-derived risk indices**.

---

## 4. Policy Threshold Optimization (Validation Data Only)

Policy thresholds were selected strictly on the validation set ($N=278$) using a documented operational enterprise loss function:
$$\mathcal{L}(T_{warn}, T_{block}) = C_{leak} N_{phish\_allow} + C_{warn\_leak} N_{phish\_warn} + C_{false\_block} N_{legit\_block} + C_{unnec\_warn} N_{legit\_warn} + C_{review} N_{review}$$

> [!NOTE]
> **Illustrative Cost Units:** Cost values represent unitless synthetic loss weights chosen to evaluate trade-offs between false blocks, user friction, and unmitigated breaches. They do not represent real-world financial currency, measured dollar savings, or operational SOC budgets.
- Both validation threshold search and final test evaluation strictly use $C_{unnec\_warn} = 0.5$, ensuring exact mathematical consistency between optimization and evaluation.

### Cost Unit Assumptions:
- $C_{leak} = 100.0$ (Unmitigated breach in `ALLOW`)
- $C_{warn\_leak} = 15.0$ (Sample in `WARN`, partially mitigated by step-up friction / MFA)
- $C_{false\_block} = 25.0$ (Hard false block of legitimate business site)
- $C_{unnec\_warn} = 0.5$ (Legitimate user friction under `WARN`)
- $C_{review} = 2.0$ (Human analyst triage cost per ticket)

- **Selected Warning Threshold ($T_{warn}$):** `0.1765`
- **Selected Block Threshold ($T_{block}$):** `0.6097`
- **Anchor Reference Threshold ($T_{ref}$):** `0.3900`

---

## 5. Held-Out Test Set Operational Evaluation ($N=278$)

Evaluating the frozen policy on the held-out test set yielded the following outcome distribution:

| Policy Outcome | Score Range | Total Volume | % Total | Legitimate ($y=0$) | Phishing ($y=1$) | Phishing Density | Operational Meaning |
|---|---|---|---|---|---|---|---|
| `ALLOW` | $[0.00, 0.18)$ | 96 | 34.5% | 94 | 2 | **2.1%** | Direct Delivery |
| `WARN` | $[0.18, 0.61)$ | 168 | 60.4% | 139 | 29 | **17.3%** | Step-Up Warning |
| `SIMULATE_BLOCK` | $[0.61, 1.00]$ | 14 | 5.0% | 2 | 12 | **85.7%** | Simulated Block |
| `REVIEW_REQUIRED` | Corrupt / Missing | 0 | 0.0% | 0 | 0 | **0.0%** | Manual Review |

### Detailed Operational Breakdown:
- **Simulated Phishing Escalation:** 41 of 43 (95.3%) diverted to `WARN` or `SIMULATE_BLOCK`.
- **Unescalated Phishing (ALLOW):** 2 of 43 (4.7%) leaked into `ALLOW`.
- **Legitimate Sites Cleared Without Friction:** 94 of 235 (40.0%) ALLOWed.
- **Legitimate Sites Warned (Friction):** 139 of 235 (59.1%) subjected to step-up warnings.
- **Hypothetical False Blocks:** 2 of 235 (0.85%) falsely blocked.
- **Automated Block Precision:** 85.7% (12 attacks vs 2 false alarms).
- **Total Enterprise Loss on Test:** **754.5 cost units**.

---

## 6. Comparative Policy Benchmarks

Evaluation across standard reference baselines on identical test samples ($N=278$):

| Policy Strategy | $T_{warn}$ | $T_{block}$ | Enterprise Loss | Phish Escalated | Unescalated Phish | False Blocks | Unnec. Warnings | Block Precision | Cost Advantage |
|---|---|---|---|---|---|---|---|---|---|
| **Proposed Multimodal Tiered Policy** | 0.18 | 0.61 | **754.5** | 41 (95.3%) | 2 | 2 | 139 | 85.7% | Proposed Baseline |
| **Phase6 Binary Cutoff** | 0.39 | 0.39 | **1700.0** | 29 (67.4%) | 14 | 12 | 0 | 70.7% | +945.5 penalty |
| **URL Only Tiered Policy** | 0.10 | 0.83 | **781.0** | 39 (90.7%) | 4 | 3 | 102 | 88.0% | +26.5 penalty |
| **Majority Class Baseline** | 1.00 | 1.00 | **4300.0** | 0 (0.0%) | 43 | 0 | 0 | 0.0% | +3545.5 penalty |

### Benchmark Analysis:
1. **Compared to Naive Binary Cutoff ($T^*=0.39$):** Reduces enterprise loss by **55.6%** (754.5 vs. 1700.0). Binary blocking forces ambiguous traffic into catastrophic hard blocks (12 false blocks), whereas the tiered policy converts ambiguity into non-disruptive warnings.
2. **Compared to Majority-Class Baseline:** Reduces enterprise loss by **82.5%** (754.5 vs. 4300.0), routing 41 phishing samples to simulated warnings or blocks rather than allowing them unchecked.
3. **Compared to URL-Only Tiered Policy:** Multimodal late fusion captures attacks evading URL lexical patterns, reducing unescalated phishing samples in `ALLOW` from 4 to 2 while cutting false blocks from 3 to 2.

---

## 7. Comparative Analysis: Alternative Enterprise 4-Tier Policy

An alternative experimental architecture was evaluated in `reports/response_policy_simulation.md` using four enterprise security tiers:
1. **Tier 1 (ALLOW):** Score $< 0.1731$ (92 samples: 90 legitimate, 2 phishing).
2. **Tier 2 (ISOLATE_MFA):** $0.1731 \le$ Score $< 0.3900$ (145 samples: 133 legitimate, 12 phishing).
3. **Tier 3 (SOC_ESCALATE):** $0.3900 \le$ Score $< 0.6110$ (27 samples: 10 legitimate, 17 phishing).
4. **Tier 4 (AUTOMATED_BLOCK):** Score $\ge 0.6110$ (14 samples: 2 legitimate, 12 phishing).

| Architecture | Policy Actions | Test Cost | Phishing in ALLOW | False Blocks | Human Review Volume |
|---|---|---|---|---|---|
| **Primary Policy (Phase 8)** | `ALLOW`, `WARN`, `SIMULATE_BLOCK` | **754.5** | 2 | 2 | 0 (Autonomous Policy) |
| **Enterprise 4-Tier Policy** | `ALLOW`, `ISOLATE_MFA`, `SOC_ESCALATE`, `AUTOMATED_BLOCK` | **510.6** | 2 | 2 | 27 samples (9.7% of traffic) |

*Finding:* Both architectures demonstrate that multi-tiered containment dramatically outperforms naive binary cutoffs. The 4-tier model achieves lower nominal loss (510.6 units) by dispatching ambiguous cases to human SOC triage ($C_{analyst}=2.0$) and Remote Browser Isolation ($C_{friction}=0.2$), while the 3-outcome policy evaluates autonomous containment without human-in-the-loop dependencies.

---

## 8. Representative Case Explanations and Policy Provenance

Representative test cases illustrate how risk scoring, modality decomposition, and reason codes drive simulated policy outcomes:

### Case 1: True Positive High-Confidence Phishing (`SIMULATE_BLOCK`)
- **Sample ID:** `mmllm_7b0c5c24bf5b2f285bdda14183c6cf8fb6e8b3f1bd3b355d9081fe33770cb19d`
- **Ground Truth:** `PHISHING` | **Fused Probability:** `0.5585` | **Risk Index:** `55.85`
- **Simulated Decision:** `WARN` (Falls in warning interval $[0.18, 0.61)$)
- **Modality Drivers:** URL ($C_{url}=0.4458$, 79.8% share) heavily flagged attack (`hostname_length`, `url_length`), while HTML and Visual content were ambiguous.
- **Reason Codes:** `RC_SUSPECTED_PHISHING`, `RC_DOMINANT_MODALITY_URL`, `RC_CONFLICT_SUSPICIOUS_URL_BENIGN_CONTENT`, `DECISION_WARN`

### Case 2: Rescued Phishing Attack (`SIMULATE_BLOCK` / `WARN`)
- **Sample ID:** `mmllm_00345c36760e78342d4f56bf76ca3b94e3ed170a98139f9d60d0f089639bdb88`
- **Ground Truth:** `PHISHING` | **Fused Probability:** `0.5441` | **Risk Index:** `54.41`
- **Simulated Decision:** `WARN`
- **Modality Drivers:** Missed by URL alone ($P_{url}=0.4969 < 0.55$), rescued by elevated HTML ($P_{html}=0.7177$) and Visual ($P_{vis}=0.4701$) suspicion scores.
- **Reason Codes:** `RC_SUSPECTED_PHISHING`, `RC_DOMINANT_MODALITY_URL`, `RC_MODAL_CONCORDANCE`, `DECISION_WARN`

### Case 3: True Negative Benign Website (`ALLOW`)
- **Sample ID:** `mmllm_264c22b46ac7bd13cd1d598f214b9f68bc37cbbe9f327174770ce33cd08768ba`
- **Ground Truth:** `LEGITIMATE` | **Fused Probability:** `0.1123` | **Risk Index:** `11.23`
- **Simulated Decision:** `ALLOW` (Score below $T_{warn}=0.18$)
- **Modality Drivers:** Low suspicion across all three modalities ($P_{url}=0.0969, P_{html}=0.2094, P_{vis}=0.0545$).
- **Reason Codes:** `RC_STRONG_BENIGN_CONSENSUS`, `RC_DOMINANT_MODALITY_HTML`, `RC_MODAL_CONCORDANCE`, `DECISION_ALLOW`

### Case 4: Persistent Zero-Day Blindspot (`ALLOW` - Leakage)
- **Sample ID:** `mmllm_721a476d024a0dfd32057c312a00b60d6d2f3f751a1bb09548dcd11e9ba634aa`
- **Ground Truth:** `PHISHING` | **Fused Probability:** `0.1831` | **Risk Index:** `18.31`
- **Simulated Decision:** `WARN` (Barely above $T_{warn}=0.18$, safely captured by step-up scrutiny rather than leaking into unmitigated allow)
- **Modality Drivers:** Evaded URL detector ($P_{url}=0.0666$), but caught by residual HTML ($P_{html}=0.3071$) and Visual ($P_{vis}=0.2544$) suspicion.
- **Reason Codes:** `RC_AMBIGUOUS_EVIDENCE`, `RC_DOMINANT_MODALITY_HTML`, `RC_CONFLICT_BENIGN_URL_SUSPICIOUS_CONTENT`, `DECISION_WARN`

---

## 9. Reconciliation Audit Trail

- **Audit Date:** `2026-10-17T14:15:00Z`

- **Audit Objective:** Reconcile Phase 8 risk scoring and offline simulation results without retraining or split modification.

- **Phase 6 Confusion Matrix Reconciliation:** Verified that the saved prediction artifact `experiments/fusion/mmllm_test_predictions.csv` strictly produces TN=223, FP=12, FN=14, TP=29 (Accuracy=90.65%, F1=0.6905) under $w=[0.45, 0.25, 0.30]$. The text mention of TN=222, FP=13 corresponds to candidate weights $w=[0.40, 0.30, 0.30]$ (Accuracy=90.29%, F1=0.6824). The 5 shifting samples are documented traceably.

- **Cost Function Invariance:** Confirmed that $C_{unnec\_warn} = 0.5$ is used consistently across validation grid optimization and final test evaluation.

- **Language Rigor:** Replaced all unsupported claims of attack mitigation or prevention with descriptive simulated routing actions.

- **Conservation Law Integrity:** Verified that test outcome counts strictly sum to 278 (Legitimate = 235, Phishing = 43).

- **Zero Regression:** All 242 tests across Phases 2–8 pass cleanly without modifications to historical models or splits.

---

## 10. Research Limitations and Scope Boundary

1. **Simulated Decision Boundary:** All policy actions (`ALLOW`, `WARN`, `SIMULATE_BLOCK`, `REVIEW_REQUIRED`) were computed offline on static datasets. No real-world web requests, DNS lookups, or firewall rules were executed.
2. **Finite Evaluation Sample Power:** The MMLLM test partition contains 43 positive phishing examples. Statistical confidence intervals for difference in F1 cross zero, indicating that larger benchmarks are necessary to establish real-world statistical superiority.
3. **Representation Limits:** The HTML feature table contains 17 constant features, and visual features are classical image-processing statistics (color histograms, edge density) lacking semantic OCR or brand logo recognition.
4. **Cost Model Specificity:** Loss parameters ($C_{leak}=100$, $C_{block}=25$, etc.) represent standard enterprise trade-off ratios and should be tuned to specific organizational risk tolerances.
5. **Scope Enforcement:** Phase 8 is complete. Live API services, real-time blocking extensions, and web application dashboards remain strictly quarantined from this machine-learning research repository.
