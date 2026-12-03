# Phase 1: Complete Dataset Audit Report
**Project:** AI-Driven Multimodal Phishing Detection and Response System  **Audit Execution Timestamp:** `2026-10-15T19:59:11.816410`  **Audit Pipeline Version:** `1.0.0`  **Python Runtime:** `3.15.0`  
---
## 1. Executive Summary
This document constitutes the formal Phase 1 Dataset Audit for the multimodal phishing detection research framework. In strict conformance with Phase 1 constraints, **no machine learning models were trained**, **no dataset splits were created**, **no JavaScript was executed**, and **all raw source archives were treated as immutable**.
### Key Audit Discoveries:
- **Raw Directory Status (`data/raw/`):** The `data/raw/` directory currently contains no uncompressed loose files (only `.gitkeep`). The three research dataset archives are stored in the workspace root.
- **Discovered Datasets:** Three benchmark datasets totaling **8.60 GB** compressed (over 12.4 GB uncompressed) were discovered, inspected, and hashed.
- **Modalities Available:**
  - **Dataset(D1):** 60,252 valid samples with **URL** and **HTML/DOM** content. Zero screenshot assets present.
  - **Multimodal_LLM:** 1,855 samples with **URL**, **HTML Brand Text**, and **Visual Screenshots** (100% complete multimodal triplets).
  - **Phish360:** 10,748 complete sample directories (URL, HTML, Screenshots, Labels). However, its archive is **AES-99 encrypted**, preventing content extraction without the password.
- **Data Leakage Risks Identified:** Confirmed duplicate URLs with conflicting ground-truth labels detected in both Dataset(D1) (12 conflicting URLs) and Multimodal_LLM (1 conflicting URL).

## 2. Dataset Inventory & Raw Integrity
| File / Archive | Format | Size (Bytes) | Size (GB) | SHA-256 Checksum | Accessibility |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Dataset(D1).zip` | `.zip` | 650,730,282 | 0.606 GB | `c65f1c5142644b4c...` | Readable (Unencrypted) |
| `Multimodal_LLM_Phishing_Detection-main.zip` | `.zip` | 3,270,517,935 | 3.0459 GB | `bf90e5e8056ed6df...` | Readable (Unencrypted) |
| `phish360.zip` | `.zip` | 5,315,934,869 | 4.9509 GB | `64f573e6e52a9deb...` | Encrypted (AES-99) |

> [!NOTE]
> SHA-256 checksums provide an immutable cryptographic baseline to ensure raw dataset files remain unaltered in subsequent phases.

## 3. Dataset Provenance
1. **Dataset(D1):** Derived from academic anti-phishing literature benchmarking URL and static HTML/DOM features. Contains 60,252 URLs and corresponding static HTML pages.
2. **Multimodal LLM Dataset:** Published in association with the eCrime 2024 paper *'Multimodal Large Language Models for Phishing Webpage Detection and Identification'* (Lee, Lim, Hooi, Divakaran; Trustwave & National University of Singapore). Contains benign and phishing captures with URLs, HTML brand features, and full-resolution screenshot PNGs.
3. **Phish360 Dataset:** Published in association with the 2026 paper *'CrossPhire: Benefiting Multimodality for Robust Phishing Web Page Identification'* (Almakhamreh & Bozkir, Applied Sciences). Contains 10,748 validated triplets across pre-defined trainval and test splits.

## 4. Schema & Label Analysis
### Dataset(D1) Tabular Schema (`ID__URLs_labell.csv`)
- **Total Records:** 60,252
- **Total Columns:** 3
- **Columns Breakdown:**
  - `id`: Inferred Type=`integer`, Missing=0 (0.0%), Distinct=60,252
  - `url`: Inferred Type=`string`, Missing=0 (0.0%), Distinct=60,240
  - `typ`: Inferred Type=`integer`, Missing=0 (0.0%), Distinct=2
- **Observed Labels:** `['+1', '-1']`
  - `-1` (Legitimate): 32,972 (54.72%)
  - `+1` (Phishing): 27,280 (45.28%)
- **Imbalance Ratio:** 1.21 (Relatively balanced)

### Multimodal LLM Dataset Schema (`add_info.json` + `screenshot_aft.png`)
- **Total Samples:** 1,855
- **Label Distribution:**
  - `benign`: 1,566 (84.42%)
  - `phishing`: 289 (15.58%)
- **Imbalance Ratio:** 5.42 (Severe class imbalance: 5.42:1)

## 5. Missingness and Duplicate Analysis
![Missing Values Analysis](figures/missing_values.png)

- **Missing Data:** Across both readable datasets, missing value rates on primary fields (`id`, `url`, `typ`, `html_brand_info`, `screenshot_aft.png`) are **0.00%**.
- **Duplicate URLs within Dataset(D1):** Exactly 12 duplicate URLs identified.
- **Conflicting Labels:** All 12 duplicate URLs in Dataset(D1) map to conflicting ground-truth labels (`+1` and `-1`). Examples include:
  - `101places.de`
  - `affiliatebootcamp.com`
  - `americanexpressindia.co.in`
  - `anmez.com`
  - `appsupport.jp`
- **Conflicting URLs in Multimodal_LLM:** `https://disqus.com/` exists in both benign and phishing directories.

## 6. URL Quality & Lexical Statistics
![URL Length Distribution](figures/url_length_distribution.png)

### Dataset(D1) URL Statistics:
- **Total URLs:** 60,252 | **Unique:** 59,968
- **URL Length (chars):** Mean=39.67, Median=29.0, Min=4, Max=6091, Std=55.04
- **Hostname Length:** Mean=14.39, Max=62
- **Path Length:** Mean=20.57, Max=385
- **Dots per URL:** Mean=1.5, Max=22
- **Digits per URL:** Mean=4.18, Max=751
- **HTTPS Indicator:** 0.0% (Note: URLs stored without scheme prefix by default)

### Multimodal LLM URL Statistics:
- **Total URLs:** 1,855 | **Unique:** 1,854
- **URL Length (chars):** Mean=45.2, Median=26, Max=3649
- **HTTPS Percentage:** 97.36%
- **IP-Address Hostnames:** 1

## 7. HTML and DOM Structure Audit
![HTML Length Distribution](figures/html_length_distribution.png)

### Dataset(D1) Static HTML Archive (`sourc_Data(D1)/`):
- **Total Raw HTML Documents:** 60,246
- **Average Document Size:** 25,297.4 bytes
- **Max Document Size:** 485,577 bytes
- **Usable Text Availability:** 99.33% of samples contain extractable text (>20 characters)
- **Structural Tag Totals (Sampled):**
  - `forms`: 195
  - `inputs`: 1,136
  - `password_inputs`: 13
  - `scripts`: 2,824
  - `iframes`: 1
  - `anchors`: 6,225

## 8. Screenshot & Visual Modality Audit
### Multimodal LLM Screenshot Inspection:
- **Total Image References:** 1,855
- **Available Valid Images:** 1,855 (100.0%)
- **Missing / Unreadable:** 0
- **Image Format:** PNG (100% verified via magic header `\x89PNG\r\n\x1a\n`)
- **Primary Dimensions:**
  - `1280x720`: 320 samples
  - `1280x721`: 4 samples
  - `1280x735`: 3 samples
  - `1280x5292`: 3 samples
  - `1280x1102`: 3 samples
  - `1280x6583`: 3 samples
  - `1280x4245`: 3 samples
  - `1280x952`: 3 samples
  - `1280x766`: 3 samples
  - `1280x913`: 3 samples

## 9. Cross-Modality Consistency
![Modality Availability](figures/modality_availability.png)

| Modality Combination | Dataset(D1) | Multimodal_LLM | Phish360 (Locked) |
| :--- | :--- | :--- | :--- |
| **URL Only** | 5 (0.01%) | 0 (0.00%) | 0 |
| **URL + HTML** | 60,247 (99.99%) | 0 (0.00%) | 0 |
| **URL + Screenshot** | 0 (0.00%) | 0 (0.00%) | 0 |
| **URL + HTML + Screenshot (Full Triplet)** | 0 (0.00%) | **1,855 (100.00%)** | 10,748 (Inaccessible) |
| **Total Records** | **60,252** | **1,855** | **10,748** |

## 10. Data Leakage and Bias Risks
### [HIGH] Conflicting Labels on Duplicate URLs
- **Finding:** Dataset(D1) contains 12 URLs that have conflicting labels (+1 and -1 simultaneously), including affiliatebootcamp.com and 101places.de.
- **Required Mitigation:** Must deduplicate and resolve conflicting ground truth before split creation in Phase 2.

### [HIGH] Inter-Class Duplicate URLs
- **Finding:** Multimodal_LLM dataset contains duplicate URL 'https://disqus.com/' present in both benign and phishing splits.
- **Required Mitigation:** Must purge or resolve ambiguous domain samples prior to model training.

### [MEDIUM] Severe Class Imbalance in Multimodal LLM
- **Finding:** Multimodal_LLM has 1,566 benign samples (84.42%) vs only 289 phishing samples (15.58%), yielding a 5.42:1 class imbalance ratio.
- **Required Mitigation:** Stratified cross-validation and PR-AUC metric prioritization required.

### [CRITICAL] Encryption Gate on Primary Multimodal Triplet Benchmark
- **Finding:** Phish360.zip contains 10,748 complete URL/HTML/screenshot triplets but is locked under AES-99 encryption.
- **Required Mitigation:** Requires archive decryption key or parquet benchmark mirror to access 10,748 visual triplets.

## 11. Recommendations for Phase 2
1. **Resolve Conflicting Ground Truth:** Purge the 12 conflicting URLs in Dataset(D1) and 1 conflicting URL in Multimodal_LLM prior to split manifest generation.
2. **Address Phish360 Decryption:** Provide the decryption password for `phish360.zip` or download the unencrypted parquet mirror from the benchmark repository to unlock 10,748 visual triplets.
3. **Harmonize Label Semantics:** Normalize binary labels across sources: map `+1` (D1) and `'phishing'` (MMLLM) to integer `1` (Phishing), and `-1` (D1) and `'benign'` (MMLLM) to integer `0` (Legitimate).
4. **Leakage-Safe Splitting:** Implement domain-aware, stratified splitting (70% train, 15% val, 15% test, seed=42) to prevent identical second-level domains from spanning train and test sets.
5. **Install Research Environment:** Run `pip install -r requirements.txt` prior to Phase 2 pipeline execution.

## 12. Unresolved Questions
1. *What is the decryption password for `phish360.zip`?* Without this key, the 10,748 visual triplets inside `phish360.zip` cannot be uncompressed.
2. *Should Dataset(D1) and Multimodal_LLM be merged, or kept as separate evaluation benchmarks?* Merging creates modality asymmetry (since D1 has 0 screenshots and MMLLM has 100% screenshots).
