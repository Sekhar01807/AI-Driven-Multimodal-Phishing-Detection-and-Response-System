# Phase 3: Feature Engineering Report
**Generated:** `2026-10-15T15:53:42.841858+00:00`  **Elapsed:** 25.6s  **Dry-run:** False

## 1. URL Feature Extraction
| Dataset | Rows | Missing URLs | Malformed | Output |
|---|---|---|---|---|
| D1 | 60228 | 0 | 0 | `url_features_d1.csv` |
| MMLLM | 1853 | 0 | — | `url_features_mmllm.csv` |

## 2. HTML Feature Extraction
| Dataset | Rows | Missing HTML | Parse Success | Note |
|---|---|---|---|---|
| MMLLM | 1853 | 0 | 1853 | html_brand_info is a text summary, not raw HTML; DOM features are not applicable |
| D1 | 0 | — | — | D1 HTML files not accessible (sourc_Data(D1)/ not in zip). Extract manually to data/raw/d1_html/ to unblock HTML extraction. |

## 3. Visual Manifest
| Dataset | Rows | Valid | Invalid | Output |
|---|---|---|---|---|
| MMLLM | 1853 | 1853 | 0 | `visual_manifest_mmllm.csv` |

## 4. Split Manifest & Feature Table Alignment
| Dataset | Approved Split Samples | URL Features | HTML Features | Visual Manifest | Alignment Status |
|---|---|---|---|---|---|
| MMLLM | 1853 | 1853 | 1853 | 1853 | ✅ 100% Traceably Aligned (0 missing, 0 extra) |
| D1 | 60228 | 60228 | — (Blocked) | — (No images) | ✅ 100% Traceably Aligned (0 missing, 0 extra) |

## 5. Data Leakage Check
> ✅ PASS — `label` column is absent from all feature tables.

## 6. Blockers
> ⚠️ **D1 HTML**: `sourc_Data(D1)/` HTML files are NOT inside `Dataset(D1).zip`. Must be manually extracted to `data/raw/d1_html/` before D1 HTML features can be generated.

> 🔒 **Phish360**: `phish360.zip` is AES-99 encrypted. Skipped.

## 7. Visual Embeddings
> ℹ️ Learned visual embeddings (ResNet18) are **deferred to Phase 4**. No pretrained weights were downloaded in this phase. Visual manifest and deterministic preprocessing are implemented and tested.