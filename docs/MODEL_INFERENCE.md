# Unified Model Inference Specification

## Loaded Frozen Artifacts
| Modality | Model ID | Artifact Path | Pipeline Steps | Threshold ($T^*$) |
|---|---|---|---|---:|
| URL | `url_xgboost_mmllm` | `models/url/mmllm_xgboost.joblib` | `ColumnTransformer -> XGBClassifier` | `0.55` |
| HTML | `html_rf_mmllm` | `models/html/mmllm_random_forest.joblib` | `ColumnTransformer -> RandomForestClassifier` | `0.37` |
| Visual | `visual_rf_mmllm` | `models/vision/mmllm_random_forest.joblib` | `ColumnTransformer -> RandomForestClassifier` | `0.40` |
| Early Fusion (Reference) | `early_fusion_rf_mmllm` | `models/fusion/early_fusion_random_forest.joblib` | `ColumnTransformer -> RandomForestClassifier` | `0.46` |

## Feature Extraction & Schema Alignment
- **URL (30 features):** Extracted via `src.url.feature_extractor.extract(url)`.
- **HTML (25 features):** Extracted statically via `src.html.feature_extractor.extract(html, base_url=url)` with BeautifulSoup/lxml. Note: 17 of 25 features were constant in MMLLM training splits.
- **Visual (33 features):** Validated via `src.vision.feature_extractor.validate_image()` and computed via `backend/app/inference/visual_features.py` matching `src.vision.models.VISUAL_FEATURE_SCHEMA`.
- Every branch orders columns strictly by `pipeline.feature_names_in_` before invoking `predict_proba`.

## Late Fusion & Policy Rules
- **Full Multimodal (`url` + `html` + `visual`):**
  - `P_late = 0.45 * P_url + 0.25 * P_html + 0.30 * P_visual` (`src.fusion.models.compute_weighted_late_fusion`).
  - Evaluated by `src.risk_scoring.scorer.RiskScorer` and `src.risk_scoring.policy.ResponsePolicy` using `experiments/risk_policy/policy_configuration.json`:
    - `ALLOW`: `P_late < 0.17647`
    - `WARN`: `0.17647 <= P_late < 0.60971`
    - `SIMULATE_BLOCK`: `P_late >= 0.60971` (offline simulation only)
- **URL-Only & Partial Multimodal:** Fusion is not executed, weights are never renormalized, and the decision is forced to `REVIEW_REQUIRED`.

## Explainability
- `src.explainability.shap_explainer.PipelineShapExplainer` computes probability-space TreeSHAP values (`N=100` training split background for URL XGBoost; path-dependent TreeExplainer for HTML/Visual Random Forests).
- `src.explainability.late_fusion_explainer.LateFusionExplainer` computes exact linear score contributions `C_i = w_i * P_i`.
