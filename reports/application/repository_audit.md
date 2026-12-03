# Repository Inspection & Compatibility Audit (Phase 0)

**Project:** AI-Driven Multimodal Phishing Detection and Response System  
**Audit Date:** 2026-12-03  
**Git Branch:** `feat/fullstack-application` (branched from `main` at `a54a044`)  
**Scope:** Pre-implementation verification of existing ML research assets, model formats, feature pipelines, response policies, test coverage, and runtime toolchain.

---

## 1. Existing Architecture & Reusable Research Modules

The repository contains a completed, end-to-end offline ML research framework under `src/`, `scripts/`, `data/`, `models/`, `experiments/`, `reports/`, and `tests/`.

| Directory / Module | Purpose | Reusable Components for Application Layer |
|---|---|---|
| `src/url/` | URL lexical/structural extraction & modeling | `feature_extractor.extract(url)`, `URL_FEATURE_SCHEMA`, `models.get_url_feature_columns()` |
| `src/html/` | Static HTML summary extraction & modeling | `feature_extractor.extract(html, base_url=...)`, `HTML_FEATURE_SCHEMA`, `models.get_html_feature_columns()` |
| `src/vision/` | Image validation, preprocessing & visual schema | `feature_extractor.validate_image()`, `models.VISUAL_FEATURE_SCHEMA`, `models.get_visual_feature_columns()` |
| `src/fusion/` | Split alignment & early/late fusion | `alignment.py`, `models.compute_weighted_late_fusion()`, `models.compute_unweighted_late_fusion()` |
| `src/explainability/` | TreeSHAP & late-fusion score decomposition | `shap_explainer.PipelineShapExplainer`, `late_fusion_explainer.LateFusionExplainer` |
| `src/risk_scoring/` | Primary 3-tier + quarantine risk/policy engine | `scorer.RiskScorer`, `scorer.EvidenceQuality`, `policy.ResponsePolicy`, `policy.PolicyConfiguration`, `policy.PolicyOutcome` |
| `src/policy/` | Alternative 4-tier simulation policy | `risk_scorer.MultiTierRiskScorer`, `response_simulator.py` |
| `src/robustness/` | Error analysis, perturbations, ablations, bootstrap | `error_analysis.py`, `perturbations.py`, `evaluation.py` |
| `src/evaluation/` | Standardized classification metric helpers | `metrics.compute_classification_metrics()`, `find_optimal_threshold()` |

**Existing Frontend / Backend / CI / Docker:** None present prior to this implementation.

---

## 2. Saved Model Artifacts & Formats Verified

Direct inspection of every `.joblib` file under `models/` confirmed that **all 15 serialized artifacts** are `sklearn.pipeline.Pipeline` instances with `['ColumnTransformer', '<Classifier>']` steps and `feature_names_in_` metadata.

| Modality / Role | Authoritative Artifact Path | Format & Pipeline | Features | Validation-Selected Threshold ($T^*$) | Reported MMLLM Test F1 |
|---|---|---|---:|---:|---:|
| **URL (Primary)** | `models/url/mmllm_xgboost.joblib` | `joblib` (`Pipeline[ColumnTransformer, XGBClassifier]`) | 30 | `0.55` | `0.6585` |
| **HTML (Primary)** | `models/html/mmllm_random_forest.joblib` | `joblib` (`Pipeline[ColumnTransformer, RandomForestClassifier]`) | 25 | `0.37` | `0.3478` |
| **Visual (Primary)** | `models/vision/mmllm_random_forest.joblib` | `joblib` (`Pipeline[ColumnTransformer, RandomForestClassifier]`) | 33 | `0.40` | `0.2703` |
| **Early Fusion (Benchmark)** | `models/fusion/early_fusion_random_forest.joblib` | `joblib` (`Pipeline[ColumnTransformer, RandomForestClassifier]`) | 88 | `0.46` | `0.5867` |
| **Weighted Late Fusion (Primary)** | Deterministic combination (`src/fusion/models.py`) | Convex linear combination (`0.45*P_url + 0.25*P_html + 0.30*P_vis`) | 3 probs | `0.39` (`0.38999999999999996`) | `0.6905` |

Additional archived baseline models preserved read-only:
- `models/url/`: `mmllm_logistic_regression.joblib`, `mmllm_random_forest.joblib`, `d1_logistic_regression.joblib`, `d1_random_forest.joblib`, `d1_xgboost.joblib`
- `models/html/`: `mmllm_logistic_regression.joblib`, `mmllm_xgboost.joblib`
- `models/vision/`: `mmllm_logistic_regression.joblib`, `mmllm_xgboost.joblib`
- `models/fusion/`: `early_fusion_logistic_regression.joblib`, `early_fusion_xgboost.joblib`

---

## 3. Feature Extraction & Policy Discrepancies Resolved

1. **Visual Feature Extraction Location:**
   - `src/vision/feature_extractor.py` provides `validate_image()` and `preprocess_image()` (224x224 tensor normalization), while the 33 classical features defined in `src/vision/models.py:VISUAL_FEATURE_SCHEMA` (`aspect_ratio` through `hist_b_3`) were extracted via `extract_visual_features_from_image(img, orig_w, orig_h)` in `scratch/extract_all_visual_features.py`.
   - **Resolution:** The application inference layer (`backend/app/inference/visual_features.py`) will reuse `src/vision/feature_extractor.validate_image()` and implement the exact deterministic 33-feature calculation matching `data/processed/visual_features_mmllm.csv` and `VISUAL_FEATURE_SCHEMA`, verified by scientific regression tests against saved test predictions.
2. **Primary Response Policy Authority:**
   - The repository has both `src/risk_scoring/` (primary 3-outcome + quarantine policy: `ALLOW`, `WARN`, `SIMULATE_BLOCK`, `REVIEW_REQUIRED` configured by `experiments/risk_policy/policy_configuration.json`) and `src/policy/` (alternative 4-tier simulation).
   - **Resolution:** The application uses `src/risk_scoring/` and `experiments/risk_policy/policy_configuration.json` (`warning_threshold = 0.17647058823529413`, `block_threshold = 0.6097058823529411`, `reference_threshold = 0.38999999999999996`, `policy_version = "v1.0-validation-optimized"`, `is_simulation = True`) as the authoritative full-multimodal response policy.
3. **SHAP Background Data Requirement:**
   - `PipelineShapExplainer` for `XGBClassifier` (`models/url/mmllm_xgboost.joblib`) requires training-split background samples (`N=100`, `random_state=42`) from `data/splits/mmllm/train.csv` + `data/processed/url_features_mmllm.csv` to initialize `shap.TreeExplainer(..., model_output="probability")`.
   - Random Forest models (`mmllm_random_forest.joblib` for HTML and Visual) use path-dependent `shap.TreeExplainer(classifier)` directly.
4. **Missing-Modality & URL-Only Behavior:**
   - `src/risk_scoring/scorer.py` strictly marks missing modalities as `EvidenceQuality.MISSING_MODALITY` and routes them to `PolicyOutcome.REVIEW_REQUIRED` (`never silently forcing missing evidence into ALLOW or renormalizing weights`).
   - Therefore, URL-only and partial multimodal submissions will return `REVIEW_REQUIRED` alongside the available unimodal score(s), without fabricating or renormalizing a full late-fusion prediction.

---

## 4. Existing Datasets, Manifests & Evaluation Reports

- **Splits:** `data/splits/mmllm/{train,val,test}.csv` (1,297 / 278 / 278 = 1,853 samples) and `data/splits/d1/{train,val,test}.csv` (42,158 / 9,035 / 9,035 = 60,228 samples).
- **Processed Features:** `data/processed/{url_features_mmllm,html_features_mmllm,visual_features_mmllm,url_features_d1}.csv` and `feature_schema.json`.
- **Experiment Outputs:** `experiments/{url,html,vision,fusion,explainability,risk_policy,policy,robustness}/*`.
- **Reports:** `reports/{dataset_audit,feature_engineering_report,url_model_evaluation,html_model_evaluation,visual_model_evaluation,multimodal_fusion_evaluation,explainability_evaluation,risk_policy_evaluation,response_policy_simulation,error_robustness_analysis}.{md,json}`, `reports/final_project_report.{md,json}`, `reports/artifact_manifest.json`, and 44 PNG charts in `reports/figures/`.
- **Note on Local Uncommitted Edit:** `reports/AI_Driven_Multimodal_Phishing_Detection_Project_Report.md` has a 1-line user edit (`## AbstractV`), which is preserved untouched.

---

## 5. Toolchain, Existing Tests & Missing Application Dependencies

- **Python Environment (`venv/`):** Python 3.11.9 (`scikit-learn 1.5.2`, `xgboost 2.1.4`, `shap 0.49.1`, `pandas 2.3.3`, `numpy 1.26.4`, `pillow 12.3.0`, `beautifulsoup4 4.15.0`, `pytest 9.1.1`).
- **Existing Test Suite:** `255 passed, 3 warnings` across 17 test modules in `tests/` (verified prior to creating `feat/fullstack-application`).
- **Node.js Toolchain:** Node `v24.11.1`, npm `11.6.2` available.
- **Host Limitations Observed:** `docker` and `psql` are not installed on this Windows host.
  - Dockerfiles, `docker-compose.yml`, and `.github/workflows/ci.yml` will be authored cleanly for container/CI execution.
  - The SQLAlchemy database layer will target PostgreSQL (`postgresql+psycopg://...`) as primary production configuration while supporting a clean SQLAlchemy SQLite URL override (`sqlite:///...`) for local test execution without an external PostgreSQL daemon.
- **Python Packages Needed for Backend:** `fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `sqlalchemy`, `alembic`, `psycopg[binary]`, `python-multipart`, `httpx`, `reportlab`.

---

## 6. Proposed Files for Implementation Phases

- **Unified Inference & Backend (`backend/`):** `backend/app/main.py`, `backend/app/core/`, `backend/app/inference/`, `backend/app/schemas/`, `backend/app/api/`, `backend/app/database/`, `backend/app/models/`, `backend/app/repositories/`, `backend/app/services/`, `backend/app/security/`, `backend/alembic/`, `backend/tests/`, `backend/requirements.txt`, `backend/Dockerfile`.
- **Next.js Frontend (`frontend/`):** Next.js App Router + TypeScript + Tailwind CSS + shadcn/ui-style components + Recharts + TanStack Table + Lucide icons + Playwright tests + `frontend/Dockerfile`.
- **Infrastructure & Docs:** `docker-compose.yml`, `.env.example`, `.dockerignore`, `.github/workflows/ci.yml`, `docs/ARCHITECTURE.md`, `docs/API.md`, `docs/LOCAL_SETUP.md`, `docs/MODEL_INFERENCE.md`, `docs/SECURITY.md`, `reports/application/implementation_report.md`.
