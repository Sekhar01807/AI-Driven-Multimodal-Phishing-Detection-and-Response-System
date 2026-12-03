export type DecisionOutcome = "ALLOW" | "WARN" | "SIMULATE_BLOCK" | "REVIEW_REQUIRED";

export type AnalysisMode = "full_multimodal" | "url_only" | "partial_multimodal";

export interface HealthResponse {
  status: "ok";
  app_name: string;
  version: string;
  timestamp: string;
}

export interface ReadinessResponse {
  ready: boolean;
  database_connected: boolean;
  database_error?: string | null;
  models_loaded: boolean;
  model_statuses: Record<string, string>;
  startup_errors: string[];
}

export interface FeatureContribution {
  feature_name: string;
  feature_value: number | null;
  contribution: number;
  direction: "increases_phishing_score" | "decreases_phishing_score" | "neutral" | string;
  rank: number;
}

export interface ModalityOutput {
  available: boolean;
  score: number | null;
  threshold: number | null;
  branch_prediction: number | null;
  model_id: string | null;
  explanation_available: boolean;
  explanation_note: string | null;
  metadata: Record<string, unknown>;
  indicators: Record<string, string | number | boolean | null>;
}

export interface FusionOutput {
  available: boolean;
  model_score: number | null;
  threshold: number | null;
  prediction: number | null;
  risk_score: number | null;
  weights: Record<string, number>;
  contributions: Record<string, number | null>;
}

export interface ReviewRecord {
  review_status: string;
  reviewer_notes: string | null;
  reviewed_at: string | null;
  updated_at: string;
}

export interface ReportMetadata {
  id: number;
  analysis_id: string;
  report_format: string;
  generated_at: string;
  download_url: string;
}

export interface AnalysisResponse {
  analysis_id: string;
  submitted_url: string;
  created_at: string;
  model_version: string;
  policy_version: string;
  is_simulation: boolean;
  analysis_mode: AnalysisMode;
  status: string;
  modalities: {
    url: ModalityOutput;
    html: ModalityOutput;
    visual: ModalityOutput;
    [key: string]: ModalityOutput;
  };
  fusion: FusionOutput;
  decision: DecisionOutcome;
  evidence_quality: string;
  dominant_modality: string | null;
  reason_codes: string[];
  rationale: string;
  explanations: {
    url: FeatureContribution[];
    html: FeatureContribution[];
    visual: FeatureContribution[];
    [key: string]: FeatureContribution[];
  };
  warnings: string[];
  has_screenshot: boolean;
  has_html: boolean;
  screenshot_url: string | null;
  review: ReviewRecord | null;
  reports: ReportMetadata[];
}

export interface AnalysisSummaryItem {
  analysis_id: string;
  submitted_url: string;
  analysis_mode: AnalysisMode;
  created_at: string;
  model_version: string;
  final_model_score: number | null;
  risk_score: number | null;
  decision: DecisionOutcome;
  evidence_quality: string;
  dominant_modality: string | null;
  review_status: string | null;
}

export interface AnalysisListResponse {
  items: AnalysisSummaryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface OverviewStatsResponse {
  source_label: string;
  total_analyses: number;
  phishing_flagged_count: number;
  legitimate_allowed_count: number;
  warn_count: number;
  review_required_count: number;
  simulate_block_count: number;
  allow_count: number;
  full_multimodal_count: number;
  url_only_count: number;
  partial_multimodal_count: number;
  recent_analyses: AnalysisSummaryItem[];
}

export interface ReviewQueueItem {
  analysis_id: string;
  submitted_url: string;
  analysis_mode: AnalysisMode;
  created_at: string;
  model_version: string;
  decision: DecisionOutcome;
  evidence_quality: string;
  rationale: string;
  reason_codes: string[];
  url_score: number | null;
  html_score: number | null;
  visual_score: number | null;
  review_status: string;
  reviewer_notes: string | null;
  reviewed_at: string | null;
}

export interface ModelVersionInfo {
  model_id: string;
  model_name: string;
  modality: string;
  version: string;
  artifact_reference: string;
  model_format: string;
  estimator_type: string;
  preprocessing_version: string;
  operating_threshold: number;
  expected_features: string[];
  feature_count: number;
  is_primary: boolean;
  active_status: boolean;
  loading_status: string;
  benchmark_test_f1: number | null;
  created_at: string | null;
}

export interface BenchmarkModelMetric {
  model_key: string;
  display_name: string;
  family: string;
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  pr_auc: number;
  fpr: number;
  fnr: number;
  confusion_matrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  support: {
    "0_legitimate": number;
    "1_phishing": number;
    total: number;
  };
}

export interface BenchmarkMetricsResponse {
  source_label: string;
  dataset: string;
  sample_counts: Record<string, number>;
  fusion_weights: Record<string, number>;
  late_fusion_threshold: number;
  models: BenchmarkModelMetric[];
  statistical_audit: {
    n_bootstraps: number;
    url_f1_point: number;
    late_fusion_f1_point: number;
    observed_delta_f1: number;
    delta_f1_mean_bootstrap: number;
    delta_f1_95_ci: [number, number];
    bootstrap_tail_proportion_le_zero: number;
    is_statistically_significant_at_0_05: boolean;
    formal_paired_test: Record<string, unknown>;
    scientific_conclusion: string;
    statistical_clarification: string;
  };
  policy_summary: {
    calibration_test: Record<string, number>;
    outcome_summary: Array<Record<string, string>>;
    benchmark_comparison: Array<Record<string, string>>;
  };
  global_shap_importance: Record<
    string,
    Array<{
      rank: number;
      feature: string;
      mean_abs_shap: number;
      mean_signed_shap: number;
    }>
  >;
}

export interface RobustnessResponse {
  source_label: string;
  shared_misses_count: number;
  shared_misses: Array<Record<string, string>>;
  disagreements: Record<string, unknown>;
  url_perturbations: Array<{
    perturbation: string;
    description: string;
    is_label_preserving: boolean;
    eligible_samples: number;
    mean_abs_delta_url: number;
    max_abs_delta_url: number;
    url_prediction_flips: number;
    url_flip_rate: number;
    late_fusion_flips: number;
    late_fusion_flip_rate: number;
  }>;
  html_sensitivity: Array<Record<string, string>>;
  visual_sensitivity: Array<Record<string, string>>;
  modality_ablations: Array<{
    ablation_name: string;
    threshold_used: number;
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    roc_auc: number;
    pr_auc: number;
    weights_renormalized: boolean;
    notes: string;
  }>;
  bootstrap_ci: Record<string, unknown>;
  domain_familiarity: {
    mmllm_domain_overlap: Record<string, number>;
    d1_historical_comparison: Record<string, number | string>;
  };
}

export interface DatasetInsightsResponse {
  source_label: string;
  mmllm_splits: {
    dataset_name: string;
    seed: number;
    ratios: Record<string, number>;
    splits: Record<string, { n_samples: number; class_counts: Record<string, number> }>;
  };
  d1_splits: {
    dataset_name: string;
    seed: number;
    ratios: Record<string, number>;
    splits: Record<string, { n_samples: number; class_counts: Record<string, number> }>;
  };
  feature_counts: Record<string, number>;
  html_representation_audit: {
    total_features: number;
    constant_features_across_all_splits: number;
    varying_in_train: number;
    varying_in_test: number;
    test_varying_features: string[];
  };
  governance_notes: string[];
  feature_schema: Record<
    string,
    Array<{ name: string; type: string; desc: string }>
  >;
}
