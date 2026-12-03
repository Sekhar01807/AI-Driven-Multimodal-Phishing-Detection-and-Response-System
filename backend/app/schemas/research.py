"""
Pydantic schemas for read-only model versions and frozen research benchmark reports.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ModelVersionSchema(BaseModel):
    model_id: str
    model_name: str
    modality: str
    version: str
    artifact_reference: str
    model_format: str
    estimator_type: str
    preprocessing_version: str
    operating_threshold: float
    expected_features: List[str]
    feature_count: int
    is_primary: bool
    active_status: bool
    loading_status: str
    benchmark_test_f1: Optional[float] = None
    created_at: Optional[datetime] = None


class BenchmarkMetricsResponse(BaseModel):
    source_label: str = "Frozen MMLLM Benchmark Evaluation (Phase 6 & Phase 9)"
    dataset: str = "MMLLM"
    sample_counts: Dict[str, int]
    fusion_weights: Dict[str, float]
    late_fusion_threshold: float
    models: List[Dict[str, Any]]
    statistical_audit: Dict[str, Any]
    policy_summary: Dict[str, Any]
    global_shap_importance: Dict[str, List[Dict[str, Any]]]


class RobustnessResponse(BaseModel):
    source_label: str = "Frozen Phase 9 Robustness & Error Analysis"
    shared_misses_count: int
    shared_misses: List[Dict[str, Any]]
    disagreements: Dict[str, Any]
    url_perturbations: List[Dict[str, Any]]
    html_sensitivity: List[Dict[str, Any]]
    visual_sensitivity: List[Dict[str, Any]]
    modality_ablations: List[Dict[str, Any]]
    bootstrap_ci: Dict[str, Any]
    domain_familiarity: Dict[str, Any]


class DatasetInsightsResponse(BaseModel):
    source_label: str = "Frozen Phase 2-3 & Phase 8 Dataset Audits"
    mmllm_splits: Dict[str, Any]
    d1_splits: Dict[str, Any]
    feature_counts: Dict[str, int]
    html_representation_audit: Dict[str, Any]
    governance_notes: List[str] = Field(default_factory=list)
    feature_schema: Dict[str, List[Dict[str, Any]]]
