"""
Integration tests for FastAPI backend endpoints, upload security,
database persistence, review queue, research endpoints, and PDF report generation.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings
from backend.app.main import create_app


def _make_png_bytes(width: int = 400, height: int = 300) -> bytes:
    img = Image.new("RGB", (width, height), color=(235, 240, 245))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path):
    db_file = tmp_path / "test_app.db"
    storage_dir = tmp_path / "storage"
    settings = Settings(
        project_root=PROJECT_ROOT,
        database_url=f"sqlite:///{db_file.as_posix()}",
        app_storage_dir=storage_dir,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        yield tc


def test_health_and_readiness(client: TestClient):
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    r = client.get("/ready")
    assert r.status_code == 200
    data = r.json()
    assert data["ready"] is True
    assert data["database_connected"] is True
    assert data["models_loaded"] is True


def test_readiness_reports_503_when_models_missing(tmp_path: Path):
    bad_root = tmp_path / "missing_models_root"
    bad_root.mkdir(parents=True)
    settings = Settings(
        project_root=bad_root,
        database_url=f"sqlite:///{(tmp_path / 'bad.db').as_posix()}",
        app_storage_dir=tmp_path / "storage",
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        r = tc.get("/ready")
        assert r.status_code == 503
        body = r.json()
        assert body["ready"] is False
        assert body["models_loaded"] is False


def test_full_multimodal_analyze_history_and_pdf_report(client: TestClient):
    html_bytes = b"<html><head><title>Portal</title></head><body><button>Continue</button></body></html>"
    png_bytes = _make_png_bytes()

    resp = client.post(
        "/api/v1/analyze",
        data={"url": "https://login-portal.example.com/auth"},
        files={
            "html_file": ("page.html", html_bytes, "text/html"),
            "screenshot_file": ("shot.png", png_bytes, "image/png"),
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    aid = body["analysis_id"]
    assert body["analysis_mode"] == "full_multimodal"
    assert body["fusion"]["available"] is True
    assert body["fusion"]["model_score"] is not None
    assert body["decision"] in {"ALLOW", "WARN", "SIMULATE_BLOCK"}
    assert body["has_screenshot"] is True
    assert body["has_html"] is True
    assert len(body["explanations"]["url"]) > 0
    assert len(body["explanations"]["html"]) > 0
    assert len(body["explanations"]["visual"]) > 0

    # Detail + screenshot streaming
    detail = client.get(f"/api/v1/history/{aid}")
    assert detail.status_code == 200
    assert detail.json()["analysis_id"] == aid

    shot = client.get(f"/api/v1/history/{aid}/screenshot")
    assert shot.status_code == 200
    assert shot.content.startswith(b"\x89PNG")

    # History search & filter
    hist = client.get("/api/v1/history", params={"q": "login-portal", "analysis_mode": "full_multimodal"})
    assert hist.status_code == 200
    assert hist.json()["total"] == 1

    # PDF Report generation
    pdf_resp = client.get(f"/api/v1/reports/{aid}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-1.")

    reports_list = client.get("/api/v1/reports")
    assert reports_list.status_code == 200
    assert len(reports_list.json()) == 1


def test_url_only_and_partial_route_to_review_queue_and_triage(client: TestClient):
    r_url = client.post("/api/v1/analyze", data={"url": "https://example.org/account"})
    assert r_url.status_code == 201
    d_url = r_url.json()
    assert d_url["analysis_mode"] == "url_only"
    assert d_url["decision"] == "REVIEW_REQUIRED"
    assert d_url["fusion"]["available"] is False

    r_partial = client.post(
        "/api/v1/analyze",
        data={"url": "https://example.org/partial"},
        files={"html_file": ("doc.html", b"<html><body>Hello</body></html>", "text/html")},
    )
    assert r_partial.status_code == 201
    d_partial = r_partial.json()
    assert d_partial["analysis_mode"] == "partial_multimodal"
    assert d_partial["decision"] == "REVIEW_REQUIRED"

    # Review queue contains both items
    rq = client.get("/api/v1/review-queue")
    assert rq.status_code == 200
    assert len(rq.json()) == 2

    # Update review notes without changing model decision
    aid = d_url["analysis_id"]
    upd = client.patch(
        f"/api/v1/review-queue/{aid}",
        json={"review_status": "confirmed_benign", "reviewer_notes": "Verified legitimate domain."},
    )
    assert upd.status_code == 200
    assert upd.json()["review_status"] == "confirmed_benign"

    detail = client.get(f"/api/v1/history/{aid}")
    assert detail.json()["decision"] == "REVIEW_REQUIRED"

    # CSV export
    csv_resp = client.get("/api/v1/review-queue", params={"export": "csv"})
    assert csv_resp.status_code == 200
    assert "confirmed_benign" in csv_resp.text


def test_invalid_inputs_and_uploads_rejected_safely(client: TestClient):
    # Invalid URL
    bad_url = client.post("/api/v1/analyze", data={"url": "javascript:alert(1)"})
    assert bad_url.status_code == 422

    # Corrupt image
    bad_img = client.post(
        "/api/v1/analyze",
        data={"url": "https://example.com"},
        files={"screenshot_file": ("bad.png", b"not-a-png", "image/png")},
    )
    assert bad_img.status_code == 422

    # Binary disguised as HTML
    bad_html = client.post(
        "/api/v1/analyze",
        data={"url": "https://example.com"},
        files={"html_file": ("fake.html", _make_png_bytes(), "text/html")},
    )
    assert bad_html.status_code == 422


def test_models_metrics_robustness_dataset_and_overview(client: TestClient):
    models = client.get("/api/v1/models")
    assert models.status_code == 200
    model_ids = {m["model_id"] for m in models.json()}
    assert {"url_xgboost_mmllm", "html_rf_mmllm", "visual_rf_mmllm"}.issubset(model_ids)

    one_model = client.get("/api/v1/models/url_xgboost_mmllm")
    assert one_model.status_code == 200
    assert one_model.json()["feature_count"] == 30

    metrics = client.get("/api/v1/metrics")
    assert metrics.status_code == 200
    m_body = metrics.json()
    assert m_body["late_fusion_threshold"] == 0.39
    assert len(m_body["models"]) == 7

    rob = client.get("/api/v1/robustness")
    assert rob.status_code == 200
    assert rob.json()["shared_misses_count"] == 4

    ds = client.get("/api/v1/dataset-insights")
    assert ds.status_code == 200
    assert ds.json()["feature_counts"]["total"] == 88

    ov = client.get("/api/v1/overview")
    assert ov.status_code == 200
    assert ov.json()["total_analyses"] == 0


def test_database_unavailable_handled_safely(tmp_path: Path):
    settings = Settings(
        project_root=PROJECT_ROOT,
        database_url="postgresql+psycopg://invalid:invalid@127.0.0.1:59999/nonexistent?connect_timeout=1",
        app_storage_dir=tmp_path / "storage",
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        r = tc.get("/ready")
        assert r.status_code == 503
        assert r.json()["database_connected"] is False

        hist = tc.get("/api/v1/history")
        assert hist.status_code == 503
        assert "unavailable" in hist.json()["detail"].lower()


def test_analyze_rate_limit_returns_429(tmp_path: Path):
    settings = Settings(
        project_root=PROJECT_ROOT,
        database_url=f"sqlite:///{(tmp_path / 'rate.db').as_posix()}",
        app_storage_dir=tmp_path / "storage",
        analyze_rate_limit_per_minute=2,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        r1 = tc.post("/api/v1/analyze", data={"url": "https://example.org/a"})
        r2 = tc.post("/api/v1/analyze", data={"url": "https://example.org/b"})
        r3 = tc.post("/api/v1/analyze", data={"url": "https://example.org/c"})
        assert r1.status_code == 201
        assert r2.status_code == 201
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers


def test_review_queue_requires_analyst_key_when_configured(tmp_path: Path):
    settings = Settings(
        project_root=PROJECT_ROOT,
        database_url=f"sqlite:///{(tmp_path / 'auth.db').as_posix()}",
        app_storage_dir=tmp_path / "storage",
        analyst_api_key="secret-triage-token",
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        scan = tc.post("/api/v1/analyze", data={"url": "https://example.org/need-review"})
        assert scan.status_code == 201
        aid = scan.json()["analysis_id"]

        unauth = tc.patch(
            f"/api/v1/review-queue/{aid}",
            json={"review_status": "in_review", "reviewer_notes": "Checking"},
        )
        assert unauth.status_code == 401

        wrong = tc.patch(
            f"/api/v1/review-queue/{aid}",
            headers={"X-Analyst-Key": "wrong-key"},
            json={"review_status": "in_review", "reviewer_notes": "Checking"},
        )
        assert wrong.status_code == 401

        ok = tc.patch(
            f"/api/v1/review-queue/{aid}",
            headers={"X-Analyst-Key": "secret-triage-token"},
            json={"review_status": "confirmed_suspicious", "reviewer_notes": "Verified."},
        )
        assert ok.status_code == 200
        assert ok.json()["review_status"] == "confirmed_suspicious"
