"""
Downloadable PDF analysis report generator using ReportLab.
Generates audit-grade PDF reports containing only verified model outputs,
SHAP attributions, and explicit scientific warnings/limitations.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.app.models.entities import Analysis


def _escape_pdf_text(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def generate_analysis_pdf_report(analysis: Analysis, reports_dir: Path) -> str:
    """
    Render a structured PDF report for a persisted Analysis record.
    Returns an opaque relative file reference inside reports_dir.
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch for ch in analysis.id if ch.isalnum() or ch in ("-", "_"))
    filename = f"report_{safe_id}_{uuid.uuid4().hex[:6]}.pdf"
    output_path = (reports_dir / filename).resolve()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"Phishing Analysis Report - {analysis.id}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#0f4c81"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.2,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    small_style = ParagraphStyle(
        "Small",
        parent=styles["Normal"],
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#475569"),
    )

    story: List[object] = []

    story.append(
        Paragraph("AI-Driven Multimodal Phishing Detection & Response System", title_style)
    )
    generated_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    story.append(
        Paragraph(
            f"Analysis Report | ID: {_escape_pdf_text(analysis.id)} | Generated: {generated_ts}",
            subtitle_style,
        )
    )

    # 1. Summary metadata table
    story.append(Paragraph("1. Scan Summary & Decision", h2_style))
    submitted_ts = analysis.created_at.strftime("%Y-%m-%d %H:%M:%S UTC") if analysis.created_at else "N/A"
    fused_str = (
        f"{analysis.final_model_score:.4f} (Risk Index: {analysis.risk_score:.2f} / 100)"
        if analysis.final_model_score is not None and analysis.risk_score is not None
        else "Not computed (incomplete modalities)"
    )

    summary_rows = [
        ["Analysis ID", analysis.id],
        ["Submitted URL", _escape_pdf_text(analysis.submitted_url[:140])],
        ["Submission Date", submitted_ts],
        ["Analysis Mode", analysis.analysis_mode],
        ["Model Version", analysis.model_version],
        ["Policy Version", analysis.policy_version],
        ["Decision", f"{analysis.decision} (Offline Simulation)"],
        ["Evidence Quality", analysis.evidence_quality],
        ["Weighted Late Fusion Score", fused_str],
    ]

    summary_table = Table(summary_rows, colWidths=[1.9 * inch, 5.1 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>Policy Rationale:</b> {_escape_pdf_text(analysis.rationale)}", body_style))

    # 2. Modality scores
    story.append(Paragraph("2. Modality Scores & Fusion Breakdown", h2_style))
    mod_rows = [["Modality", "Available", "Model Score", "Branch Threshold", "Fusion Weight", "Weighted Contrib."]]
    mod_map = {m.modality: m for m in analysis.modality_results}
    for mod in ("url", "html", "visual"):
        m = mod_map.get(mod)
        w = analysis.fusion_weights_json.get(mod)
        c = analysis.fusion_contributions_json.get(mod)
        if m and m.available and m.score is not None:
            mod_rows.append(
                [
                    mod.upper(),
                    "Yes",
                    f"{m.score:.4f}",
                    f"{m.threshold:.2f}" if m.threshold is not None else "N/A",
                    f"{w:.2f}" if w is not None else "N/A",
                    f"{c:.4f}" if c is not None else "Not fused",
                ]
            )
        else:
            mod_rows.append([mod.upper(), "No", "N/A", "N/A", f"{w:.2f}" if w is not None else "N/A", "Not fused"])

    mod_table = Table(
        mod_rows,
        colWidths=[0.9 * inch, 0.9 * inch, 1.2 * inch, 1.3 * inch, 1.2 * inch, 1.5 * inch],
    )
    mod_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f4c81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(mod_table)

    # 3. SHAP Explanations per modality
    story.append(Paragraph("3. Features Contributing to Each Model Prediction (TreeSHAP)", h2_style))
    story.append(
        Paragraph(
            "Note: Attributions reflect each isolated unimodal model's probability-space TreeSHAP values, "
            "not causal proof of malicious intent.",
            small_style,
        )
    )
    story.append(Spacer(1, 4))

    for mod in ("url", "html", "visual"):
        mod_exps = sorted(
            [e for e in analysis.explanations if e.modality == mod],
            key=lambda x: x.rank,
        )
        m_obj = mod_map.get(mod)
        if not m_obj or not m_obj.available:
            story.append(Paragraph(f"<b>{mod.upper()} Branch:</b> Not submitted.", small_style))
            continue
        if not mod_exps:
            note = m_obj.explanation_note or "Explanations unavailable for this branch."
            story.append(Paragraph(f"<b>{mod.upper()} Branch:</b> {_escape_pdf_text(note)}", small_style))
            continue

        story.append(Paragraph(f"<b>{mod.upper()} Branch Top Features:</b>", body_style))
        exp_rows = [["Rank", "Feature", "Value", "SHAP Contribution", "Direction"]]
        for e in mod_exps[:6]:
            val_str = f"{e.feature_value:.4g}" if e.feature_value is not None else "NaN"
            exp_rows.append(
                [
                    str(e.rank),
                    e.feature_name,
                    val_str,
                    f"{e.contribution:+.5f}",
                    e.direction.replace("_", " "),
                ]
            )
        exp_table = Table(
            exp_rows,
            colWidths=[0.55 * inch, 2.25 * inch, 1.0 * inch, 1.35 * inch, 1.85 * inch],
        )
        exp_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(exp_table)
        story.append(Spacer(1, 6))

    # 4. Limitations & Warnings
    story.append(Paragraph("4. Scientific Limitations & Warnings", h2_style))
    for w in analysis.warnings_json or []:
        story.append(Paragraph(f"&bull; {_escape_pdf_text(str(w))}", small_style))
    story.append(
        Paragraph(
            "&bull; Audited MMLLM HTML limitation: 17 of 25 HTML features exhibited zero variance in benchmark training "
            "splits due to text-summary inputs; HTML predictions primarily reflect document volume.",
            small_style,
        )
    )

    doc.build(story)
    return filename
