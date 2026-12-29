"""Auto scene report (PDF) generated from job state + metrics."""
from __future__ import annotations

from pathlib import Path


def scene_report(job: dict, out_path: str | Path) -> str:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer,
                                    Table)
    from reportlab.lib.styles import getSampleStyleSheet

    ss = getSampleStyleSheet()
    story = [Paragraph(f"Digital Twin Report — {job.get('name', 'scene')}",
                       ss["Title"]), Spacer(1, 6 * mm)]
    metrics = job.get("metrics", {})
    rows = [["Field", "Value"],
            ["Job ID", job.get("id", "-")],
            ["Scene type", job.get("scene_type", "-")],
            ["Stage", job.get("stage", "-")],
            ["PSNR", str(metrics.get("psnr", "pending"))],
            ["SSIM", str(metrics.get("ssim", "pending"))],
            ["LPIPS", str(metrics.get("lpips", "pending"))],
            ["Footprint area (m2)", str(metrics.get("footprint_area_m2", "-"))]]
    quote = metrics.get("quote", {}).get("recommended") or {}
    if quote:
        rows.append(["GPU quote", f"{quote['gpu']} · {quote['minutes']} min "
                                  f"· ${quote['usd']}"])
    story.append(Table(rows, colWidths=[55 * mm, 115 * mm]))
    story += [Spacer(1, 6 * mm),
              Paragraph("Generated automatically by TwinEarth.ai. Every number "
                        "traces to the job decision log.", ss["Normal"])]
    SimpleDocTemplate(str(out_path), pagesize=A4).build(story)
    return str(out_path)
