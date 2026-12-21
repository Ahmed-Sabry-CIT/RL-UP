"""Shared ReportLab utilities for generating clean, publication-grade PDF reports."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0D3B66")
TEAL = colors.HexColor("#1B5E20")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
ACCENT_BG = colors.HexColor("#E8F0FE")


def build_styles():
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "DocTitle", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=18, leading=23, textColor=NAVY, alignment=TA_CENTER, spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "DocSubtitle", parent=base["Normal"], fontName="Helvetica-Oblique",
            fontSize=11.5, leading=15, textColor=SLATE, alignment=TA_CENTER, spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Helvetica-Bold",
            fontSize=13, leading=16, textColor=NAVY, spaceBefore=10, spaceAfter=4,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=10.8, leading=13.5, textColor=TEAL, spaceBefore=7, spaceAfter=3,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.3, leading=13.0, textColor=colors.HexColor("#1E293B"),
            alignment=TA_JUSTIFY, spaceAfter=4.5,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.1, leading=12.6, textColor=colors.HexColor("#1E293B"),
            leftIndent=14, firstLineIndent=-8, spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontName="Helvetica-Oblique",
            fontSize=8.2, leading=10.5, textColor=SLATE, alignment=TA_CENTER, spaceAfter=8,
        ),
        "code": ParagraphStyle(
            "CodeBlock", parent=base["Code"], fontName="Courier",
            fontSize=7.4, leading=9.2, textColor=colors.HexColor("#0F172A"),
            backColor=LIGHT_BG, borderPadding=5, spaceAfter=6,
        ),
        "meta": ParagraphStyle(
            "Meta", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=13.5, textColor=SLATE, alignment=TA_CENTER, spaceAfter=4,
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.0, leading=10.2, textColor=colors.HexColor("#1E293B"),
        ),
        "cell_bold": ParagraphStyle(
            "CellBold", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=8.0, leading=10.2, textColor=colors.white,
        ),
    }
    return styles


def make_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float] | None = None,
    styles: dict | None = None,
) -> Table:
    st = styles or build_styles()
    data = [[Paragraph(str(h), st["cell_bold"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(c), st["cell"]) for c in row])
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def make_image_block(path: Path, caption: str, max_width: float = 16.5 * cm, max_height: float = 10.0 * cm, styles=None):
    st = styles or build_styles()
    if not path.is_file():
        return Paragraph(f"[Missing image: {path.name}]", st["caption"])
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    scale = min(max_width / w, max_height / h)
    img = Image(str(path), width=w * scale, height=h * scale)
    return KeepTogether([img, Spacer(1, 3), Paragraph(caption, st["caption"])])


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE)
    canvas.drawRightString(A4[0] - 1.7 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.drawString(1.7 * cm, 1.1 * cm, "Helwan National University — RL Project (Idea #4: Joint FS & Adaptive DA)")
    canvas.restoreState()


def build_pdf(output_path: Path, story: list, *, margin_cm: float = 1.7) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=margin_cm * cm,
        rightMargin=margin_cm * cm,
        topMargin=margin_cm * cm,
        bottomMargin=1.8 * cm,
    )
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    return output_path
