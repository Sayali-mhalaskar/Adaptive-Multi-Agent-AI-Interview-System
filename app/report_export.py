"""
Report export: one data builder shared by the PDF download and the public
share page, plus the PDF renderer (reportlab).

    build_view(session, student_name)  -> plain dict (no ORM objects)
    render_pdf(view)                   -> bytes

Both the PDF and /r/<token> page are produced from the same view dict, so
they can never drift apart. Nothing here talks to the LLM: it only lays out
what the interview already stored (scores, feedback, report, answer suggestions).
"""

import io
import json
import os
from datetime import datetime
from typing import List, Optional
from xml.sax.saxutils import escape

from .agents import coding_agent

READINESS_LABELS = {
    "ready": "Interview-ready",
    "close to ready": "Almost there",
    "needs some practice": "Building up",
    "needs significant practice": "Just getting started",
}
READINESS_CLASS = {
    "ready": "ready", "close to ready": "close",
    "needs some practice": "some", "needs significant practice": "significant",
}
CATEGORY_LABELS = {
    "resume_role": "Resume + role", "behavioral": "Behavioral", "situational": "Situational",
    "topic": "Topic", "case": "Case study", "domain": "Job domain", "coding": "Practical question",
}
DISCLAIMER = ("Practice report. Scores and labels are guidance for the student's own improvement. "
              "They are not a hiring, screening or ranking assessment.")
DIFF_RANK = {"easy": 1, "medium": 2, "hard": 3}


# ---------------------------------------------------------------------------
# View model
# ---------------------------------------------------------------------------

def _score_labels(turn, interview_type: str) -> list:
    if turn.category == "coding":
        names = ("Correctness", "Code quality", "Edge cases")
    else:
        names = ("Content" if interview_type == "hr" else "Technical", "Communication", "Confidence")
    vals = (turn.score_technical, turn.score_communication, turn.score_confidence)
    rows = [(n, v) for n, v in zip(names, vals) if v is not None]
    if turn.category != "coding" and getattr(turn, "score_face", None) is not None:
        rows.append(("Expression", turn.score_face))
    return rows


def _parse_json(text: Optional[str]):
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def build_view(session, student_name: str) -> dict:
    report = _parse_json(session.report_json) or {}
    readiness = report.get("readiness", "")
    when = session.ended_at or session.started_at or datetime.utcnow()
    itype = session.interview_type

    turns, journey = [], []
    answered = [t for t in sorted(session.turns, key=lambda t: t.sequence) if t.answer_text is not None]
    for n, t in enumerate(answered, start=1):
        is_coding = t.category == "coding"
        code = explanation = None
        answer = t.answer_text
        if is_coding:
            code, explanation = coding_agent.split_submission(t.answer_text)
            answer = None
        turns.append({
            "n": n,
            "question": t.question_text,
            "skill": t.skill,
            "difficulty": t.difficulty,
            "category_label": CATEGORY_LABELS.get(t.category, ""),
            "is_followup": bool(t.is_followup),
            "is_stretch": bool(t.is_stretch),
            "is_coding": is_coding,
            "answer": answer,
            "code": code,
            "explanation": explanation,
            "scores": _score_labels(t, itype),
            "overall": t.overall_score,
            "feedback": t.eval_feedback,
            "unscored": t.overall_score is None,
            "suggestions": (_parse_json(t.suggestions) or {}).get("suggestions") if not is_coding else None,
        })
        if not is_coding:
            journey.append({"n": n, "difficulty": t.difficulty, "score": t.overall_score,
                            "followup": bool(t.is_followup), "stretch": bool(t.is_stretch)})

    avgs = report.get("averages") or {}
    averages = [(label, avgs.get(key)) for key, label in
                (("technical", "Technical" if itype != "hr" else "Content"),
                 ("communication", "Communication"), ("confidence", "Confidence"),
                 ("expression", "Expression"), ("overall", "Overall"))
                if avgs.get(key) is not None]

    return {
        "student": student_name,
        "first_name": (student_name or "Student").split()[0],
        "job_role": session.job_role,
        "interview_type": "HR" if itype == "hr" else "Technical",
        "level": session.level,
        "date": when.strftime("%d %b %Y"),
        "end_reason": session.end_reason or "",
        "readiness": readiness,
        "readiness_label": READINESS_LABELS.get(readiness, readiness),
        "readiness_class": READINESS_CLASS.get(readiness, "significant"),
        "averages": averages,
        "summary": report.get("summary", ""),
        "strengths": report.get("strengths") or [],
        "weaknesses": report.get("weaknesses") or [],
        "recommendation": report.get("recommendation", ""),
        "journey": journey,
        "turns": turns,
        "disclaimer": DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------

_FONT_SETS = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
]
_fonts = None   # (regular, bold, unicode_ok)


def _setup_fonts():
    """Prefer a real TrueType font (handles accents and most symbols); fall back to
    built-in Helvetica, in which case text is squeezed into Latin-1 by _t()."""
    global _fonts
    if _fonts:
        return _fonts
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.fonts import addMapping
    for regular, bold in _FONT_SETS:
        if os.path.exists(regular) and os.path.exists(bold):
            try:
                pdfmetrics.registerFont(TTFont("ReportFont", regular))
                pdfmetrics.registerFont(TTFont("ReportFont-Bold", bold))
                pdfmetrics.registerFontFamily("ReportFont", normal="ReportFont", bold="ReportFont-Bold",
                                              italic="ReportFont", boldItalic="ReportFont-Bold")
                _fonts = ("ReportFont", "ReportFont-Bold", True)
                return _fonts
            except Exception:
                continue
    _fonts = ("Helvetica", "Helvetica-Bold", False)
    return _fonts


def _t(text, multiline: bool = True) -> str:
    """Make arbitrary student text safe for a reportlab Paragraph."""
    _, _, unicode_ok = _setup_fonts()
    s = str(text or "")
    if not unicode_ok:
        s = s.encode("cp1252", "replace").decode("cp1252")
    s = escape(s)
    return s.replace("\n", "<br/>") if multiline else s


def _latin1(text: str) -> str:
    return str(text or "").encode("latin-1", "replace").decode("latin-1")


def render_pdf(view: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.graphics.shapes import Drawing, Rect, String, Line
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                    KeepTogether, HRFlowable, Preformatted)

    font, bold, _ = _setup_fonts()
    TEAL, INK, MUTED = colors.HexColor("#0f6b62"), colors.HexColor("#0f1420"), colors.HexColor("#444c5e")
    LINE, SOFT = colors.HexColor("#d3d9e5"), colors.HexColor("#f3f5f9")
    DIFF_COLORS = {"easy": colors.HexColor("#0f6b62"), "medium": colors.HexColor("#d98a1b"),
                   "hard": colors.HexColor("#b3261e")}
    READY_COLORS = {"ready": "#0f6b62", "close": "#2f6f9f", "some": "#a8631a", "significant": "#b3261e"}

    def style(name, **kw):
        base = dict(fontName=font, fontSize=10, leading=14, textColor=INK, alignment=TA_LEFT)
        base.update(kw)
        return ParagraphStyle(name, **base)

    s_title = style("title", fontName=bold, fontSize=20, leading=24, textColor=TEAL)
    s_sub = style("sub", fontSize=10, textColor=MUTED)
    s_h2 = style("h2", fontName=bold, fontSize=12.5, leading=16, spaceBefore=12, spaceAfter=4, textColor=TEAL)
    s_body = style("body")
    s_small = style("small", fontSize=8.5, leading=11.5, textColor=MUTED)
    s_label = style("label", fontName=bold, fontSize=8.5, leading=11, textColor=MUTED)
    s_bullet = style("bullet", leftIndent=12, bulletIndent=2, spaceAfter=2)
    s_q = style("q", fontName=bold, fontSize=10.5, leading=14.5)
    s_answer = style("answer", backColor=SOFT, borderPadding=(5, 6, 5, 6), borderColor=LINE, borderWidth=0.5,
                     leftIndent=6, rightIndent=6, spaceBefore=6, spaceAfter=8)
    s_fb = style("fb", fontSize=9.5, leading=13.5)
    s_sugg = style("sugg", backColor=colors.HexColor("#eaf4f2"), borderPadding=(5, 6, 5, 6),
                   borderColor=colors.HexColor("#b9d9d3"), borderWidth=0.5, leftIndent=6, rightIndent=6,
                   spaceBefore=8, spaceAfter=6, fontSize=9.5, leading=13.5)
    s_code = ParagraphStyle("code", fontName="Courier", fontSize=8, leading=10, backColor=SOFT,
                            borderPadding=4, borderColor=LINE, borderWidth=0.5, leftIndent=4, rightIndent=4,
                            spaceBefore=6, spaceAfter=8)

    story: list = []
    story.append(Paragraph("Interview Practice Report", s_title))
    story.append(Spacer(1, 3))
    meta = " | ".join(x for x in (view["student"], view["job_role"],
                                  f'{view["interview_type"]} interview, {view["level"]} level', view["date"]) if x)
    story.append(Paragraph(_t(meta, False), s_sub))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.2, color=TEAL, spaceAfter=8))

    if view["readiness_label"]:
        colour = READY_COLORS.get(view["readiness_class"], "#444c5e")
        story.append(Paragraph(f'<font name="{bold}" color="{colour}" size="12">{_t(view["readiness_label"], False)}</font>',
                               s_body))
        story.append(Spacer(1, 4))

    if view["averages"]:
        cells = [[Paragraph(f'<font name="{bold}" size="15">{v}</font><br/><font size="8.5" color="#444c5e">{_t(k, False)}</font>',
                            style("avg", leading=17)) for k, v in view["averages"]]]
        tbl = Table(cells, colWidths=[(174 * mm) / len(cells[0])] * len(cells[0]))
        tbl.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.5, LINE),
                                 ("BACKGROUND", (0, 0), (-1, -1), SOFT), ("TOPPADDING", (0, 0), (-1, -1), 7),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
        story.append(tbl)

    # Difficulty journey: how the interview adapted to the student's answers.
    if view["journey"]:
        story.append(Paragraph("How the difficulty adapted", s_h2))
        j = view["journey"]
        width, height = 174 * mm, 74
        d = Drawing(width, height)
        slot = width / max(len(j), 1)
        bar_w = min(26.0, slot * 0.55)
        base_y = 18
        for i, item in enumerate(j):
            rank = DIFF_RANK.get(item["difficulty"], 2)
            h = 10 + rank * 12
            x = i * slot + (slot - bar_w) / 2
            d.add(Rect(x, base_y, bar_w, h, fillColor=DIFF_COLORS.get(item["difficulty"], TEAL), strokeColor=None))
            score = "-" if item["score"] is None else str(item["score"])
            d.add(String(x + bar_w / 2, base_y + h + 4, score, fontName=bold, fontSize=8.5, textAnchor="middle",
                         fillColor=INK))
            d.add(String(x + bar_w / 2, base_y - 9, f'Q{item["n"]}', fontName=font, fontSize=8, textAnchor="middle",
                         fillColor=MUTED))
        d.add(Line(0, base_y, width, base_y, strokeColor=LINE, strokeWidth=0.6))
        story.append(d)
        story.append(Paragraph("Bar height shows question difficulty (short = easy, tall = hard); the number above each "
                               "bar is your score for that answer.", s_small))

    if view["summary"]:
        story.append(Paragraph("Summary", s_h2))
        story.append(Paragraph(_t(view["summary"]), s_body))
    if view["strengths"]:
        story.append(Paragraph("Strengths", s_h2))
        for item in view["strengths"]:
            story.append(Paragraph(_t(item), s_bullet, bulletText="\u2022" if _setup_fonts()[2] else "-"))
    if view["weaknesses"]:
        story.append(Paragraph("Next steps to work on", s_h2))
        for item in view["weaknesses"]:
            story.append(Paragraph(_t(item), s_bullet, bulletText="\u2022" if _setup_fonts()[2] else "-"))
    if view["recommendation"]:
        story.append(Paragraph("What to practise next", s_h2))
        story.append(Paragraph(_t(view["recommendation"]), s_body))

    if view["turns"]:
        story.append(Paragraph("Your answers and feedback", s_h2))
    for t in view["turns"]:
        tags = [t["skill"], t["difficulty"]]
        if t["category_label"]:
            tags.append(t["category_label"])
        if t["is_followup"]:
            tags.append("follow-up")
        if t["is_stretch"]:
            tags.append("stretch")
        score = f'  |  {t["overall"]}/10' if t["overall"] is not None else ""
        head = [Paragraph(f'<font name="{bold}" color="#0f6b62">Question {t["n"]}</font>'
                          f'<font color="#444c5e" size="8.5">   {_t(" | ".join(tags), False)}{score}</font>', s_body),
                Paragraph(_t(t["question"]), s_q)]
        story.append(KeepTogether(head))

        if t["is_coding"]:
            code = "\n".join((t["code"] or "").splitlines()[:30])
            story.append(Preformatted(_latin1(code), s_code, maxLineLength=95))
            if t["explanation"]:
                story.append(Paragraph(f'<font name="{bold}">Explanation:</font> {_t(t["explanation"])}', s_answer))
        elif t["answer"]:
            story.append(Paragraph(f'<font name="{bold}" size="8.5" color="#444c5e">YOUR ANSWER</font><br/>{_t(t["answer"])}',
                                   s_answer))

        if t["scores"]:
            line = "    ".join(f'{_t(k, False)} <font name="{bold}">{v}/10</font>' for k, v in t["scores"])
            if t["overall"] is not None:
                line += f'    Overall <font name="{bold}">{t["overall"]}/10</font>'
            story.append(Paragraph(line, s_small))
            story.append(Spacer(1, 3))
        if t["feedback"]:
            story.append(Paragraph(_t(t["feedback"]), s_fb))
        elif t["unscored"]:
            story.append(Paragraph("<i>Not scored (the local model was unavailable).</i>", s_small))

        suggestions = t["suggestions"]
        if suggestions:
            items = "".join(f'&bull; {_t(item, False)}<br/>' for item in suggestions)
            story.append(Paragraph(f'<font name="{bold}" size="8.5" color="#0f6b62">SUGGESTIONS TO IMPROVE THIS ANSWER</font><br/>{items}',
                                   s_sugg))
        story.append(Spacer(1, 10))

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont(font, 7.5)
        canvas.setFillColor(MUTED)
        text = _latin1(view["disclaimer"])
        cut = text.rfind(" ", 0, 95) if len(text) > 95 else len(text)
        canvas.drawString(18 * mm, 11 * mm, text[:cut])
        if cut < len(text):
            canvas.drawString(18 * mm, 7.5 * mm, text[cut:].strip())
        canvas.drawRightString(A4[0] - 18 * mm, 7.5 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title="Interview Practice Report", author="Interview Practice")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
