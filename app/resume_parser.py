"""
Resume text extraction.

Pulls plain text out of an uploaded resume file so the Resume Analysis
Agent (app/agents/resume_analysis_agent.py) has something to feed the LLM.
Supports PDF, DOCX, and plain text — the three formats candidates
realistically upload.
"""

from pathlib import Path


class UnsupportedFileType(Exception):
    pass


def extract_text(filepath: str) -> str:
    ext = Path(filepath).suffix.lower()

    if ext == ".pdf":
        return _extract_pdf(filepath)
    elif ext == ".docx":
        return _extract_docx(filepath)
    elif ext in (".txt", ".md"):
        return Path(filepath).read_text(encoding="utf-8", errors="ignore")
    else:
        raise UnsupportedFileType(f"Unsupported resume file type: {ext}")


def _extract_pdf(filepath: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(filepath)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def _extract_docx(filepath: str) -> str:
    import docx

    doc = docx.Document(filepath)
    paragraphs = [p.text for p in doc.paragraphs]
    return "\n".join(paragraphs).strip()
