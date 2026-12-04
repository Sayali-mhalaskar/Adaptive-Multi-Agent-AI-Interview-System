"""
Answer Suggestion Agent — "Suggestions to improve my answer".

Takes ONE answer the student gave and returns 2-4 short, practical
suggestions for making it better. There is no fixed answer format (no STAR
or any other template): factual / technical questions ("difference between a
list comprehension and a loop") are judged on correctness and completeness,
so the suggestions say what to fix, add or tighten, whatever the question type.

Guard rails for a small local model:

  * Suggestions are advice about WHAT to say. They must not invent
    personal experience, employers, projects or numbers on the student's
    behalf, so the prompt forbids it.
  * The points the evaluator flagged as missing are passed in as hints
    (they are what a good answer would still cover).

Output is stored on the turn (InterviewTurn.suggestions) as JSON
{"suggestions": [str, ...]} so the student sees it again on reload and in
the PDF / shared report.
"""

import re
from typing import List, Optional

from .local_llm import generate_json, LocalLLMError

MAX_TOKENS = 300
MIN_WORDS = 8            # below this there is nothing to give feedback on
MAX_ITEMS = 4
MAX_ITEM_CHARS = 280

PROMPT_TEMPLATE = """You are a supportive interview coach. A student gave ONE practice answer. Give short, practical suggestions to improve it.

RULES
1. Give 2 to 4 suggestions. Each is ONE sentence, plain words, addressed to the student ("Mention...", "Add an example of...", "Clarify that...").
2. Judge the answer by what the question needs. For a factual or technical question, focus on correctness and completeness: fix anything wrong, name important points the answer missed, and suggest a short example if it would help. Do NOT ask for a story, a "situation" or a "result".
3. For a behavioral or situational question, you may suggest adding a real example, the student's own actions, or what they learned. Do not force any fixed format.
4. Never invent facts about the student (employers, projects, numbers, achievements). Suggest what to cover; do not write it as if it happened to them.
5. Do not rewrite the whole answer. Do not repeat the question. Do not praise at length.
{kind_note}
Job role: {job_role}
Question: {question_text}

Student's answer:
\"\"\"
{answer_text}
\"\"\"
{missing_block}
Return a JSON object with exactly this key:
- "suggestions": a list of 2 to 4 short strings

Respond with JSON only. No explanation, no markdown fences."""

BEHAVIORAL_NOTE = "\nThis is a behavioral/situational question.\n"
TECHNICAL_NOTE = "\nThis is a technical/factual question.\n"


def _clean(value, limit: int = MAX_ITEM_CHARS) -> str:
    text = " ".join(str(value or "").split())
    text = re.sub(r"^[-*\u2022\d.)\s]+", "", text)   # strip bullets / numbering the model may add
    return text[:limit].strip()


def suggest_improvements(job_role: str, question_text: str, answer_text: str,
                         interview_type: str = "technical", category: str = "resume_role",
                         missing: Optional[List[str]] = None) -> dict:
    """
    Returns {"suggestions": [str, ...]}.
    Raises ValueError if the answer is too short to give feedback on,
    LocalLLMError if the local model is unavailable or returns nothing usable.
    """
    answer = (answer_text or "").strip()
    if len(answer.split()) < MIN_WORDS:
        raise ValueError("That answer is too short for suggestions. Add a few sentences first, then try again.")

    behavioral = interview_type == "hr" or category in ("behavioral", "situational")
    missing_block = ""
    if missing:
        hints = "\n".join(f"- {m}" for m in missing[:3])
        missing_block = ("\nA strong answer would also cover the points below. The student did NOT mention them, "
                         "so use them as the basis for suggestions:\n" + hints + "\n")

    prompt = PROMPT_TEMPLATE.format(
        kind_note=BEHAVIORAL_NOTE if behavioral else TECHNICAL_NOTE,
        job_role=job_role,
        question_text=question_text,
        answer_text=answer[:3000],
        missing_block=missing_block,
    )
    raw = generate_json(prompt, temperature=0.3, max_tokens=MAX_TOKENS)

    items = raw.get("suggestions")
    if isinstance(items, str):
        items = [items]
    if not isinstance(items, list):
        items = []
    cleaned = [c for c in (_clean(i) for i in items) if c][:MAX_ITEMS]

    if not cleaned:
        raise LocalLLMError("The model returned no suggestions. Please try again.")
    return {"suggestions": cleaned}
