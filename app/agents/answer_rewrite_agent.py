"""
Answer Rewrite Agent — "Show me a stronger version of my answer".

Takes ONE answer the student gave and rewrites it in STAR format
(Situation, Task, Action, Result) so they can see how the same material
sounds when it is structured.

Why this is more careful than "ask the LLM to improve it":

  * A small local model loves to invent impressive-sounding facts
    ("improved accuracy by 30% at my internship"). On a practice platform
    that is actively harmful: the student might memorise a made-up story.
    So the prompt forbids new facts, tells the model to leave a
    [bracketed prompt] wherever the student's answer has nothing to say
    for a STAR part, and code then double-checks: any number in the
    rewrite that is not in the student's own answer (or the question) is
    replaced by "[add figure]".
  * The points the evaluator flagged as missing are passed in only as hints
    for those bracketed prompts, never as facts.

Output is stored on the turn (InterviewTurn.star_answer) as JSON so the
student sees it again on reload and in the PDF / shared report.
"""

import re
from typing import List, Optional

from .local_llm import generate_json, LocalLLMError

MAX_TOKENS = 450
MIN_WORDS = 8          # below this there is nothing real to restructure
MAX_PART_CHARS = 420

PROMPT_TEMPLATE = """You are a supportive interview coach helping a student improve ONE practice answer.
Rewrite the student's answer in STAR format: Situation, Task, Action, Result.

STRICT RULES
1. Use ONLY facts, tools, projects, numbers and names that appear in the student's answer. NEVER invent employers, metrics, percentages, team sizes or outcomes.
2. If the student's answer has nothing for one of the four parts, write a short bracketed prompt in its place telling them what to add, for example "[Add the result: what changed, ideally with a number]". Do not make something up to fill the gap.
3. Write in first person ("I"), the way the student would say it aloud: clear, confident, plain words. Remove filler and hedging ("maybe", "I think", "kind of").
4. Each part is 1-2 sentences.
{kind_note}
Job role: {job_role}
Question: {question_text}

Student's answer:
\"\"\"
{answer_text}
\"\"\"
{missing_block}
Return a JSON object with exactly these keys:
- "situation": the context
- "task": the goal, responsibility or problem to solve
- "action": what the student did (or would do), step by step, naming the specific tools or methods they mentioned
- "result": the outcome, or what they learned / why it works
- "tip": ONE short sentence (max 25 words) naming the single biggest change that makes this version stronger

Respond with JSON only. No explanation, no markdown fences."""

BEHAVIORAL_NOTE = "\nThis is a behavioral/situational question, so use classic STAR.\n"
TECHNICAL_NOTE = (
    "\nThis is a technical question, so read STAR this way: Situation = the context or problem, "
    "Task = the goal or constraint, Action = the approach, tools and steps, "
    "Result = the outcome, trade-off or why it works.\n"
)

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?%?")
_BRACKET = re.compile(r"\[[^\]]*\]")


def _clean(value, limit: int = MAX_PART_CHARS) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit].strip()


def _strip_invented_numbers(part: str, allowed: set) -> str:
    """Replace any number that is not in the student's own answer / question
    with a placeholder (numbers inside [brackets] are the model's prompts, left alone)."""
    pieces = re.split(r"(\[[^\]]*\])", part)
    for i, piece in enumerate(pieces):
        if piece.startswith("["):
            continue
        pieces[i] = _NUMBER.sub(lambda m: m.group(0) if m.group(0).rstrip("%") in allowed else "[add figure]", piece)
    return "".join(pieces)


def _numbers_in(text: str) -> set:
    return {m.rstrip("%") for m in _NUMBER.findall(text or "")}


def rewrite_star(job_role: str, question_text: str, answer_text: str,
                 interview_type: str = "technical", category: str = "resume_role",
                 missing: Optional[List[str]] = None) -> dict:
    """
    Returns {"situation", "task", "action", "result", "tip", "has_gaps"}.
    Raises ValueError if the answer is too short to rewrite, LocalLLMError if
    the local model is unavailable or returns nothing usable.
    """
    answer = (answer_text or "").strip()
    if len(answer.split()) < MIN_WORDS:
        raise ValueError("That answer is too short to rewrite. Add a few sentences first, then try again.")

    behavioral = interview_type == "hr" or category in ("behavioral", "situational")
    missing_block = ""
    if missing:
        hints = "\n".join(f"- {m}" for m in missing[:3])
        missing_block = (
            "\nA strong answer would also mention the points below. The student did NOT say them, "
            "so only use them as hints inside [bracketed prompts], never as facts:\n" + hints + "\n"
        )

    prompt = PROMPT_TEMPLATE.format(
        kind_note=BEHAVIORAL_NOTE if behavioral else TECHNICAL_NOTE,
        job_role=job_role,
        question_text=question_text,
        answer_text=answer[:3000],
        missing_block=missing_block,
    )
    raw = generate_json(prompt, temperature=0.3, max_tokens=MAX_TOKENS)

    allowed = _numbers_in(answer) | _numbers_in(question_text)
    parts = {}
    for key in ("situation", "task", "action", "result"):
        value = raw.get(key)
        if isinstance(value, list):
            value = " ".join(str(v) for v in value)
        parts[key] = _strip_invented_numbers(_clean(value), allowed)

    if not any(parts.values()):
        raise LocalLLMError("The model returned an empty rewrite. Please try again.")

    # A part the model left blank still deserves a prompt for the student.
    fallback = {
        "situation": "[Add the context: where or when did this happen?]",
        "task": "[Add your goal or responsibility here]",
        "action": "[Add what you did, step by step]",
        "result": "[Add the result: what changed, ideally with a number]",
    }
    for key, prompt_text in fallback.items():
        if not parts[key]:
            parts[key] = prompt_text

    parts["tip"] = _clean(raw.get("tip"), 200)
    parts["has_gaps"] = any(_BRACKET.search(parts[k]) for k in fallback)
    return parts
