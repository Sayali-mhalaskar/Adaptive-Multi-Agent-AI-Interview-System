"""
Session / Proctoring Agent (slide 7: "Manages timing & flow — Rule-based
(no LLM)").

Deliberately has zero LLM/embedding calls — it's pure control-flow logic,
matching the spec. Its only job is deciding whether the interview
continues or ends, and enforcing simple limits (max questions, optional
overall time budget). Stage 5+ would extend this with actual
proctoring signals (tab-switch detection, webcam checks, etc. — out of
scope here).
"""

from datetime import datetime, timedelta

DEFAULT_MAX_QUESTIONS = 5
DEFAULT_SESSION_MINUTES = 30


def should_continue(
    questions_asked: int,
    started_at: datetime,
    max_questions: int = DEFAULT_MAX_QUESTIONS,
    session_minutes: int = DEFAULT_SESSION_MINUTES,
) -> tuple[bool, str]:
    """Returns (continue: bool, reason: str)."""
    if questions_asked >= max_questions:
        return False, f"Reached the {max_questions}-question limit for this session."

    elapsed = datetime.utcnow() - started_at
    if elapsed > timedelta(minutes=session_minutes):
        return False, f"Session time limit of {session_minutes} minutes reached."

    return True, "ok"


# ---------------------------------------------------------------------------
# Follow-up decision (rule-based, like the rest of this agent)
# ---------------------------------------------------------------------------

MIN_WORDS_FOR_FOLLOWUP = 15
MIN_SCORE_FOR_FOLLOWUP = 4


def should_follow_up(
    enabled: bool,
    last_was_followup: bool,
    answer_text: str,
    overall_score,
    has_material: bool,
    followups_asked: int,
    max_questions: int,
) -> bool:
    """
    Ask a follow-up on the answer just given only when it will help, never
    to pile pressure on a struggling candidate:

      * the candidate enabled follow-ups, and the previous question was not
        itself a follow-up (one follow-up per main question, no chains);
      * the answer had substance: >= 15 words, not "I don't know", and
        (if already scored) at least 4 — a weak/blank answer just moves on to the next
        topic instead of drilling into it;
      * there is something to probe (points the answer made, or key points
        it left out) — otherwise the evaluator had nothing to build on;
      * follow-ups stay at most ~1/3 of the interview, so main-question
        coverage (and comparability between candidates) is preserved.
    """
    if not enabled or last_was_followup or not has_material:
        return False
    text = (answer_text or "").lower()
    if len(text.split()) < MIN_WORDS_FOR_FOLLOWUP:
        return False
    if any(g in text for g in ("i don't know", "i dont know", "no idea", "no clue")):
        return False
    # Answers are scored at report time, so during the interview the score is
    # normally None: judge by the answer text alone. If a score does exist
    # (older sessions), a weak answer still just moves on.
    if overall_score is not None and overall_score < MIN_SCORE_FOR_FOLLOWUP:
        return False
    return followups_asked < max(1, max_questions // 3)
