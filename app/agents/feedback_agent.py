"""
Feedback & Recommendation Agent (slide 7: "Synthesizes session-level
feedback — LLM only"). The last of the five agents.

Runs once, right after a session completes. Reads every InterviewTurn's
scores + eval_feedback from the Response Evaluation Agent (Stage 4) and
asks the local LLM to synthesize one session-level report: strengths,
weaknesses, and a plain-language recommendation — this is what the home
screen's "Review your reports" card has been promising since Stage 1
(slide 9 output spec: "session reports with strengths/weaknesses").

The numeric averages are computed in plain Python (not left to the LLM)
so they're exact and reproducible; only the narrative synthesis
(strengths/weaknesses/recommendation) goes through the model.
"""

from typing import List, Optional

from .local_llm import generate_json, LocalLLMError

PROMPT_TEMPLATE = """You are a supportive interview coach on a PRACTICE platform for students. The student is rehearsing, not being assessed or hired.
Write a session-level coaching report based on their per-question performance. Speak to the student directly ("you"), be warm, honest and specific, and never harsh or discouraging.

Job role: {job_role}
Interview: {interview_type}, {level} level.{stretch_note}
Average scores across the session (0-10): technical accuracy {avg_technical}, communication {avg_communication}, confidence {avg_confidence}, overall {avg_overall}

Per-question detail:
{turn_summaries}

Return ONLY a JSON object with exactly these keys:
- "summary": 2-3 sentences. Start with something positive and real, then say where to focus next.
- "strengths": array of up to 4 short statements of what the student did well (strings)
- "weaknesses": array of up to 4 short "next steps to work on" statements, phrased as things to try, not as failures (strings)
- "recommendation": two or three concrete things to practise next (a topic, a way of structuring answers, an example to prepare), in 2-3 sentences
- "readiness": one of "needs significant practice", "needs some practice", "close to ready", "ready" (shown to the student as: just getting started, building up, almost there, interview-ready)

Respond with JSON only. No explanation, no markdown fences."""


def _counted_turns(turns: List[dict]) -> tuple:
    """
    Fairness rule for "stretch" questions (deeper than the chosen level):
    they can only HELP. A stretch answer is counted only if it scored at
    least the candidate's average on the regular questions; a weak one is
    dropped from the averages (and not reported as a weakness).
    Returns (counted_scored_turns, number_of_stretch_turns_excluded).
    """
    scored = [t for t in turns if t.get("overall_score") is not None]
    regular = [t for t in scored if not t.get("is_stretch")]
    stretch = [t for t in scored if t.get("is_stretch")]
    if not regular:
        # Only stretch answers exist -> nothing to protect them against.
        return scored, 0
    baseline = sum(t["overall_score"] for t in regular) / len(regular)
    kept = [t for t in stretch if t["overall_score"] >= baseline]
    return regular + kept, len(stretch) - len(kept)


def _compute_averages(turns: List[dict]) -> dict:
    scored, excluded = _counted_turns(turns)
    if not scored:
        return {"technical": None, "communication": None, "confidence": None, "expression": None,
                "overall": None, "scored_count": 0, "stretch_excluded": excluded}

    def avg(key):
        values = [t[key] for t in scored if t.get(key) is not None]
        return round(sum(values) / len(values), 1) if values else None

    return {
        "technical": avg("score_technical"),
        "communication": avg("score_communication"),
        "confidence": avg("score_confidence"),
        "expression": avg("score_face"),      # facial-expression confidence; None if the camera wasn't used
        "overall": avg("overall_score"),
        "scored_count": len(scored),
        "stretch_excluded": excluded,
    }


def _readiness_from_score(overall_avg: Optional[float]) -> str:
    """Fallback readiness label if the LLM is unavailable — purely score-based."""
    if overall_avg is None:
        return "needs some practice"
    if overall_avg >= 8:
        return "ready"
    if overall_avg >= 6:
        return "close to ready"
    if overall_avg >= 4:
        return "needs some practice"
    return "needs significant practice"


def generate_report(job_role: str, turns: List[dict], interview_type: str = "technical",
                    level: str = "medium") -> dict:
    """
    `turns` is a list of dicts with: skill, difficulty, overall_score,
    score_technical, score_communication, score_confidence, eval_feedback.

    Returns:
        {"summary": str, "strengths": [...], "weaknesses": [...],
         "recommendation": str, "readiness": str,
         "averages": {"technical": float|None, ...}}

    Falls back to a templated report built from the averages alone if the
    local LLM is unreachable, so a report is always produced — a session
    without a synthesized narrative would be a dead end for the candidate.
    """
    averages = _compute_averages(turns)

    turn_summaries = "\n".join(
        f"- Q{i+1} ({t['skill']}, {t['difficulty']}{', STRETCH — deeper than the level' if t.get('is_stretch') else ''}"
        f"{', PRACTICAL QUESTION: technical=correctness, communication=code quality & explanation, confidence=edge-case handling' if t.get('category') == 'coding' else ''}): overall {t.get('overall_score', 'unscored')}/10"
        + (f" — {t['eval_feedback']}" if t.get("eval_feedback") else "")
        for i, t in enumerate(turns)
    ) or "(no turns)"

    try:
        prompt = PROMPT_TEMPLATE.format(
            job_role=job_role,
            interview_type=interview_type,
            level=level,
            stretch_note=(" Questions marked STRETCH were deeper than this level: never list a weak STRETCH answer as a weakness; "
                          "a strong one is a strength." if any(t.get("is_stretch") for t in turns) else ""),
            avg_technical=averages["technical"],
            avg_communication=averages["communication"],
            avg_confidence=averages["confidence"],
            avg_overall=averages["overall"],
            turn_summaries=turn_summaries,
        )
        result = generate_json(prompt, max_tokens=500)
        return _validate_and_clean(result, averages)
    except LocalLLMError:
        return _fallback_report(averages)


def _validate_and_clean(result: dict, averages: dict) -> dict:
    strengths = [str(s).strip() for s in result.get("strengths", []) if str(s).strip()][:4]
    weaknesses = [str(w).strip() for w in result.get("weaknesses", []) if str(w).strip()][:4]
    summary = str(result.get("summary", "")).strip()[:600] or "No summary was generated."
    recommendation = str(result.get("recommendation", "")).strip()[:400] or "Keep practising: pick one weaker topic, prepare a short example, and try again."

    readiness = str(result.get("readiness", "")).strip().lower()
    valid_readiness = {"needs significant practice", "needs some practice", "close to ready", "ready"}
    if readiness not in valid_readiness:
        readiness = _readiness_from_score(averages["overall"])

    return {
        "summary": summary,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "recommendation": recommendation,
        "readiness": readiness,
        "averages": averages,
    }


def _fallback_report(averages: dict) -> dict:
    overall = averages["overall"]
    if overall is None:
        summary = "This practice session didn't have enough scored answers to give detailed feedback yet. Try another round and answer each question in a few sentences."
    else:
        summary = f"Nice work finishing a practice session. Your average overall score was {overall}/10. Use it as a starting point to see how you improve next time."

    return {
        "summary": summary,
        "strengths": [],
        "weaknesses": [],
        "recommendation": "The feedback model was unavailable when this report was generated. "
                           "Once the AI service is reachable, use Regenerate report for a fuller coaching breakdown.",
        "readiness": _readiness_from_score(overall),
        "averages": averages,
    }
