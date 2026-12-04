"""
Response Evaluation Agent (slide 7: "Scores each answer — LLM only").

Scores each answer on the three axes the proposal names: technical
knowledge, communication, and confidence.

Why this is more than "ask the LLM for a number": a 1-2B local model asked
to grade 0-10 hands out 8s to anything fluent, praises points the answer
never made, and gives "10/10 confidence" to text (which has no tone of
voice). So the work is split by what each side is good at:

  * The LLM does *extraction* — which specific points the answer makes
    ("covered"), which key points it leaves out ("missing"), and any
    factual errors ("incorrect") — plus a rough technical/communication
    judgement against an explicit rubric. Small models are much better at
    this than at calibrated scoring.
  * Code then *verifies and caps*: every "covered" point must actually
    overlap with the answer text (hallucinated praise is dropped), errors
    cap the technical score, answers with no verified specifics or that are
    all buzzwords and no named methods/metrics are capped, very short
    answers are capped.
  * Confidence is computed from the wording (hedging, filler, decisiveness,
    length) — deterministic, not an LLM guess.
  * Overall is a weighted sum computed in code, not asked of the model.

This is the score that drives difficulty adaptation (slide 8), so being
strict here matters: an inflated score would ratchet the difficulty up on
answers that didn't earn it.
"""

import re
from typing import List

from .local_llm import generate_json, LocalLLMError

PROMPT_TEMPLATE = """You are a strict but encouraging technical interview coach for a student practising. Judge ONLY what the student actually wrote, not what they might know.

Job role: {job_role}
Skill being tested: {skill}
Question ({difficulty}): {question_text}

Candidate's answer:
\"\"\"
{answer_text}
\"\"\"

Return a JSON object with exactly these keys:
- "covered": up to 4 specific correct points the answer ACTUALLY makes, each under 12 words. Use [] if the answer only speaks in general terms.
- "missing": up to 3 important points a good answer to THIS question would include that this answer does NOT mention. Use [] only if nothing important is missing.
- "incorrect": statements in the answer that are factually wrong. Use [] if none.
- "technical": 0-10 for technical correctness and depth.
- "communication": 0-10 for clarity and structure.
- "strong_answer": ONE short sentence (max 30 words) outlining what a strong answer to THIS question would include, so a student can learn from it.
- "feedback": ONE encouraging sentence, max 25 words, that names something specific the student did well (or, if nothing, what to try first).

Technical rubric:
9-10 = correct AND specific (names concrete methods, metrics, tools, or examples) AND complete.
7-8  = correct with some specifics, minor gaps.
5-6  = correct but general or incomplete; no concrete specifics.
3-4  = vague, partial, or contains an error.
0-2  = wrong, off-topic, or nothing of substance.
Do NOT give 7 or more to an answer that only describes an approach in general terms without naming specifics.

Respond with JSON only. No explanation, no markdown fences."""

HR_PROMPT_TEMPLATE = """You are a fair, encouraging HR interview coach for a student practising. Judge ONLY what the student actually wrote, not what they might know.

Job role: {job_role}
Question type: {skill} ({difficulty})
Question: {question_text}

Candidate's answer:
\"\"\"
{answer_text}
\"\"\"

For behavioral and situational questions a good answer has: a concrete situation or context, the candidate's OWN actions (not just "we"), a result or lesson, and sound judgement / professional mindset. For resume or domain questions a good answer is specific to the candidate's real experience and shows understanding of the role.

Return a JSON object with exactly these keys:
- "covered": up to 4 specific strong points the answer ACTUALLY makes, each under 12 words. Use [] if the answer is only generic.
- "missing": up to 3 things a good answer would include that this one does NOT (e.g. the result, their own role, what they learned). Use [] only if nothing important is missing.
- "incorrect": red flags in the answer (blaming others, unprofessional or unsafe choices). Use [] if none.
- "technical": 0-10 for CONTENT — relevance, specificity and quality of judgement.
- "communication": 0-10 for clarity and structure.
- "strong_answer": ONE short sentence (max 30 words) outlining what a strong answer to THIS question would include, so a student can learn from it.
- "feedback": ONE encouraging sentence, max 25 words, that names something specific the student did well (or, if nothing, what to try first).

Content rubric: 9-10 = specific, complete, own actions + result; 7-8 = good with minor gaps; 5-6 = relevant but general; 3-4 = vague or weak judgement; 0-2 = off-topic or nothing of substance.

Respond with JSON only. No explanation, no markdown fences."""

LEVEL_NOTE = {
    "low": "This is a LOW-level (entry / fundamentals) interview. Judge against what a fresher is expected to know; do not expect advanced depth.",
    "medium": "",
    "hard": "This is a HARD-level (senior) interview. Expect depth, trade-offs and ownership.",
}

MAX_TOKENS = 300
MIN_WORDS_TO_GRADE = 6      # below this, don't spend an LLM call
WEIGHTS = {"technical": 0.60, "communication": 0.25, "confidence": 0.15}

# Words that make an answer sound polished without saying anything checkable.
BUZZWORDS = {
    "approach", "framework", "robust", "leverage", "leveraging", "comprehensive",
    "holistic", "multi-layered", "class-conscious", "systematic", "strategy",
    "effective", "effectively", "ensure", "ensuring", "focus", "shift",
    "optimize", "optimal", "seamless", "scalable", "crucial", "essential",
    "various", "several", "streamlined", "best-practices",
}
HEDGES = (
    "i think", "maybe", "probably", "not sure", "i guess", "kind of", "sort of",
    "might be", "perhaps", "i believe", "not certain", "if i remember",
)
GIVE_UPS = ("i don't know", "i dont know", "no idea", "not sure at all", "i have no clue")
FILLERS = re.compile(r"\b(um+|uh+|erm|you know)\b")

# Things a concrete answer tends to contain: numbers, code-style identifiers,
# acronyms like F1 / AUC / SQL / REST, backticked terms.
CONCRETE = re.compile(
    r"\d|`|\b[a-z]+_[a-z_]+\b|\b\w+\(\)|\b[a-z]+[A-Z]\w*\b|\b[A-Z]{2,6}\d?\b"
)


def _clamp(value, default=5, lo=0, hi=10) -> int:
    try:
        return max(lo, min(hi, round(float(value))))
    except (TypeError, ValueError):
        return default


def _as_list(value) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def _concrete_markers(answer: str) -> int:
    return len(CONCRETE.findall(answer))


def _buzz_count(answer: str) -> int:
    return sum(1 for w in re.findall(r"[a-z][a-z-]+", answer.lower()) if w in BUZZWORDS)


def _grounded(points: List[str], answer: str) -> List[str]:
    """
    Keeps only the "covered" points that really overlap with the answer:
    at least half of a point's content words (4+ letters) must appear in
    the answer (prefix match, so plurals/tenses still count). This is what
    stops the model praising things the candidate never said.
    """
    tokens = re.findall(r"[a-z0-9]+", answer.lower())
    kept = []
    for point in points:
        words = [w for w in re.findall(r"[a-z0-9]{4,}", point.lower())]
        if not words:
            continue
        hits = sum(1 for w in words if any(t.startswith(w[:5]) for t in tokens))
        if hits * 2 >= len(words):
            kept.append(point)
    return kept


def compute_confidence(answer: str) -> int:
    """Confidence from the wording alone (1-9): hedging, filler, decisiveness, length."""
    text = answer.lower()
    words = len(text.split())
    if any(g in text for g in GIVE_UPS):
        return 2
    score = 6
    score -= min(sum(text.count(h) for h in HEDGES), 4)
    score -= min(len(FILLERS.findall(text)), 2)
    if words < 15:
        score -= 2
    elif words >= 60:
        score += 1
    if _concrete_markers(answer) >= 2:
        score += 1
    return _clamp(score, default=5, lo=1, hi=9)


def _overall(technical: int, communication: int, confidence: int) -> int:
    return round(
        technical * WEIGHTS["technical"]
        + communication * WEIGHTS["communication"]
        + confidence * WEIGHTS["confidence"]
    )


def score_answer(result: dict, answer: str, interview_type: str = "technical",
                 level: str = "medium", is_stretch: bool = False) -> dict:
    """
    Pure function (no LLM call): turns the model's extraction + rough
    judgement into the final capped scores and grounded feedback.
    """
    words = len(answer.split())

    covered = _grounded(_as_list(result.get("covered"))[:4], answer)
    missing = _as_list(result.get("missing"))[:3]
    incorrect = _as_list(result.get("incorrect"))[:3]

    technical = _clamp(result.get("technical"))
    communication = _clamp(result.get("communication"))

    notes = []
    if incorrect:
        technical = min(technical, 4)
    if not covered:
        technical = min(technical, 3)
    elif len(covered) == 1:
        technical = min(technical, 6)
    if len(missing) >= 2:
        technical = min(technical, 6)
    elif len(missing) == 1:
        technical = min(technical, 7)
    # The "all buzzwords, no named method/metric" cap is a technical-answer
    # test; HR answers are naturally about people and judgement.
    if interview_type == "technical" and _concrete_markers(answer) == 0 and _buzz_count(answer) >= 3:
        technical = min(technical, 5)
        notes.append("Tip: it stayed general, so try naming specific methods, metrics or examples.")
    # Length only matters when it comes with no specifics: a short answer
    # that names concrete methods/metrics is fine, a short vague one isn't.
    # (regexes can't spot plain-word specifics like "precision" or "stratified
    # splits", so verified covered points count as evidence too)
    specific = _concrete_markers(answer) >= 2 or len(covered) >= 2
    if words < 30 and not specific:
        technical = min(technical, 5)
        communication = min(communication, 6)
    if words < 15:
        technical = min(technical, 5 if specific else 3)
        communication = min(communication, 6 if specific else 4)

    # Low-level interviews expect fundamentals only: an answer that is
    # correct as far as it goes (something verified, nothing wrong) gets a
    # one-point lift over the strict caps above.
    if level == "low" and covered and not incorrect:
        technical = min(10, technical + 1)

    # Fluent-but-empty must not outscore substance: clarity is only worth
    # marking high when there is something correct being communicated.
    communication = min(communication, technical + 2)

    confidence = compute_confidence(answer)

    feedback = str(result.get("feedback", "")).strip()[:250]
    if not feedback:
        feedback = "Thanks for answering. Here is how it compares with a strong answer."
    if incorrect:
        feedback += " Double-check this: " + "; ".join(incorrect) + "."
    if missing:
        feedback += " To make it stronger, add: " + "; ".join(missing) + "."
    feedback += "".join(" " + n for n in notes)
    strong_answer = str(result.get("strong_answer", "")).strip()[:260]
    if strong_answer:
        feedback += " A strong answer would include: " + strong_answer.rstrip(".") + "."
    if is_stretch:
        feedback += (" This was a stretch question, deeper than your selected level, so it won't count against your overall score. Treat it as a bonus to learn from.")

    return {
        "technical_accuracy": technical,
        "communication": communication,
        "confidence": confidence,
        "overall_score": _overall(technical, communication, confidence),
        "feedback": feedback[:900],
        # Raw material for follow-up questions (verified "covered" points only).
        "covered": covered,
        "missing": missing,
    }


def evaluate_answer(job_role: str, skill: str, difficulty: str, question_text: str, answer_text: str,
                    interview_type: str = "technical", level: str = "medium",
                    is_stretch: bool = False) -> dict:
    """
    Returns {"technical_accuracy", "communication", "confidence",
             "overall_score", "feedback"}.
    Raises LocalLLMError if the local model is unreachable — callers catch
    this and store eval_error instead of blocking the interview.
    """
    answer = answer_text.strip()

    # Too little to grade: no LLM round-trip needed (also keeps this fast).
    if len(answer.split()) < MIN_WORDS_TO_GRADE:
        confidence = compute_confidence(answer)
        return {
            "technical_accuracy": 1,
            "communication": 2,
            "confidence": confidence,
            "overall_score": _overall(1, 2, confidence),
            "feedback": "This answer was too short to give useful feedback. Try a few sentences that explain your reasoning with an example."
                        + (" This was a stretch question, deeper than your selected level — "
                           "it won't count against your overall score." if is_stretch else ""),
        }

    template = HR_PROMPT_TEMPLATE if interview_type == "hr" else PROMPT_TEMPLATE
    prompt = template.format(
        job_role=job_role,
        skill=skill,
        difficulty=difficulty,
        question_text=question_text,
        answer_text=answer[:3000],
    )
    note = LEVEL_NOTE.get(level, "")
    if note:
        prompt = note + "\n\n" + prompt
    result = generate_json(prompt, max_tokens=MAX_TOKENS)
    return score_answer(result, answer, interview_type=interview_type, level=level, is_stretch=is_stretch)


def quick_estimate(answer_text: str) -> int:
    """
    Instant, LLM-free estimate of answer quality (0-10), used ONLY to steer
    the next question when the model is unavailable or ADAPTIVE_SCORING=fast.
    It is never stored as the official score; the report re-scores properly.
    Signals: length, concrete specifics, buzzword-only vagueness, give-ups.
    """
    text = (answer_text or "").strip()
    words = len(text.split())
    if words < MIN_WORDS_TO_GRADE or any(g in text.lower() for g in GIVE_UPS):
        return 2
    score = 3.0
    score += min(words / 25.0, 3.0)                    # substance, up to +3
    score += min(_concrete_markers(text) * 0.7, 2.0)   # named methods/metrics/examples
    if _buzz_count(text) >= 3 and _concrete_markers(text) == 0:
        score -= 1.5                                   # fluent but empty
    score += (compute_confidence(text) - 5) * 0.3
    return _clamp(score)
