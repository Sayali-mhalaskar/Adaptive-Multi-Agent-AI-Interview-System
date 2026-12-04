"""
Orchestrator (slide 7: "A central Orchestrator Agent manages the interview
session and delegates work to five cooperating agents").

All five agents are now wired in: Resume Analysis (Stage 2), Question
Generation, Session/Proctoring (Stage 3), Response Evaluation (Stage 4),
and Feedback & Recommendation (Stage 5).

Each function here takes plain data in and returns plain data out (no DB
session, no FastAPI request) so it stays testable independent of the web
layer; app/main.py is responsible for loading/saving rows around these
calls.
"""

from datetime import datetime
from typing import List, Optional

from .agents import (question_generation_agent, session_agent, response_evaluation_agent, feedback_agent,
                     coding_agent, answer_suggestion_agent)
from .agents.local_llm import LocalLLMError


def start_interview(extracted_profile: dict, job_role: str, config: Optional[dict] = None,
                    past_texts: Optional[List[str]] = None) -> dict:
    """
    Called when a candidate starts a session from an analyzed resume.
    Returns the first question the Question Generation Agent produces.
    First question always starts at "easy" difficulty (no prior answer to
    score yet).
    """
    skills = extracted_profile.get("skills", [])
    top_skill = extracted_profile.get("top_skill")
    experience_level = extracted_profile.get("experience_level", "unknown")
    projects = extracted_profile.get("projects", [])

    question = question_generation_agent.generate_question(
        skills=skills, top_skill=top_skill, job_role=job_role,
        experience_level=experience_level, projects=projects,
        question_number=0, asked_texts=[],
        last_difficulty=None, last_overall_score=None, config=config,
        past_texts=past_texts,
    )
    return question


def evaluate_answer(job_role: str, skill: str, difficulty: str, question_text: str, answer_text: str,
                    interview_type: str = "technical", level: str = "medium",
                    is_stretch: bool = False) -> dict:
    """
    Called when the answers are scored: at report time, after the interview
    is over (the live interview no longer shows scores). Returns either:
        {"ok": True, "scores": {...}}
        {"ok": False, "error": "..."}
    Never raises — a failed evaluation (e.g. LLM unreachable) shouldn't block
    the interview from continuing, it just means this turn goes unscored
    and difficulty holds steady for the next question.
    """
    try:
        scores = response_evaluation_agent.evaluate_answer(
            job_role=job_role, skill=skill, difficulty=difficulty,
            question_text=question_text, answer_text=answer_text,
            interview_type=interview_type, level=level, is_stretch=is_stretch,
        )
        return {"ok": True, "scores": scores}
    except LocalLLMError as exc:
        return {"ok": False, "error": str(exc)}


def live_score(job_role: str, skill: str, difficulty: str, question_text: str, answer_text: str,
               interview_type: str, level: str, is_stretch: bool, mode: str = "llm") -> dict:
    """
    Scores an answer DURING the interview so the next question can adapt.
    Returns {"scores": <full evaluation or None>, "steer": int|None}.
      * "scores": the full evaluation (stored on the turn, shown only in the report)
      * "steer": the number the adaptive loop uses (falls back to a quick
        heuristic estimate if the model is down, so adaptation never stalls)
    mode: "llm" (default) | "fast" (heuristic only, no latency) | "off"
    """
    if mode == "off":
        return {"scores": None, "steer": None}
    if mode != "fast":
        result = evaluate_answer(job_role, skill, difficulty, question_text, answer_text,
                                 interview_type=interview_type, level=level, is_stretch=is_stretch)
        if result["ok"]:
            return {"scores": result["scores"], "steer": result["scores"]["overall_score"]}
    return {"scores": None, "steer": response_evaluation_agent.quick_estimate(answer_text)}


def create_coding_question(extracted_profile: dict, job_role: str, config: dict, language: str,
                           exclude_ids: Optional[List[str]] = None) -> dict:
    """Picks a practical problem for the end of the interview (no LLM involved)."""
    return coding_agent.pick_problem(
        language=language, level=config.get("level", "medium"),
        skills=extracted_profile.get("skills", []), topics=config.get("topics", []),
        job_role=job_role, exclude_ids=exclude_ids,
    )


def evaluate_code(language: str, question_text: str, expected_points: List[str], submission: str,
                  level: str = "medium") -> dict:
    """Same contract as evaluate_answer(): {"ok": True, "scores": ...} or {"ok": False, "error": ...}."""
    try:
        scores = coding_agent.evaluate_code(language, question_text, expected_points, submission, level)
        return {"ok": True, "scores": scores}
    except LocalLLMError as exc:
        return {"ok": False, "error": str(exc)}


def next_turn(
    extracted_profile: dict,
    job_role: str,
    questions_asked: int,
    started_at: datetime,
    asked_texts: List[str],
    last_difficulty: Optional[str] = None,
    last_overall_score: Optional[int] = None,
    max_questions: int = session_agent.DEFAULT_MAX_QUESTIONS,
    session_minutes: int = session_agent.DEFAULT_SESSION_MINUTES,
    config: Optional[dict] = None,
    last_turn: Optional[dict] = None,
    core_asked: Optional[int] = None,
    followups_asked: int = 0,
    recent_scores: Optional[List[int]] = None,
    category_history: Optional[list] = None,
    past_texts: Optional[List[str]] = None,
) -> dict:
    """
    Called after a candidate's answer has been scored. Session/Proctoring
    Agent (rule-based) decides whether to continue; if so, the Question
    Generation Agent produces the next question — difficulty chosen using
    last_overall_score (the "outcome of Step 6 feeds back into Step 2"
    loop from slide 8).

    Returns either:
        {"continue": True, "question": {...}}
        {"continue": False, "reason": "..."}
    """
    should_continue, reason = session_agent.should_continue(
        questions_asked, started_at, max_questions=max_questions, session_minutes=session_minutes
    )
    if not should_continue:
        return {"continue": False, "reason": reason}

    skills = extracted_profile.get("skills", [])
    top_skill = extracted_profile.get("top_skill")
    experience_level = extracted_profile.get("experience_level", "unknown")
    projects = extracted_profile.get("projects", [])

    cfg = config or question_generation_agent.DEFAULT_CONFIG

    # Follow-up on the answer just given? (rule-based decision in the
    # Session agent; the wording comes from the Question Generation agent.)
    if last_turn and session_agent.should_follow_up(
        enabled=cfg.get("followups", True),
        last_was_followup=bool(last_turn.get("is_followup")),
        answer_text=last_turn.get("answer_text") or "",
        overall_score=last_turn.get("overall_score"),
        # Answers are scored later (at report time), so there is no covered/missing
        # list yet: an unscored answer still has material to probe.
        has_material=bool(last_turn.get("covered") or last_turn.get("missing") or last_turn.get("unscored")),
        followups_asked=followups_asked,
        max_questions=max_questions,
    ):
        followup = question_generation_agent.generate_followup(
            last_turn, job_role, cfg["level"], cfg["interview_type"], asked_texts)
        if followup:
            return {"continue": True, "question": followup}

    # Main questions follow the plan by *main*-question count, so follow-ups
    # never shift the focus rotation or the skill plan.
    question_number = questions_asked if core_asked is None else core_asked

    question = question_generation_agent.generate_question(
        skills=skills, top_skill=top_skill, job_role=job_role,
        experience_level=experience_level, projects=projects,
        question_number=question_number, asked_texts=asked_texts,
        last_difficulty=last_difficulty, last_overall_score=last_overall_score,
        config=config, recent_scores=recent_scores, category_history=category_history,
        past_texts=past_texts,
    )
    return {"continue": True, "question": question}


# TODO (Stage 5, done): Feedback & Recommendation Agent — see
# generate_session_report() below.


def generate_session_report(job_role: str, turns: List[dict], interview_type: str = "technical",
                            level: str = "medium") -> dict:
    """
    Called once, right after a session transitions to "completed".
    `turns` should be plain dicts (skill, difficulty, overall_score,
    score_technical, score_communication, score_confidence, eval_feedback)
    built from the session's InterviewTurn rows. Never raises — always
    returns a usable report dict, degrading to a score-only summary if the
    local LLM is unreachable (see feedback_agent._fallback_report).
    """
    return feedback_agent.generate_report(job_role=job_role, turns=turns,
                                          interview_type=interview_type, level=level)


def suggest_answer(job_role: str, question_text: str, answer_text: str, interview_type: str = "technical",
                   category: str = "resume_role", missing: Optional[List[str]] = None) -> dict:
    """
    "Suggestions to improve my answer" (Answer Suggestion Agent).
    Returns {"ok": True, "suggestions": {...}} or {"ok": False, "code": "too_short" | "llm", "error": "..."}.
    Never raises, same contract as evaluate_answer().
    """
    try:
        result = answer_suggestion_agent.suggest_improvements(
            job_role=job_role, question_text=question_text, answer_text=answer_text,
            interview_type=interview_type, category=category, missing=missing)
        return {"ok": True, "suggestions": result}
    except ValueError as exc:
        return {"ok": False, "code": "too_short", "error": str(exc)}
    except LocalLLMError as exc:
        return {"ok": False, "code": "llm", "error": str(exc)}
