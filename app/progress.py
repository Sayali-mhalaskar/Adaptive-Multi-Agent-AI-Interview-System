"""
Progress tracking and "practise your weak topics" (Phase 3).

Pure functions: plain dicts in, plain dicts out (no DB, no FastAPI), so they
are easy to test. main.py loads the student's sessions and calls these.

What it computes for ONE student, across all their completed sessions:
  * a session timeline (average scores per session, oldest -> newest)
  * per-skill averages and trends (improving / steady / slipping / new)
  * weak topics: skills whose recent average is below WEAK_BELOW
  * a retry plan: the interview settings for a session focused on weak topics

Fairness: a stretch answer (deeper than the chosen level) only counts when it
scored at least the session's regular average, exactly like the session
report does (feedback_agent._counted_turns). Coding-round turns are left out
because they can't be re-asked as a topic.
"""

from typing import Dict, List, Optional

from .agents import feedback_agent

WEAK_BELOW = 6.0          # recent average under this -> a weak topic
RECENT_ANSWERS = 6        # a skill's "recent" average uses its last N answers
TREND_DELTA = 1.0         # change of at least this much = improving / slipping
MAX_RETRY_TOPICS = 4

# Skills that are question *categories*, not typed topics.
HR_SKILL_FOCUS = {"behavioral": "behavioral", "situational": "situational",
                  "resume & role": "resume_role"}
CASE_SKILL = "case study"
NOT_A_TOPIC = set(HR_SKILL_FOCUS) | {CASE_SKILL, "general", "job domain", "resume + role"}


def _key(skill: str) -> str:
    return (skill or "").strip().lower()


def _trend(points: List[float]) -> str:
    """points are oldest -> newest averages. One point = 'new'."""
    if len(points) < 2:
        return "new"
    earlier = sum(points[:-1]) / len(points[:-1])
    delta = points[-1] - earlier
    if delta >= TREND_DELTA:
        return "improving"
    if delta <= -TREND_DELTA:
        return "slipping"
    return "steady"


def _counted(turns: List[dict]) -> List[dict]:
    """Scored, non-coding turns that count (stretch rule applied per session)."""
    usable = [t for t in turns if t.get("category") != "coding"]
    scored, _ = feedback_agent._counted_turns(usable)
    return scored


def build_progress(sessions: List[dict]) -> dict:
    """
    `sessions`: dicts with id, started_at (iso str), job_role, level,
    interview_type, resume_id, status and turns (dicts with skill,
    overall_score, score_technical/communication/confidence, is_stretch,
    category). Order does not matter; they are sorted by started_at.
    """
    ordered = sorted(sessions, key=lambda s: s.get("started_at") or "")
    timeline: List[dict] = []
    per_skill: Dict[str, dict] = {}   # key -> {name, answers:[scores], session_avgs:[...]}

    for s in ordered:
        if s.get("status") != "completed":
            continue
        counted = _counted(s.get("turns", []))
        if not counted:
            continue
        avgs = feedback_agent._compute_averages(
            [t for t in s["turns"] if t.get("category") != "coding"])
        timeline.append({
            "session_id": s["id"], "started_at": s.get("started_at"),
            "job_role": s.get("job_role"), "level": s.get("level"),
            "interview_type": s.get("interview_type"),
            "overall": avgs["overall"], "technical": avgs["technical"],
            "communication": avgs["communication"], "confidence": avgs["confidence"],
            "answers": avgs["scored_count"],
        })
        by_skill: Dict[str, List[int]] = {}
        names: Dict[str, str] = {}
        for t in counted:
            k = _key(t["skill"])
            names.setdefault(k, t["skill"])
            by_skill.setdefault(k, []).append(t["overall_score"])
        for k, scores in by_skill.items():
            entry = per_skill.setdefault(k, {"name": names[k], "answers": [], "session_avgs": []})
            entry["answers"].extend(scores)
            entry["session_avgs"].append(sum(scores) / len(scores))

    skills = []
    for k, e in per_skill.items():
        recent = e["answers"][-RECENT_ANSWERS:]
        skills.append({
            "skill": e["name"],
            "answers": len(e["answers"]),
            "average": round(sum(e["answers"]) / len(e["answers"]), 1),
            "recent_average": round(sum(recent) / len(recent), 1),
            "trend": _trend(e["session_avgs"]),
        })
    skills.sort(key=lambda x: x["recent_average"])

    weak = [x for x in skills if x["recent_average"] < WEAK_BELOW]
    overall_points = [t["overall"] for t in timeline if t["overall"] is not None]
    latest = ordered[-1] if ordered else None

    return {
        "sessions_completed": len(timeline),
        "timeline": timeline,
        "overall_trend": _trend(overall_points),
        "skills": skills,
        "weak_topics": weak,
        "strengths": [x for x in reversed(skills) if x["recent_average"] >= 7][:3],
        "latest": ({"resume_id": latest.get("resume_id"), "level": latest.get("level"),
                    "job_role": latest.get("job_role")} if latest else None),
    }


def plan_retry(weak_topics: List[dict]) -> Optional[dict]:
    """
    Interview settings for a session on the weak topics, or None when there
    is nothing weak to practise. Typed topics (SQL, Python...) become a
    technical "topic" interview; case studies and HR categories map to their
    own focus. Weakest first.
    """
    topics = [w["skill"] for w in weak_topics if _key(w["skill"]) not in NOT_A_TOPIC]
    topics = topics[:MAX_RETRY_TOPICS]
    case_weak = any(_key(w["skill"]) == CASE_SKILL for w in weak_topics)

    if topics:
        return {"interview_type": "technical",
                "focus": ["topic"] + (["case"] if case_weak else []), "topics": topics}
    if case_weak:
        return {"interview_type": "technical", "focus": ["case"], "topics": []}

    hr_focus = []
    for w in weak_topics:
        f = HR_SKILL_FOCUS.get(_key(w["skill"]))
        if f and f not in hr_focus:
            hr_focus.append(f)
    if hr_focus:
        return {"interview_type": "hr", "focus": hr_focus, "topics": []}
    return None
