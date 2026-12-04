"""
Question Generation Agent (slide 7: "Crafts adaptive questions — LLM +
Embeddings").

Two steps per question:
  1. RETRIEVAL — semantic search (app/vectorstore.py) over the seed
     question bank for candidates matching the target skill/role/difficulty.
  2. GENERATION — the LLM (Groq) personalises the best seed
     question using the candidate's resume context, so it doesn't sound
     like a question bank being read verbatim (slide 4's research gap:
     fixed bank + adaptive generation, combined).

Stage 11: the candidate now chooses the interview TYPE (HR / Technical),
its FOCUS (resume+role, behavioral, situational / topic, resume+role, case)
and LEVEL (low / medium / hard). See app/interview_config.py. Each question
is produced by one "source" (category) in rotation, always from an exact
filter over the question bank first (so it really is the requested kind of
question and stays inside the level's difficulty band), then the local LLM
when the bank has nothing left, then a plain template as a last resort.

Difficulty/topic selection (slide 8, "adaptive interview mechanism"):
skill cycles through the candidate's extracted skills round-robin.
Difficulty is now response-driven (Stage 4): it starts at "easy" and each
subsequent question steps up or down a tier based on the overall_score the
Response Evaluation Agent gave the *previous* answer — this is the
"outcome of Step 6 feeds back into Step 2" loop from slide 8. If no score
is available (e.g. the LLM was unreachable for that answer), difficulty just
holds at the previous tier rather than guessing.
"""

import os
import random
import re
from typing import List, Optional

from .. import vectorstore, interview_config
from ..timing import timed
from .local_llm import generate_json, LocalLLMError

# Rewriting each question with the LLM costs one extra model call per
# answer (the biggest per-answer latency after scoring), and the question
# bank is already tagged by role and skill. So by default only the FIRST
# question is personalised (that's where "I saw your <project>..." matters);
# later ones use the bank text as-is. PERSONALIZE_QUESTIONS = first | all | off
PERSONALIZE_MODE = os.getenv("PERSONALIZE_QUESTIONS", "first").lower()

# How main questions are produced. QUESTION_MODE = generate | bank
#   generate (default): the local LLM WRITES a new question for this candidate, using a few
#                       bank questions on the same skill only as style/depth examples. If the
#                       model is down, or its question fails the checks below, the bank is used.
#   bank:               the old behaviour: pick a bank question (optionally reworded).
QUESTION_MODE = os.getenv("QUESTION_MODE", "generate").lower()
QUESTION_MAX_TOKENS = 100

_OPENER = re.compile(
    r"^(in|from|based on|given) (your|the candidate'?s?) (own )?(experience|background)[,:]?\s*",
    re.IGNORECASE,
)


def _clean_question(text: str) -> str:
    """Drops the stock 'In your experience,' opener models love to add."""
    text = _OPENER.sub("", text.strip())
    return text[:1].upper() + text[1:] if text else text


DIFFICULTY_LEVELS = ["easy", "medium", "hard"]
SCORE_UP_THRESHOLD = 7    # overall_score >= this -> bump difficulty up a tier
SCORE_DOWN_THRESHOLD = 4  # overall_score <= this -> drop difficulty a tier

GENERATION_PROMPT = """You are an interview question generator. You are given a seed question and
some context about the candidate. Rewrite the seed question so it reads
naturally as something an interviewer would say out loud to THIS
candidate, optionally referencing their background — but keep testing the
same underlying concept. Keep it to one or two sentences.

The question must be one an interviewer hiring for the "{job_role}" role
would genuinely ask about the skill below. Do not refer to any earlier
answer or conversation — each question stands on its own. Do not begin
with "In your experience" or similar filler; just ask the question.

Return ONLY a JSON object: {{"question": "..."}}

Seed question: {seed_question}
Skill being tested: {skill}
Candidate's target role: {job_role}
Candidate's experience level: {experience_level}
One relevant project from their resume (may be blank): {project}

Respond with JSON only. No explanation, no markdown fences."""


SYNTH_PROMPT = """You are an experienced interviewer for the "{job_role}" role. Write ONE new interview question for this candidate.

Skill to test: {skill}
Difficulty: {difficulty} — {guide}
Question type: {format_note}
Angle to explore (a hint, pick a natural fit): {angle}
Candidate: experience level {experience_level}; skills {skills}; a project from their resume (may be blank): {project}
{examples_block}
Rules:
- Write a NEW question. Do not copy or lightly reword any example or any question already asked.
- If there are examples, test a DIFFERENT aspect of the skill than they do.
- Keep it answerable in a few spoken sentences, at most {max_words} words, asking one thing only.
- You may tie it to the candidate's project or skills if that fits naturally. Never invent facts about them.
- Do not refer to earlier answers. Do not begin with "In your experience".

Already asked in this interview (never repeat):
{avoid}

Return ONLY a JSON object: {{"question": "..."}}"""

# A random angle is added to every generation prompt. Without it a small local model
# sees the same prompt on every new session and keeps writing the same question.
SYNTH_ANGLES = {
    "technical": ["how it works under the hood", "a common mistake or pitfall", "comparing it with an alternative",
                  "a short real-world scenario", "when to use it and when not to", "troubleshooting a problem",
                  "a good habit or best practice", "a key term explained simply", "a trade-off you would weigh",
                  "how you would test or verify it"],
    "behavioral": ["working in a team", "handling a tight deadline", "learning something new quickly",
                   "a mistake and what changed afterwards", "taking initiative", "dealing with a disagreement",
                   "helping a classmate or teammate", "a project that did not go as planned"],
    "situational": ["two tasks clashing", "unclear instructions", "a disagreement with a senior",
                    "a problem found after delivery", "a teammate who is struggling", "a request you cannot finish in time"],
    "case": ["a performance problem", "a design decision", "bad or missing data", "an unhappy user",
             "a limited budget or deadline", "choosing between two options"],
}

SYNTH_FORMAT = {
    "technical": ("A direct technical question: a concept, how something works, a common pitfall, or a small practical scenario.", 35),
    "behavioral": ('A behavioral question that starts like "Tell me about a time..." and suits a student or fresher (college, projects, teamwork, internships).', 30),
    "situational": ('A situational question that starts like "What would you do if..." with one realistic workplace scenario.', 40),
    "case": ("A short case-study scenario of 2-3 sentences that ends with one clear question.", 70),
}

_STOP = {"the", "and", "for", "with", "you", "your", "what", "how", "why", "are", "that", "this", "can", "would", "about", "when", "from", "have"}


def _tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def _too_similar(text: str, others: List[str], limit: float = 0.7) -> bool:
    a = _tokens(text)
    if not a:
        return True
    for o in others:
        b = _tokens(o)
        if b and len(a & b) / len(a | b) >= limit:
            return True
    return False


def _on_topic(text: str, skill: str) -> bool:
    """Technical questions must actually mention the skill (or a distinctive part of it)."""
    s = (skill or "").lower().strip()
    if len(s) < 3 or s in ("general", "resume & role", "your main skill"):
        return True
    t = text.lower()
    return s in t or any(len(tok) >= 3 and tok[:5] in t for tok in re.findall(r"[a-z0-9]+", s))


def _acceptable(text: Optional[str], kind: str, skill: str, asked: List[str], examples: List[str],
                max_words: int) -> bool:
    if not text or not (15 <= len(text) <= 450):
        return False
    if len(text.split()) > max_words + 15:
        return False
    if "?" not in text and not text.lower().startswith(("tell me", "describe", "walk me", "explain", "give me", "share")):
        return False
    if _too_similar(text, list(asked) + list(examples)):
        return False
    if kind in ("technical",) and not _on_topic(text, skill):
        return False
    return True


def _examples_for(skill: str, job_role: str, level: str, difficulty: str, asked: List[str], k: int = 3) -> List[str]:
    """A few bank questions on this skill, used only as style/depth examples for the model."""
    try:
        rows = vectorstore.filter_questions(skill, job_role, _difficulty_preference(level, difficulty),
                                            asked, strict_role=False, shuffle=True)[:k]
    except Exception:
        rows = []
    texts = [r["text"] for r in rows]
    if len(texts) < 2:
        try:
            for r in vectorstore.retrieve_questions(skill=skill, job_role=job_role, difficulty=difficulty,
                                                    exclude_texts=asked, k=k):
                if r["text"] not in texts:
                    texts.append(r["text"])
        except Exception:
            pass
    return texts[:k]


def _synthesize(kind: str, skill: str, job_role: str, level: str, difficulty: str, asked: List[str],
                experience_level: str = "unknown", skills: Optional[List[str]] = None,
                project: str = "", past: Optional[List[str]] = None) -> Optional[str]:
    """
    Has the local LLM write a NEW question (see QUESTION_MODE). Returns None when the mode is
    "bank", the model is unreachable, or the question fails the checks (copy of an example or an
    earlier question, off-topic, malformed); the caller then falls back to the bank.
    """
    if QUESTION_MODE != "generate":
        return None
    fmt, max_words = SYNTH_FORMAT[kind]
    past = past or []
    seen = list(asked) + [p for p in past if p not in asked]      # this session + earlier sessions
    examples = _examples_for(skill, job_role, level, difficulty, seen)
    examples_block = ("\nExample questions on this skill (for style and depth only, do NOT reuse):\n"
                      + "\n".join(f"- {e}" for e in examples) + "\n") if examples else ""
    prompt = SYNTH_PROMPT.format(
        job_role=job_role, skill=skill, difficulty=difficulty,
        guide=DIFFICULTY_GUIDE.get(difficulty, ""), format_note=fmt,
        experience_level=experience_level, skills=", ".join((skills or [])[:6]) or "n/a",
        project=project or "n/a", examples_block=examples_block, max_words=max_words,
        angle=random.choice(SYNTH_ANGLES.get(kind, SYNTH_ANGLES["technical"])),
        avoid="\n".join(f"- {t}" for t in (past[-4:] + list(asked))[-8:]) or "(none)")
    with timed("question generation (LLM)"):
        try:
            result = generate_json(prompt, temperature=0.7, max_tokens=150)
        except LocalLLMError:
            return None
    text = _clean_question(str(result.get("question", "")))
    return text if _acceptable(text, kind, skill, seen, examples, max_words) else None


def build_skill_plan(skills: List[str], top_skill: Optional[str], job_role: str) -> List[str]:
    """
    Ordered list of skills to cover in an interview for `job_role`, so the
    questions stay tied to the job *and* the candidate's resume instead of
    drifting wherever the last answer went:

      1. resume skills the target role actually uses (top skill first)
      2. skills the role requires that the resume doesn't mention — a real
         interviewer probes these too, they're what the job needs
      3. remaining resume skills that aren't part of this role

    "Skills the role uses" come from the seed question bank (each question
    is tagged with a skill and a role), so an admin editing the bank also
    steers what gets asked. If the bank can't be read, falls back to the
    resume skills alone.
    """
    resume_skills = [s for s in ([top_skill] if top_skill else []) + list(skills) if s]
    seen, ordered_resume = set(), []
    for s in resume_skills:
        if s.lower() not in seen:
            seen.add(s.lower())
            ordered_resume.append(s)

    try:
        bank = vectorstore.list_questions()
    except Exception:
        bank = []

    role_skills, seen_role = [], set()
    for q in bank:
        if q.get("role") == job_role and q.get("skill") and q["skill"].lower() != "general":
            if q["skill"].lower() not in seen_role:
                seen_role.add(q["skill"].lower())
                role_skills.append(q["skill"])

    relevant = [s for s in ordered_resume if s.lower() in seen_role]
    others = [s for s in ordered_resume if s.lower() not in seen_role]
    gaps = [s for s in role_skills if s.lower() not in seen]

    plan = relevant + gaps + others
    return plan or ["General"]


def pick_next_skill(skills: List[str], top_skill: Optional[str], question_number: int,
                    job_role: str = "") -> str:
    """Skill for question #question_number, following the role-aware plan."""
    plan = build_skill_plan(skills, top_skill, job_role)
    return plan[question_number % len(plan)]


SMOOTH_WINDOW = 3          # how many recent answers steer difficulty
FIRST_UP_THRESHOLD = 8     # with only ONE scored answer, ask for a clearer signal
FIRST_DOWN_THRESHOLD = 3


def smoothed_score(recent_scores: Optional[List[int]]) -> Optional[float]:
    """
    Recency-weighted average of the last few answer scores (oldest first, so
    weights 1, 2, 3). One nervous or unlucky answer no longer drops a student a
    tier on its own, and one lucky answer no longer ratchets difficulty up.
    """
    scores = [s for s in (recent_scores or []) if s is not None][-SMOOTH_WINDOW:]
    if not scores:
        return None
    weights = range(1, len(scores) + 1)
    return sum(s * w for s, w in zip(scores, weights)) / sum(weights)


def next_difficulty(last_difficulty: Optional[str], last_overall_score: Optional[int],
                    level: str = "medium", recent_scores: Optional[List[int]] = None) -> str:
    """
    Response-driven difficulty adaptation (slide 8's feedback loop), kept
    inside the band of the chosen interview level (low: easy-medium,
    medium: easy-hard, hard: medium-hard).
    First question of a session: last_difficulty is None -> the level's
    starting difficulty. Otherwise: step up a tier on a strong answer,
    down a tier on a weak one, or hold steady on a middling/unscored one.
    """
    if last_difficulty not in DIFFICULTY_LEVELS:
        return interview_config.LEVEL_START.get(level, "medium")

    # A stretch question is a one-off probe ("how far can this candidate go?"):
    # whatever the answer, the next question returns to the level's own depth,
    # so a Low interview alternates easy / one deeper question rather than
    # drifting into all-deep questions.
    if interview_config.is_stretch(level, last_difficulty):
        return interview_config.LEVEL_NATURAL_MAX[level]

    idx = DIFFICULTY_LEVELS.index(last_difficulty)
    if recent_scores:
        # Smoothed: judge the trend of the last few main answers, not one answer.
        score = smoothed_score(recent_scores)
        up, down = SCORE_UP_THRESHOLD, SCORE_DOWN_THRESHOLD
        if len([s for s in recent_scores if s is not None]) == 1:
            up, down = FIRST_UP_THRESHOLD, FIRST_DOWN_THRESHOLD
        if score is not None:
            if score >= up:
                idx += 1
            elif score <= down:
                idx -= 1
    elif last_overall_score is not None:
        if last_overall_score >= SCORE_UP_THRESHOLD:
            idx += 1
        elif last_overall_score <= SCORE_DOWN_THRESHOLD:
            idx -= 1
    idx = max(0, min(idx, len(DIFFICULTY_LEVELS) - 1))
    return interview_config.clamp_to_band(level, DIFFICULTY_LEVELS[idx])


# ---------------------------------------------------------------------------
# Sources of questions
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {"interview_type": "technical", "focus": ["resume_role"], "topics": [],
                  "level": "medium", "domain_mix": False}

DIFFICULTY_GUIDE = {
    "easy": "basic fundamentals — something a fresher or someone new to it could answer",
    "medium": "practical, applied understanding — how it is really used and common pitfalls",
    "hard": "advanced depth — trade-offs, edge cases, design decisions, optimisation",
}

LLM_PROMPTS = {
    "topic": """Write ONE interview question about "{topic}" for a candidate applying as "{job_role}".
Difficulty: {difficulty} — {guide}.
It must be answerable in a few spoken sentences. Do not repeat any of these:
{avoid}
Return ONLY JSON: {{"question": "..."}}""",
    "case": """Write ONE short case-study interview question (a realistic business or technical scenario in 2-3 sentences, ending with a clear question) for a "{job_role}" candidate. Related areas: {context}.
Difficulty: {difficulty} — {guide}.
Do not repeat any of these:
{avoid}
Return ONLY JSON: {{"question": "..."}}""",
    "resume_role": """You are an HR interviewer. Write ONE question for a "{job_role}" candidate that connects their resume to the role
(for example: why this role, walking through a project, what they learned, what they would bring to the job).
Difficulty: {difficulty} — {guide}.
The candidate is a student or fresher practising: prefer college projects, internships, coursework, clubs and learning experiences over senior-level topics.
Candidate experience level: {experience_level}. Skills: {skills}. Project (may be blank): {project}.
Refer to something from the resume if you can. Do not repeat any of these:
{avoid}
Return ONLY JSON: {{"question": "..."}}""",
    "behavioral": """You are an HR interviewer. Write ONE behavioral question ("Tell me about a time...") suitable for a "{job_role}" candidate.
Difficulty: {difficulty} — {guide}. Do not repeat any of these:
{avoid}
Return ONLY JSON: {{"question": "..."}}""",
    "situational": """You are an HR interviewer. Write ONE situational question ("What would you do if...") with a realistic workplace scenario for a "{job_role}" candidate.
Difficulty: {difficulty} — {guide}. Do not repeat any of these:
{avoid}
Return ONLY JSON: {{"question": "..."}}""",
}

TOPIC_TEMPLATES = {
    "easy": [
        "In simple terms, what is {topic} and what is it used for in a {job_role} role?",
        "What are the basic building blocks or key terms someone should know to start working with {topic}?",
        "Describe a simple task you could do with {topic} and the steps you'd follow.",
        "If a classmate asked you why {topic} matters for a {job_role}, what would you tell them?",
        "What is one common beginner mistake with {topic}, and how would you avoid it?",
        "Which tools or features of {topic} have you used so far, and what did you use them for?",
    ],
    "medium": [
        "Walk me through how you would use {topic} to solve a real problem in a {job_role} role, including common pitfalls.",
        "What are common mistakes people make with {topic}, and how do you avoid them?",
        "How would you check that your work in {topic} is correct and reliable?",
        "Describe a situation in a {job_role} role where {topic} is the right choice, and how you would set it up.",
        "How would you explain the way {topic} works to a teammate who has never used it?",
        "What would you look at first if a result produced with {topic} looked wrong?",
    ],
    "hard": [
        "Describe a complex, large-scale problem involving {topic} and how you would design, optimise and validate the solution.",
        "What are the main trade-offs and limitations of {topic}, and when would you choose something else?",
        "How would you troubleshoot a serious performance or accuracy problem in a {topic} solution?",
        "How would you design a {topic} solution so that other people can maintain and extend it safely?",
        "Describe how you would make a {topic} workflow reliable when the data or load grows ten times.",
        "What risks would you check for before putting a {topic} solution in front of real users?",
    ],
}
CASE_TEMPLATES = {
    "easy": [
        "A key business metric has dropped this week. How would you begin to find out why?",
        "A customer reports that something you built is not working. What do you do first?",
    ],
    "medium": [
        "You are given a messy dataset and a vague request from a stakeholder. How do you clarify the need and deliver a useful result?",
        "Two reports show different numbers for the same metric. How do you find the cause and decide which to trust?",
    ],
    "hard": [
        "You must deliver a critical project in half the usual time with limited resources. How do you scope, prioritise and manage the risks?",
        "A system you own fails during peak usage and leadership wants answers within the hour. Walk me through your response and the follow-up.",
    ],
}
BEHAVIORAL_TEMPLATES = [
    "Tell me about a time you had to work under pressure.",
    "Tell me about a time you helped a teammate succeed.",
    "Describe a time you failed at something and what you learned.",
    "Tell me about a time you had to adapt quickly to a change.",
    "Tell me about a time you took the lead in a project or activity.",
    "Describe a time you disagreed with a teammate and how you handled it.",
    "Tell me about something new you taught yourself and how you went about it.",
    "Describe a time you missed a deadline or came close, and what you changed afterwards.",
]
SITUATIONAL_TEMPLATES = [
    "What would you do if you were given two urgent tasks at the same time?",
    "What would you do if a teammate was not contributing to a shared project?",
    "What would you do if you disagreed with your manager's decision?",
    "What would you do if you realised you made a mistake after delivering your work?",
    "What would you do if the instructions for your task were unclear and nobody was available to ask?",
    "What would you do if a teammate asked you to share work that was not yours to share?",
    "What would you do if you found a serious bug just before a demo?",
    "What would you do if your project needed a skill you do not have yet?",
]
INTRO_QUESTION = "Tell me about yourself: your studies, a project or two you're proud of, and what kind of role you are aiming for."

HR_RESUME_TEMPLATES = [
    "Why did you choose your branch or course, and how has it prepared you for the {job_role} role?",
    "What are your two biggest strengths, and one thing you are actively working to improve?",
    "What did you learn from your college or final-year project, and what would you do differently now?",
    "Why are you interested in the {job_role} role, and how does your background prepare you for it?",
    "Walk me through {project} from your resume — what was your role and what did you learn?",
    "Your resume mentions {skill}. How have you used it, and how would it help you as a {job_role}?",
    "What is the achievement from your resume you are most proud of, and why?",
    "Where do you see yourself growing in the {job_role} field over the next few years?",
]


def _difficulty_preference(level: str, difficulty: str) -> List[str]:
    """Wanted difficulty first, then the rest of the level's band nearest-first.
    Never outside the band: if the bank has nothing left in the band, the
    caller generates a question at the right depth instead of jumping to a
    deeper one."""
    rank = interview_config._rank
    band = interview_config.LEVEL_BAND.get(level, DIFFICULTY_LEVELS)
    return sorted(band, key=lambda d: abs(rank(d) - rank(difficulty)))


def _from_bank(skill: str, job_role: str, level: str, difficulty: str,
               asked: List[str], strict_role: bool = True,
               past: Optional[List[str]] = None, fresh_only: bool = False) -> Optional[dict]:
    """
    A bank question for this skill. Questions the student already met in EARLIER sessions
    (`past`) are skipped first; if that leaves nothing, only this session's questions are
    excluded (a repeat is better than no question). Ties are broken at random.
    fresh_only=True never returns a repeat from an earlier session: callers use it to try a
    newly written question before settling for a repeat.
    """
    prefs = _difficulty_preference(level, difficulty)
    seen = list(asked) + [p for p in (past or []) if p not in asked]
    tries = [seen] if (fresh_only or not past) else [seen, list(asked)]
    for exclude in tries:
        try:
            found = vectorstore.filter_questions(skill, job_role, prefs, exclude,
                                                 strict_role=strict_role, shuffle=True)
        except Exception:
            return None
        if found:
            return found[0]
    return None


def _llm_question(kind: str, asked: List[str], past: Optional[List[str]] = None, **ctx) -> Optional[str]:
    past = past or []
    avoid = "\n".join(f"- {t}" for t in (past[-4:] + list(asked))[-8:]) or "(none)"
    ctx.setdefault("guide", DIFFICULTY_GUIDE.get(ctx.get("difficulty"), ""))
    try:
        prompt = LLM_PROMPTS[kind].format(avoid=avoid, **ctx)
        result = generate_json(prompt, temperature=0.7, max_tokens=140)
    except (LocalLLMError, KeyError):
        return None
    text = _clean_question(str(result.get("question", "")))
    if len(text) < 15 or text in asked or text in past:
        return None
    return text


def _fresh_template(templates: List[str], asked: List[str], past: Optional[List[str]], **fmt) -> Optional[str]:
    """A random template that is new for this student (not asked now or in earlier sessions), else None."""
    fresh = [t.format(**fmt) for t in templates]
    fresh = [t for t in fresh if t not in asked and t not in (past or [])]
    return random.choice(fresh) if fresh else None


def _first_unused(templates: List[str], asked: List[str], past: Optional[List[str]] = None, **fmt) -> str:
    """A template not asked yet, chosen at random (preferring ones not seen in earlier sessions)."""
    rendered = [t.format(**fmt) for t in templates]
    unused = [t for t in rendered if t not in asked]
    fresh = [t for t in unused if t not in (past or [])]
    pool = fresh or unused
    if pool:
        return random.choice(pool)
    return rendered[len(asked) % len(rendered)]


def _make(text: str, skill: str, difficulty: str, category: str, level: str) -> dict:
    return {
        "question_text": _clean_question(text),
        "skill": skill,
        "difficulty": difficulty,
        "category": category,
        "is_stretch": interview_config.is_stretch(level, difficulty),
        "is_followup": False,
    }


def _technical_from_plan(skills, top_skill, job_role, experience_level, projects,
                         plan_index, asked, difficulty, level, category,
                         personalize_first: bool, past: Optional[List[str]] = None) -> dict:
    """Technical question following the role-aware skill plan (resume + job role)."""
    skill = pick_next_skill(skills, top_skill, plan_index, job_role)

    # AI first: write a new question for this candidate (bank questions only as examples).
    text = _synthesize("technical", skill, job_role, level, difficulty, asked,
                       experience_level=experience_level, skills=skills,
                       project=projects[plan_index % len(projects)] if projects else "", past=past)
    if text:
        return _make(text, skill, difficulty, category, level)

    with timed("question retrieval (bank)"):
        row = _from_bank(skill, job_role, level, difficulty, asked, strict_role=False, past=past, fresh_only=True)
        if row is None and past:
            # Every bank question on this skill was already met in an earlier session:
            # write a new one (AI, then a fresh template) before repeating an old one.
            text = _llm_question("topic", asked, past=past, topic=skill, job_role=job_role, difficulty=difficulty)
            if text and not _on_topic(text, skill):
                text = None
            text = text or _fresh_template(TOPIC_TEMPLATES[difficulty], asked, past, topic=skill, job_role=job_role)
            if text:
                return _make(text, skill, difficulty, category, level)
            row = _from_bank(skill, job_role, level, difficulty, asked, strict_role=False, past=past)
        if row is None:
            # Skill has no unused question in the bank -> semantic neighbour.
            try:
                sem = vectorstore.retrieve_questions(
                    skill=skill, job_role=job_role, difficulty=difficulty,
                    exclude_texts=list(asked) + list(past or []), k=3)
            except Exception:
                sem = []
            band = interview_config.LEVEL_BAND.get(level, DIFFICULTY_LEVELS)
            sem = [c for c in sem if c.get("difficulty") in band] or sem
            row = random.choice(sem) if sem else None
        if row is None:
            row = _from_bank("General", "Any", level, difficulty, asked, past=past)

    if row is None:
        text = _llm_question("topic", asked, past=past, topic=skill, job_role=job_role, difficulty=difficulty)
        if text and not _on_topic(text, skill):
            text = None          # the model drifted off the skill: use a template instead
        text = text or _first_unused(TOPIC_TEMPLATES[difficulty], asked, past=past, topic=skill, job_role=job_role)
        return _make(text, skill, difficulty, category, level)

    seed_text, seed_skill = row["text"], row["skill"]
    difficulty = row.get("difficulty") or difficulty

    do_personalize = PERSONALIZE_MODE == "all" or (PERSONALIZE_MODE == "first" and personalize_first)
    if not do_personalize:
        return _make(seed_text, seed_skill, difficulty, category, level)

    prompt = GENERATION_PROMPT.format(
        seed_question=seed_text, skill=seed_skill, job_role=job_role,
        experience_level=experience_level, project=projects[0] if projects else "",
    )
    with timed("question personalisation (LLM)"):
        try:
            result = generate_json(prompt, max_tokens=QUESTION_MAX_TOKENS)
            text = str(result.get("question", "")).strip() or seed_text
        except LocalLLMError:
            text = seed_text
    if not _on_topic(text, seed_skill) or _too_similar(text, asked):
        text = seed_text         # reworded question drifted off the skill or repeats one already asked: keep the bank wording
    return _make(text, seed_skill, difficulty, category, level)


def generate_question(
    skills: List[str],
    top_skill: Optional[str],
    job_role: str,
    experience_level: str,
    projects: List[str],
    question_number: int,
    asked_texts: List[str],
    last_difficulty: Optional[str] = None,
    last_overall_score: Optional[int] = None,
    config: Optional[dict] = None,
    recent_scores: Optional[List[int]] = None,
    category_history: Optional[list] = None,
    past_texts: Optional[List[str]] = None,
) -> dict:
    """
    Returns {"question_text", "skill", "difficulty", "category", "is_stretch"}.

    `config` is the normalised interview config (interview_config.normalize);
    omitted -> a plain technical resume+role interview at medium level.
    Never raises: bank -> LLM -> template, so the interview can always go on.

    `past_texts` are questions this student met in EARLIER sessions. They are avoided where
    possible, so starting a new interview with the same settings gives new questions.
    """
    config = config or DEFAULT_CONFIG
    past = list(past_texts or [])
    level = config["level"]
    # Adaptive: the kind of question depends on how the student did on each kind so far.
    category, cat_idx = interview_config.choose_category(config, question_number, category_history)

    difficulty = next_difficulty(last_difficulty, last_overall_score, level, recent_scores)
    if category == "domain":
        # Domain questions inside an HR interview probe knowledge/mindset, not depth.
        difficulty = min(difficulty, "medium", key=interview_config._rank)

    if category in ("behavioral", "situational"):
        skill = interview_config.LABELS[category]
        text = _synthesize(category, skill, job_role, level, difficulty, asked_texts,
                           experience_level=experience_level, skills=skills,
                           project=projects[question_number % len(projects)] if projects else "", past=past)
        if text:
            return _make(text, skill, difficulty, category, level)
        row = _from_bank(skill, job_role, level, difficulty, asked_texts, past=past)
        if row:
            return _make(row["text"], skill, row["difficulty"], category, level)
        text = _llm_question(category, asked_texts, past=past, job_role=job_role, difficulty=difficulty) \
            or _first_unused(BEHAVIORAL_TEMPLATES if category == "behavioral" else SITUATIONAL_TEMPLATES,
                             asked_texts, past=past)
        return _make(text, skill, difficulty, category, level)

    if category == "case":
        text = _synthesize("case", "Case Study", job_role, level, difficulty, asked_texts,
                           experience_level=experience_level, skills=(config.get("topics") or skills), past=past)
        if text:
            return _make(text, "Case Study", difficulty, category, level)
        row = _from_bank("Case Study", job_role, level, difficulty, asked_texts, past=past)
        if row:
            return _make(row["text"], "Case Study", row["difficulty"], category, level)
        text = _llm_question("case", asked_texts, past=past, job_role=job_role, difficulty=difficulty,
                             context=", ".join((config.get("topics") or skills)[:4]) or job_role) \
            or _first_unused(CASE_TEMPLATES[difficulty], asked_texts, past=past)
        return _make(text, "Case Study", difficulty, category, level)

    if category == "topic":
        topics = config.get("topics") or [top_skill or "your main skill"]
        topic = topics[cat_idx % len(topics)]
        text = _synthesize("technical", topic, job_role, level, difficulty, asked_texts,
                           experience_level=experience_level, skills=skills,
                           project=projects[cat_idx % len(projects)] if projects else "", past=past)
        if text:
            return _make(text, topic, difficulty, category, level)
        row = _from_bank(topic, job_role, level, difficulty, asked_texts, strict_role=False, past=past, fresh_only=True)
        if row is None and past:
            # Bank questions on this topic were all met before: try a new one before repeating.
            text = _llm_question("topic", asked_texts, past=past, topic=topic, job_role=job_role, difficulty=difficulty)
            if text and not _on_topic(text, topic):
                text = None
            text = text or _fresh_template(TOPIC_TEMPLATES[difficulty], asked_texts, past, topic=topic, job_role=job_role)
            if text:
                return _make(text, topic, difficulty, category, level)
            row = _from_bank(topic, job_role, level, difficulty, asked_texts, strict_role=False, past=past)
        if row:
            return _make(row["text"], topic, row["difficulty"], category, level)
        text = _llm_question("topic", asked_texts, past=past, topic=topic, job_role=job_role, difficulty=difficulty)
        if text and not _on_topic(text, topic):
            text = None
        text = text or _first_unused(TOPIC_TEMPLATES[difficulty], asked_texts, past=past, topic=topic, job_role=job_role)
        return _make(text, topic, difficulty, category, level)

    if category == "resume_role" and config.get("interview_type") == "hr":
        # Classic fresher opener: every HR practice session starts the same
        # familiar way, so students can rehearse their introduction.
        if cat_idx == 0 and INTRO_QUESTION not in asked_texts:
            return _make(INTRO_QUESTION, "Resume & Role", "easy", category, level)
        project = projects[cat_idx % len(projects)] if projects else ""
        skill_name = (skills[cat_idx % len(skills)] if skills else (top_skill or "your main skill"))
        text = _llm_question("resume_role", asked_texts, past=past, job_role=job_role, difficulty=difficulty,
                             experience_level=experience_level,
                             skills=", ".join(skills[:6]) or "n/a", project=project) \
            or _first_unused(
                [t for t in HR_RESUME_TEMPLATES if project or "{project}" not in t],
                asked_texts, past=past, job_role=job_role, project=project, skill=skill_name)
        return _make(text, "Resume & Role", difficulty, category, level)

    # Technical "resume + role", and HR "domain" questions: follow the skill plan.
    plan_index = cat_idx if category in ("resume_role", "domain") else question_number
    return _technical_from_plan(
        skills, top_skill, job_role, experience_level, projects, plan_index,
        asked_texts, difficulty, level, category,
        personalize_first=(question_number == 0), past=past,
    )


# ---------------------------------------------------------------------------
# Follow-up questions (built from the candidate's own answer)
# ---------------------------------------------------------------------------

FOLLOWUP_PROMPT = """You are interviewing a candidate for a "{job_role}" role ({interview_type} interview, {level} level).

Question asked: {question}
Candidate's answer: \"\"\"{answer}\"\"\"
Points the answer made: {covered}
Important points it did NOT mention: {missing}

Ask ONE short follow-up question (max 25 words) that builds directly on THEIR answer: pick up something specific they said and ask for a concrete example, the reason behind it, or how it worked in practice — or, if a better fit, gently probe one of the points they did not mention.
Tone: {tone}. Do not repeat the original question and do not judge or praise the answer.

Return ONLY JSON: {{"question": "..."}}"""

FOLLOWUP_TONE = {
    "low": "gentle and simple, a beginner can answer it",
    "medium": "practical and curious",
    "hard": "probing — challenge the reasoning, trade-offs and edge cases",
}


def generate_followup(last: dict, job_role: str, level: str, interview_type: str,
                      asked_texts: List[str]) -> Optional[dict]:
    """
    One follow-up on the answer just given. `last` has: question_text,
    answer_text, covered, missing, skill, difficulty, category, is_stretch.
    The follow-up keeps its parent's skill, difficulty, category and stretch
    flag (so a follow-up to a stretch question is protected the same way).
    Returns None if there is nothing sensible to ask.
    """
    covered = [c for c in (last.get("covered") or []) if c]
    missing = [m for m in (last.get("missing") or []) if m]
    text = None
    with timed("follow-up question (LLM)"):
        try:
            prompt = FOLLOWUP_PROMPT.format(
                job_role=job_role, interview_type=interview_type, level=level,
                question=last["question_text"], answer=(last.get("answer_text") or "")[:1500],
                covered="; ".join(covered) or "(nothing specific)",
                missing="; ".join(missing) or "(nothing noted)",
                tone=FOLLOWUP_TONE.get(level, FOLLOWUP_TONE["medium"]),
            )
            result = generate_json(prompt, max_tokens=90)
            text = _clean_question(str(result.get("question", "")))
        except LocalLLMError:
            text = None
    if not text or len(text) < 15 or text in asked_texts:
        # No model: build a plain follow-up from the evaluator's own lists.
        if covered:
            text = f"Following up on your point — \"{covered[0].rstrip('.')}\" — can you walk me through a concrete example?"
        elif missing:
            text = f"Can you also tell me about {missing[0].rstrip('.').lower()}?"
        else:
            return None
        if text in asked_texts:
            return None
    return {
        "question_text": text,
        "skill": last["skill"],
        "difficulty": last["difficulty"],
        "category": last.get("category") or "resume_role",
        "is_stretch": bool(last.get("is_stretch")),
        "is_followup": True,
    }
