"""
Interview configuration (Stage 11): what KIND of interview the candidate
asked for, and how hard it should be.

  interview_type : "hr" | "technical"
  focus          : which question sources to draw from (several allowed,
                   rotated round-robin)
      HR        -> resume_role | behavioral | situational
      Technical -> topic | resume_role | case
  topics         : only for technical "topic" focus, e.g. ["Power BI", "SQL"]
  domain_mix     : HR only — every 3rd HR question is a light job-domain
                   question, to gauge domain knowledge / mindset
  level          : "low" | "medium" | "hard"

Pure data + helpers, no I/O, so it can be unit-tested on its own.
"""

from typing import List, Optional

INTERVIEW_TYPES = ["hr", "technical"]

HR_FOCUSES = ["resume_role", "behavioral", "situational"]
TECH_FOCUSES = ["topic", "resume_role", "case"]
DEFAULT_FOCUS = {
    "hr": ["resume_role", "behavioral", "situational"],
    "technical": ["resume_role"],
}

DIFFICULTY_ORDER = ["easy", "medium", "hard"]
LEVELS = ["low", "medium", "hard"]

# For each level: the question difficulties it may use, and where it starts.
#   low    -> easy, stepping up to medium for strong answers
#   medium -> easy..hard, starts at medium
#   hard   -> medium..hard, starts at hard
LEVEL_BAND = {
    "low": ["easy", "medium"],
    "medium": ["easy", "medium", "hard"],
    "hard": ["medium", "hard"],
}
LEVEL_START = {"low": "easy", "medium": "medium", "hard": "hard"}
# The deepest difficulty that is "fair game" for the level. Anything
# deeper is a *stretch* question (see is_stretch()).
LEVEL_NATURAL_MAX = {"low": "easy", "medium": "medium", "hard": "hard"}

LABELS = {
    "resume_role": "Resume + role",
    "behavioral": "Behavioral",
    "situational": "Situational",
    "topic": "Topic",
    "case": "Case study",
    "domain": "Job domain",
}


def _rank(difficulty: str) -> int:
    return DIFFICULTY_ORDER.index(difficulty) if difficulty in DIFFICULTY_ORDER else 1


def is_stretch(level: str, difficulty: str) -> bool:
    """
    True when a question is deeper than the interview level promised —
    e.g. a medium question in a LOW interview. Stretch questions are
    asked to see how far a strong candidate can go, but a weak answer to
    one is never held against the candidate (see feedback_agent).
    """
    if level not in LEVEL_NATURAL_MAX:
        return False
    return _rank(difficulty) > _rank(LEVEL_NATURAL_MAX[level])


def clamp_to_band(level: str, difficulty: str) -> str:
    band = LEVEL_BAND.get(level, DIFFICULTY_ORDER)
    if difficulty in band:
        return difficulty
    # Nearest allowed difficulty.
    return min(band, key=lambda d: abs(_rank(d) - _rank(difficulty)))


def parse_csv(value: Optional[str]) -> List[str]:
    return [p.strip() for p in (value or "").split(",") if p.strip()]


def normalize(interview_type: str, focus: Optional[List[str]], topics: Optional[List[str]],
              level: str, domain_mix: bool, followups: bool = True) -> dict:
    """
    Validates and fills defaults. Raises ValueError with a user-readable
    message (the route turns it into a 400).
    """
    interview_type = (interview_type or "technical").lower()
    if interview_type not in INTERVIEW_TYPES:
        raise ValueError(f"Interview type must be one of: {', '.join(INTERVIEW_TYPES)}.")

    level = (level or "medium").lower()
    if level not in LEVELS:
        raise ValueError(f"Level must be one of: {', '.join(LEVELS)}.")

    allowed = HR_FOCUSES if interview_type == "hr" else TECH_FOCUSES
    focus = [f.strip().lower() for f in (focus or []) if f and f.strip()]
    bad = [f for f in focus if f not in allowed]
    if bad:
        raise ValueError(
            f"Invalid focus for a {interview_type} interview: {', '.join(bad)}. "
            f"Choose from: {', '.join(allowed)}."
        )
    focus = list(dict.fromkeys(focus)) or list(DEFAULT_FOCUS[interview_type])

    clean_topics: List[str] = []
    for t in topics or []:
        t = t.strip()
        if t and t.lower() not in [c.lower() for c in clean_topics]:
            clean_topics.append(t[:60])
    clean_topics = clean_topics[:6]

    if interview_type == "technical" and "topic" in focus and not clean_topics:
        raise ValueError("Enter at least one topic (e.g. Power BI, SQL) for a topic-based interview.")
    if "topic" not in focus:
        clean_topics = []

    return {
        "interview_type": interview_type,
        "focus": focus,
        "topics": clean_topics,
        "level": level,
        "domain_mix": bool(domain_mix) if interview_type == "hr" else False,
        "followups": bool(followups),
    }


def _plain_category(config: dict, n: int) -> str:
    """Category of question #n (0-based) — domain slots first, else focus rotation."""
    focus = config["focus"]
    if config.get("interview_type") == "hr" and config.get("domain_mix"):
        if n % 3 == 2:
            return "domain"
        # Rotate the chosen focuses over the NON-domain slots only, so that
        # taking every 3rd slot for domain questions never starves a focus.
        return focus[(n - n // 3) % len(focus)]
    return focus[n % len(focus)]


def category_for(config: dict, question_number: int) -> tuple:
    """
    Which kind of question comes at position `question_number` (0-based)?
    Returns (category, index_within_category).

    Focuses rotate round-robin. In an HR interview with domain_mix on,
    every 3rd question (#3, #6, ...) is a job-domain question and the
    chosen focuses share the remaining slots.
    """
    category = _plain_category(config, question_number)
    idx = sum(1 for n in range(question_number) if _plain_category(config, n) == category)
    return category, idx


# ---------------------------------------------------------------------------
# Adaptive question kind
# ---------------------------------------------------------------------------
WEAK_BELOW = 6.0     # a kind averaging under this is "weak" -> practise it more
MAX_IN_A_ROW = 2     # never ask the same kind more than twice running


def _active_categories(config: dict) -> list:
    """Kinds that may appear: the chosen focuses (+ job-domain in HR with domain_mix)."""
    cats = list(config["focus"])
    if config.get("interview_type") == "hr" and config.get("domain_mix"):
        cats.append("domain")
    return cats


def choose_category(config: dict, question_number: int, history: Optional[list] = None) -> tuple:
    """
    Adaptive version of category_for(). `history` is the list of (category,
    score_or_None) for the MAIN questions asked so far, oldest first
    (follow-ups, stretch and coding questions excluded by the caller).

      1. Coverage first: while the plan's first pass over every chosen kind
         is unfinished (or there is no score data), follow the normal rotation,
         so the student always meets every kind they picked.
      2. After that, alternate: a "practice slot" goes to the student's weakest
         kind (average score below WEAK_BELOW), the next slot follows the
         normal rotation so strong kinds are not forgotten.
      3. Never the same kind more than MAX_IN_A_ROW times in a row.

    Returns (category, index_within_category) like category_for(). With no
    history it behaves exactly like category_for().
    """
    plain, _ = category_for(config, question_number)
    history = history or []
    cats = _active_categories(config)
    asked = [c for c, _s in history]

    def _idx(cat):
        return sum(1 for c in asked if c == cat)

    if len(cats) < 2 or question_number < len(cats) or not all(c in asked for c in cats):
        return plain, _idx(plain)

    # average score per kind (scored answers only)
    avg = {}
    for c in cats:
        sc = [s for k, s in history if k == c and s is not None]
        if sc:
            avg[c] = sum(sc) / len(sc)
    weak = [c for c in avg if avg[c] < WEAK_BELOW]

    practice_slot = (question_number - len(cats)) % 2 == 0
    choice = plain
    if weak and practice_slot:
        choice = min(weak, key=lambda c: avg[c])

    if len(asked) >= MAX_IN_A_ROW and all(c == choice for c in asked[-MAX_IN_A_ROW:]):
        alt = [c for c in cats if c != choice]
        # next-weakest, else the normal rotation's pick, else any other kind
        alt.sort(key=lambda c: avg.get(c, 99))
        choice = plain if plain != choice else alt[0]
    return choice, _idx(choice)
