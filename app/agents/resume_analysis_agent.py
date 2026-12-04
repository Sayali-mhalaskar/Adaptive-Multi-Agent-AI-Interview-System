"""
Resume Analysis Agent (slide 7: "Parses resume, extracts skills — LLM +
Embeddings").

Two things this agent does now:
  1. analyze_resume() — extracts skills, projects, experience level from
     the resume text. No job role is known yet at this point (Stage 7:
     the candidate only picks their academic branch at upload time), so
     "top_skill" is the candidate's single strongest/most prominent skill
     rather than "most relevant to a target role".
  2. suggest_job_roles() — given the extracted skills + branch, suggests
     which job roles (from the platform's fixed role list) the candidate
     is best suited to interview for. The candidate picks one of these
     via POST /resume/{id}/select-role before starting an interview.

The embeddings half (sentence-transformers + ChromaDB for resume-role
semantic matching, slide 6) is used here only as a *fallback* signal for
suggest_job_roles() when the local LLM is unreachable — see
_fallback_suggest_roles() below, which scores roles by how often a
candidate's skills co-occur with each role in the seed question bank.
"""

import re
from typing import List, Optional

from .. import vectorstore
from ..timing import timed
from .local_llm import generate_json, LocalLLMError

MAX_RESUME_CHARS = 6000  # keep the prompt small — small local models have a short effective context
ANALYSIS_MAX_TOKENS = 400   # skills + projects + level, with headroom
SUGGEST_ROLES_MAX_TOKENS = 60  # just a short JSON list of role names

ANALYSIS_PROMPT = """You are a resume analysis engine for a technical interview platform.
Read the resume text below. The candidate's academic branch is {branch}.

Return ONLY a JSON object with exactly these keys:
- "skills": array of up to 10 technical skills found in the resume (strings, no duplicates). Include hardware/electronics skills when present (e.g. Embedded C, Verilog, 8051, Arduino, VLSI, PCB design, Analog Electronics)
- "projects": array of up to 5 short project names/descriptions (strings, each under 12 words). Only the candidate's OWN hands-on projects (academic, personal, internship or work projects). Do NOT list patents, research papers, publications, books, certifications, courses, awards, talks or anything credited to someone else.
- "experience_level": one of "fresher", "junior", "mid", "senior"
- "top_skill": the single strongest/most prominent skill, chosen from "skills"

Resume text:
\"\"\"
{resume_text}
\"\"\"

Respond with JSON only. No explanation, no markdown fences."""

SUGGEST_ROLES_PROMPT = """You are a career-matching engine for a technical interview platform.
Given a candidate's skills, experience level, and academic branch, pick the {top_n} job
roles (mixing software, hardware, core-engineering and management roles is fine when the skills support it) from the AVAILABLE ROLES list below that this candidate is best suited to interview for,
ordered best-fit first.

Academic branch: {branch}
Experience level: {experience_level}
Skills: {skills}

AVAILABLE ROLES (pick only from this list, copy the text exactly):
{available_roles}

Return ONLY a JSON object: {{"suggested_roles": ["...", "...", "..."]}}
Respond with JSON only. No explanation, no markdown fences."""

# Rough branch -> role affinity used only as a last-resort default when
# neither the LLM nor the seed-question-bank scoring produces anything
# (e.g. a resume with no recognizable skills at all).
BRANCH_DEFAULT_ROLES = {
    "CS": ["Backend Developer", "Full Stack Developer", "Data Scientist"],
    "IT": ["DevOps Engineer", "Backend Developer", "QA / Test Engineer"],
    "ECE": ["Embedded Engineer", "Electronics / Hardware Engineer", "VLSI / Digital Design Engineer"],
    "EEE": ["Electrical Design Engineer", "Control & Automation Engineer", "Embedded Engineer"],
    "Mech": ["Mechanical Design Engineer", "Production / Manufacturing Engineer", "Control & Automation Engineer"],
    "Civil": ["Structural Engineer", "Site / Construction Engineer"],
    "Chem": ["Process Engineer", "Production / Manufacturing Engineer", "Data Analyst"],
    "MBA": ["Business Analyst", "Marketing Executive", "Finance Analyst"],
    "Other": ["Embedded Engineer", "Backend Developer", "Data Analyst"],
}


# Sections that are not the candidate's own hands-on projects (patents are often
# filed by or shared with other people, papers/certificates are not projects).
_EXCLUDED_SECTION = re.compile(
    r"^\W*(patents?|intellectual property|ipr|publications?|research papers?|list of research paper publications?|"
    r"papers? published|book chapters?|books?|conferences?|certifications?|certificates?|"
    r"online certification courses?.*|awards?|achievements?|honou?rs|references?|declaration)\b",
    re.IGNORECASE,
)
_ANY_HEADING = re.compile(
    r"^\W*(summary|profile|objective|career|education|educational|qualification|experience|professional|"
    r"industrial|work|internships?|projects?|academic projects?|skills?|technical skills?|teaching|research|"
    r"expert|personal|languages?|interests?|hobbies|training|extra.?curricular|activities|"
    r"patents?|publications?|certifications?|awards?|achievements?|references?|declaration|book|online|list|"
    r"intellectual)\b",
    re.IGNORECASE,
)


def _is_heading(line: str) -> bool:
    t = line.strip()
    if not t or len(t) > 70:
        return False
    return bool(_ANY_HEADING.match(t)) or (t.isupper() and not any(c.isdigit() for c in t) and len(t) <= 40)


def strip_non_project_sections(text: str) -> str:
    """Removes Patents / Publications / Certifications / Awards sections (up to the
    next heading) so the model cannot mistake them for the candidate's projects."""
    out, skipping = [], False
    for line in text.splitlines():
        t = line.strip()
        if _EXCLUDED_SECTION.match(t) and len(t) <= 70:
            skipping = True
            continue
        if skipping and _is_heading(line):
            skipping = False
        if not skipping:
            out.append(line)
    return "\n".join(out)


def analyze_resume(resume_text: str, branch: str) -> dict:
    """
    Returns a dict matching schemas.ExtractedProfile:
        {"skills": [...], "projects": [...], "experience_level": "...", "top_skill": "..."}

    Raises LocalLLMError if the local model is unreachable or returns
    something unusable — callers should catch this and mark the resume's
    analysis_status as "failed" rather than crash the request.
    """
    cleaned = strip_non_project_sections(resume_text)
    # Never let filtering leave (almost) nothing for the model to read.
    if len(cleaned.strip()) < 200:
        cleaned = resume_text
    trimmed_text = cleaned[:MAX_RESUME_CHARS]
    prompt = ANALYSIS_PROMPT.format(branch=branch, resume_text=trimmed_text)

    with timed("resume analysis (LLM)"):
        result = generate_json(prompt, max_tokens=ANALYSIS_MAX_TOKENS)
    return _validate_and_clean(result)


def _validate_and_clean(result: dict) -> dict:
    skills = [str(s).strip() for s in result.get("skills", []) if str(s).strip()][:10]
    projects = [str(p).strip() for p in result.get("projects", [])
                if str(p).strip() and not re.search(r"\b(patent|patented|granted|filed)\b", str(p), re.I)][:5]

    experience_level = str(result.get("experience_level", "unknown")).strip().lower()
    if experience_level not in {"fresher", "junior", "mid", "senior"}:
        experience_level = "unknown"

    top_skill = result.get("top_skill")
    top_skill = str(top_skill).strip() if top_skill else None
    if top_skill and top_skill not in skills:
        # Model invented a skill not in its own list — fall back to the first extracted skill.
        top_skill = skills[0] if skills else None
    if not top_skill and skills:
        top_skill = skills[0]

    return {
        "skills": skills,
        "projects": projects,
        "experience_level": experience_level,
        "top_skill": top_skill,
    }


def suggest_job_roles(
    skills: List[str],
    experience_level: str,
    branch: str,
    available_roles: List[str],
    top_n: int = 3,
) -> List[str]:
    """
    Suggests up to `top_n` roles from `available_roles`, best-fit first.
    Never raises — degrades LLM -> seed-question-bank scoring -> branch
    defaults, so the candidate always has something to choose from.
    """
    try:
        prompt = SUGGEST_ROLES_PROMPT.format(
            top_n=top_n, branch=branch, experience_level=experience_level,
            skills=", ".join(skills) or "none listed",
            available_roles="\n".join(f"- {r}" for r in available_roles),
        )
        with timed("role suggestion (LLM)"):
            result = generate_json(prompt, max_tokens=SUGGEST_ROLES_MAX_TOKENS)
        suggested = [str(r).strip() for r in result.get("suggested_roles", [])]
        # Only trust roles the model actually copied correctly from the list.
        valid = [r for r in suggested if r in available_roles]
        # Dedupe while preserving order.
        seen = set()
        valid = [r for r in valid if not (r in seen or seen.add(r))]
        if valid:
            return valid[:top_n]
    except LocalLLMError:
        pass

    return _fallback_suggest_roles(skills, branch, available_roles, top_n)


def _fallback_suggest_roles(
    skills: List[str], branch: str, available_roles: List[str], top_n: int
) -> List[str]:
    """
    No LLM available: score each role by how often the candidate's skills
    co-occur with that role in the seed question bank (vectorstore's JSON
    file — a plain read, no embeddings/ChromaDB needed). Falls back further
    to a fixed branch->role default if nothing matches at all.
    """
    try:
        seed_questions = vectorstore.list_questions()
    except Exception:
        seed_questions = []

    skill_set = {s.lower() for s in skills}
    role_scores = {role: 0 for role in available_roles}
    for q in seed_questions:
        if q.get("skill", "").lower() in skill_set and q.get("role") in role_scores:
            role_scores[q["role"]] += 1

    ranked = sorted(available_roles, key=lambda r: role_scores[r], reverse=True)
    if role_scores[ranked[0]] > 0:
        return ranked[:top_n]

    defaults = [r for r in BRANCH_DEFAULT_ROLES.get(branch, []) if r in available_roles]
    if defaults:
        return defaults[:top_n]

    return available_roles[:top_n]
