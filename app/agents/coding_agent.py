"""
Practical Questions Agent — the "write the code on a notepad" part of an interview.

These are not a separate round: they are simply the last questions of the
interview. After the normal questions, a candidate who opted in gets a
couple of practical problems (see main.PRACTICAL_QUESTIONS), one at a time,
and a plain editor. Scoring is deferred to report time, like every answer. This module has two jobs:

  1. pick_problem(): choose a problem from app/data/coding_problems.json that
     matches the chosen language, the interview level (easy / medium / hard)
     and, as a tie-breaker, the candidate's skills/topics/role. No LLM is
     needed, so the round works even when the LLM is down.

  2. evaluate_code(): review the submitted code. The code is NEVER executed
     (running a stranger's code on the server is unsafe). Instead:
       * cheap deterministic checks run first — Python code is parsed with
         ast.parse (reports real syntax errors), other languages get a
         bracket-balance check, placeholder / near-empty code is caught;
       * the local LLM then reads the code against the problem's checklist of
         expected points and reports bugs it finds by tracing the examples;
       * code applies caps (syntax error, bugs, missing points, no edge-case
         handling) so a fluent-looking but broken solution can't score high.

Scores reuse the existing three columns on a turn:
    score_technical     -> Correctness  (does the logic solve the problem?)
    score_communication -> Code quality & explanation (readability + approach write-up)
    score_confidence    -> Edge cases   (empty input, duplicates, boundaries)
"""

import ast
import json
import random
import re
from pathlib import Path
from typing import List, Optional, Tuple

from .local_llm import generate_json
from .response_evaluation_agent import _clamp, _as_list, _overall

PROBLEMS_PATH = Path(__file__).resolve().parent.parent / "data" / "coding_problems.json"

LANGUAGES = {
    "python": "Python",
    "javascript": "JavaScript",
    "java": "Java",
    "cpp": "C++",
    "sql": "SQL",
    "embedded_c": "Embedded C",   # hardware track: C for microcontrollers
    "verilog": "Verilog",         # hardware track: RTL / digital design
    "worked": "Worked solution",  # non-software roles: calculation / case problems, answered in text
}
# Languages that have their own problem set in coding_problems.json ("kind").
# Everything else (python, java, ...) shares the general algorithm problems.
SPECIAL_KINDS = {"sql", "embedded_c", "verilog", "worked"}
HARDWARE_LANGUAGES = {"embedded_c", "verilog"}
# "worked" problems are not code: Mechanical, Civil, Chemical, Electrical design, Production,
# Marketing, Finance and HR candidates show their working (formula, numbers, units, answer).
# Each such problem lists the roles it suits in its "roles" field.
WORKED_LANGUAGE = "worked"
DIFFICULTY_ORDER = ["easy", "medium", "hard"]
DEFAULT_LANGUAGE = "python"
LEVEL_TO_DIFFICULTY = {"low": "easy", "medium": "medium", "hard": "hard"}

# Marker that separates the code from the optional written explanation
# inside InterviewTurn.answer_text (the DB keeps one text field per answer).
EXPLANATION_MARKER = "\n\n=== Candidate's explanation ===\n"
MAX_SUBMISSION_CHARS = 20000

_problems_cache: Optional[List[dict]] = None


def normalize_language(language: Optional[str]) -> str:
    language = (language or DEFAULT_LANGUAGE).strip().lower()
    if language not in LANGUAGES:
        raise ValueError(f"Coding language must be one of: {', '.join(LANGUAGES)}.")
    return language


def _load_problems() -> List[dict]:
    global _problems_cache
    if _problems_cache is None:
        _problems_cache = json.loads(PROBLEMS_PATH.read_text(encoding="utf-8"))
    return _problems_cache


def worked_roles() -> set:
    """Roles that have worked-solution problems (these roles get no software coding option)."""
    return {r for p in _load_problems() if p["kind"] == WORKED_LANGUAGE for r in p.get("roles", [])}


def get_problem(problem_id: Optional[str]) -> Optional[dict]:
    return next((p for p in _load_problems() if p["id"] == problem_id), None)


# ---------------------------------------------------------------------------
# Choosing the problem
# ---------------------------------------------------------------------------

def pick_problem(language: str, level: str, skills: List[str], topics: List[str],
                 job_role: str, exclude_ids: Optional[List[str]] = None) -> dict:
    """Returns {"problem_id", "title", "difficulty", "skill", "question_text", "expected_points"}."""
    language = normalize_language(language)
    kind = language if language in SPECIAL_KINDS else "general"
    wanted_difficulty = LEVEL_TO_DIFFICULTY.get(level, "medium")

    exclude = set(exclude_ids or [])
    candidates = [p for p in _load_problems() if p["kind"] == kind]
    if kind == WORKED_LANGUAGE:                # only problems written for this candidate's role
        candidates = [p for p in candidates if job_role in p.get("roles", [])]
        if not candidates:
            raise ValueError(f"There are no worked problems for the role '{job_role}'.")

    pool = [p for p in candidates if p["difficulty"] == wanted_difficulty and p["id"] not in exclude]
    if not pool:  # defensive: not-yet-asked problems, nearest difficulty first
        fresh = [p for p in candidates if p["id"] not in exclude]
        if fresh:
            want_i = DIFFICULTY_ORDER.index(wanted_difficulty)
            best = min(abs(DIFFICULTY_ORDER.index(p["difficulty"]) - want_i) for p in fresh)
            pool = [p for p in fresh if abs(DIFFICULTY_ORDER.index(p["difficulty"]) - want_i) == best]
    if not pool:  # last resort: the bank is exhausted, allow a repeat
        pool = candidates

    context = " ".join(list(skills or []) + list(topics or []) + [job_role or ""]).lower()

    def relevance(p: dict) -> int:
        return sum(1 for tag in p["tags"] if tag in context)

    random.shuffle(pool)                       # random among equals
    problem = max(pool, key=relevance)         # most relevant first

    lang_name = LANGUAGES[language]
    if language == "sql":
        how = "Write your query in SQL."
        closing = "Afterwards, briefly explain your approach and its time complexity."
    elif language == "embedded_c":
        how = ("Write your solution in Embedded C (plain C for a microcontroller: no malloc, no printf, "
               "no floating point; use the register names given in the problem).")
        closing = "Afterwards, briefly explain your design: which variables are shared with interrupts, and any timing or memory limits."
    elif language == "verilog":
        how = "Write your solution as synthesizable Verilog (use the module name and ports given in the problem)."
        closing = "Afterwards, briefly explain your design: the clocking and reset choice, and the states or registers you used."
    elif language == WORKED_LANGUAGE:
        how = ("Show your working step by step: the data given, the formula you use, the substitution "
               "with units, and the final answer. Finish with a one-line sanity check.")
        closing = "Afterwards, state your assumptions and what you would change if one of the inputs were different."
    else:
        how = (f"Write your solution in {lang_name} (use your language's equivalents for any "
               f"Python-style names or types in the examples).")
        closing = "Afterwards, briefly explain your approach and its time complexity."
    run_note = "" if language == WORKED_LANGUAGE else "You can't run it here, so trace it on the examples yourself. "
    question_text = (
        f"Practical question: {problem['title']}\n\n{problem['statement']}\n\n{how} "
        f"{run_note}{closing}"
    )
    return {
        "problem_id": problem["id"],
        "title": problem["title"],
        "difficulty": problem["difficulty"],
        "skill": lang_name if language == WORKED_LANGUAGE else f"{lang_name} coding",
        "question_text": question_text,
        "expected_points": problem["expected_points"],
    }


# ---------------------------------------------------------------------------
# Evaluating the submission
# ---------------------------------------------------------------------------

def split_submission(submission: str) -> Tuple[str, str]:
    code, _, explanation = (submission or "").partition(EXPLANATION_MARKER)
    return code.strip("\n"), explanation.strip()


def _strip_strings(code: str) -> str:
    return re.sub(r"(\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')", '""', code)


def _strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    return re.sub(r"//[^\n]*", "", code)


def _hardware_syntax_error(language: str, code: str) -> Optional[str]:
    """Cheap structural checks for Embedded C and Verilog (nothing is compiled)."""
    text = _strip_comments(code)
    if language == "embedded_c":
        text = _strip_strings(text)     # C char/string literals; Verilog's 4'b0101 would confuse this
    else:
        if not re.search(r"\bmodule\b", text) or not re.search(r"\bendmodule\b", text):
            return "a Verilog design needs 'module' ... 'endmodule'"
        pairs = [(r"\bbegin\b", r"\bend\b", "begin/end"),
                 (r"\bcase[xz]?\b", r"\bendcase\b", "case/endcase")]
        for open_re, close_re, name in pairs:
            if len(re.findall(open_re, text)) != len(re.findall(close_re, text)):
                return f"unbalanced {name}"
    for open_c, close_c in ("()", "{}", "[]"):
        if text.count(open_c) != text.count(close_c):
            return f"unbalanced '{open_c}{close_c}' brackets"
    return None


def static_checks(language: str, code: str) -> dict:
    """Deterministic, execution-free checks."""
    lines = [ln.strip() for ln in code.splitlines()]
    comment_prefixes = ("#", "//", "--", "/*", "*")
    if language == WORKED_LANGUAGE:
        # Written working: lines starting with "-", "*" or "#" are bullets / headings, not comments.
        meaningful = [ln for ln in lines if ln]
    else:
        meaningful = [ln for ln in lines if ln and not ln.startswith(comment_prefixes)]
    body = "\n".join(meaningful)
    low = body.lower()

    placeholder = (
        not meaningful
        or all(ln in ("pass", "...", "todo", "# todo") for ln in meaningful)
        or bool(re.fullmatch(r"(def .*:\s*)?(pass|\.\.\.)\s*", low))
    )

    if language == "verilog" and not placeholder and not re.search(
            r"\bassign\b|\balways\b|\binitial\b|<=|=", re.sub(r"^\s*module\b[^;]*;", "", low)):
        placeholder = True       # a module with ports but no logic inside

    syntax_error = None
    if language in HARDWARE_LANGUAGES and meaningful:
        syntax_error = _hardware_syntax_error(language, code)
    elif language == "python" and meaningful:
        try:
            ast.parse(code)
        except SyntaxError as exc:
            syntax_error = f"line {exc.lineno}: {exc.msg}"
    elif language in ("javascript", "java", "cpp") and meaningful:
        stripped = _strip_strings(body)
        for open_c, close_c in ("()", "{}", "[]"):
            if stripped.count(open_c) != stripped.count(close_c):
                syntax_error = f"unbalanced '{open_c}{close_c}' brackets"
                break

    if language == WORKED_LANGUAGE:
        produces_output = bool(re.search(r"\d", low))        # a worked answer must contain numbers
    elif language == "sql":
        produces_output = "select" in low
    elif language == "verilog":
        produces_output = bool(re.search(r"\bassign\b|\balways\b|<=|\boutput\b", low))
    elif language == "embedded_c":
        produces_output = bool(re.search(r"\breturn\b|=", low))
    else:
        produces_output = bool(re.search(r"\b(return|print|console\.log|cout|system\.out)\b", low))

    if language == WORKED_LANGUAGE:
        handles_edges = bool(re.search(
            r"assum|check|verify|sanity|units?\b|margin|round|standard|reasonable|limit|if |however|note", low))
    elif language == "verilog":
        handles_edges = bool(re.search(r"\brst|\breset|\bdefault\b|\belse\b|\bfull\b|\bempty\b|\?", low))
    elif language == "embedded_c":
        handles_edges = bool(re.search(
            r"\bif\b|\belse\b|\bdefault\b|== ?0|!= ?0|<=|>=|%|&\s*(0x|\(|~|\w*mask)", low))
    else:
        handles_edges = bool(re.search(
            r"if not |if \(?!|\blen\(|\.length|\.size\(|\bis none\b|== none|\bnull\b|\bempty\b|"
            r"== 0|<= 0|< 1|\bisempty|\bcoalesce\b|\bleft join\b|\bdistinct\b|\bcatch\b|\belse\b",
            low))

    return {
        "meaningful_lines": len(meaningful),
        "placeholder": placeholder,
        "syntax_error": syntax_error,
        "produces_output": produces_output,
        "handles_edges": handles_edges,
    }


PROMPT_TEMPLATE = """You are a strict but encouraging code-review coach helping a student practise for technical interviews. You cannot run the code: read it carefully and trace it by hand on the examples in the problem. Judge ONLY what is written.

Language: {language}
Problem:
\"\"\"
{question_text}
\"\"\"

A good solution should: {expected}

Candidate's code:
\"\"\"
{code}
\"\"\"

Candidate's written explanation (may be empty):
\"\"\"
{explanation}
\"\"\"

Return a JSON object with exactly these keys:
- "correctness": 0-10. Does the logic actually solve the problem on the examples and normal inputs?
- "bugs": up to 3 concrete bugs or wrong behaviours you found, each under 15 words. Use [] if none.
- "covered": which of the expected points above the code satisfies (copy the wording), up to 5.
- "missing": which expected points the code does NOT satisfy (copy the wording), up to 3.
- "quality": 0-10 for readability: sensible names, clear structure, no needless complexity.
- "edge_cases": 0-10 for handling empty input, duplicates, single items and boundaries.
- "feedback": ONE encouraging sentence, max 30 words, naming something specific the student did well in this code (or, if nothing, the first thing to try).

Correctness rubric: 9-10 = correct and efficient; 7-8 = correct with minor issues; 5-6 = mostly right but misses an edge case or is needlessly slow; 3-4 = partial or has a major bug; 0-2 = wrong, empty or off-topic.
Respond with JSON only. No explanation, no markdown fences."""

HARDWARE_NOTES = {
    "embedded_c": (
        "This is EMBEDDED C for a microcontroller. In addition to correctness, check: "
        "bit operations that change only the intended bits (|, & ~mask, ^), hardware registers and variables shared with "
        "interrupts declared volatile, no malloc/printf/floating point, short interrupt routines, wrap-around safety for "
        "counters, and no busy-wait where the problem asks for non-blocking. "
        "For \"edge_cases\" judge boundary values, buffer full/empty, overflow and counter wrap-around."),
    "verilog": (
        "This is synthesizable VERILOG (RTL). In addition to correctness, check: "
        "non-blocking (<=) in clocked blocks and blocking (=) in combinational blocks, no inferred latches (every output "
        "assigned on every path, default cases), correct reset style (async or sync as the problem asks), correct clock "
        "edge, and sensible state encoding for FSMs. "
        "For \"edge_cases\" judge reset behaviour, reaching full/empty or wrap-around, and unusual input combinations."),
}

WORKED_NOTE = (
    "This is NOT a programming task. It is a worked engineering / business problem and the candidate's 'code' is "
    "their written working. Mark it like an examiner: check the formula chosen, the substitution, the arithmetic, "
    "the units and the final answer against the expected points (the expected points contain the correct final "
    "numbers). Use 'bugs' for a wrong formula, arithmetic slip or unit error; 'quality' for how clearly the working "
    "and assumptions are laid out; 'edge_cases' for sanity checks, stated assumptions and sensible rounding "
    "(e.g. choosing the next standard size). Accept a different correct method; allow small rounding differences.")

LEVEL_NOTE = {
    "low": "This is a LOW-level (entry) interview: a simple, correct solution is a good result; do not demand optimal complexity.",
    "medium": "",
    "hard": "This is a HARD-level (senior) interview: expect an efficient solution and clean design.",
}

COMPLEXITY_WORDS = re.compile(
    r"o\(|complexity|linear|constant|quadratic|logarithm|time|space|"
    r"volatile|interrupt|register|clock|reset|latch|synchronous|state|timing", re.I)


def _too_short_result(note: str, difficulty: str) -> dict:
    return {
        "technical_accuracy": 1, "communication": 2, "confidence": 1,
        "overall_score": _overall(1, 2, 1),
        "feedback": note, "covered": [], "missing": [],
    }


def evaluate_code(language: str, question_text: str, expected_points: List[str],
                  submission: str, level: str = "medium") -> dict:
    """
    Returns the same shape as response_evaluation_agent.evaluate_answer():
    technical_accuracy (= correctness), communication (= code quality +
    explanation), confidence (= edge cases), overall_score, feedback,
    covered, missing. Raises LocalLLMError if the LLM is unreachable (the
    caller stores eval_error instead of blocking the interview).
    """
    language = normalize_language(language)
    code, explanation = split_submission(submission)
    checks = static_checks(language, code)

    if checks["placeholder"] or checks["meaningful_lines"] < 2:
        return _too_short_result(
            "No real solution was submitted yet. Write the code for the problem, even a first attempt is useful practice and gives you something to improve.",
            "easy")

    prompt = PROMPT_TEMPLATE.format(
        language=LANGUAGES[language],
        question_text=question_text[:2500],
        expected="; ".join(expected_points) or "solve the problem correctly",
        code=code[:5000],
        explanation=explanation[:1500] or "(none)",
    )
    note = LEVEL_NOTE.get(level, "")
    if language in HARDWARE_NOTES:
        note = (note + " " + HARDWARE_NOTES[language]).strip()
    elif language == WORKED_LANGUAGE:
        note = (note + " " + WORKED_NOTE).strip()
    if note:
        prompt = note + "\n\n" + prompt
    result = generate_json(prompt, max_tokens=450)
    return score_code(result, code, explanation, checks, level, language)


def score_code(result: dict, code: str, explanation: str, checks: dict, level: str = "medium",
               language: str = "python") -> dict:
    """Pure function (no LLM): model judgement + deterministic caps -> final scores."""
    correctness = _clamp(result.get("correctness"))
    quality = _clamp(result.get("quality"))
    edge = _clamp(result.get("edge_cases"))
    bugs = _as_list(result.get("bugs"))[:3]
    covered = _as_list(result.get("covered"))[:5]
    missing = _as_list(result.get("missing"))[:3]

    notes: List[str] = []
    worked = language == WORKED_LANGUAGE

    if checks["syntax_error"]:
        correctness = min(correctness, 3)
        notes.append(f"Fix this first: syntax problem ({checks['syntax_error']}), so the code would not run as written.")
    if not checks["produces_output"]:
        correctness = min(correctness, 3)
        notes.append("Tip: finish with a clear numerical answer." if worked
                     else "Tip: make sure the code produces a result (a return, output or assignment).")
    if len(bugs) >= 2:
        correctness = min(correctness, 3)
    elif len(bugs) == 1:
        correctness = min(correctness, 5)
    if not covered:
        correctness = min(correctness, 4)
    if len(missing) >= 2:
        correctness = min(correctness, 6)
    elif len(missing) == 1:
        correctness = min(correctness, 7)
    if level == "low" and not bugs and not checks["syntax_error"] and covered:
        correctness = min(10, correctness + 1)   # fundamentals-level lift, as in the answer evaluator

    if not checks["handles_edges"]:
        edge = min(edge, 5)
        notes.append("Next step: state your assumptions and sanity-check the answer (units, size of the result, standard sizes)."
                     if worked else "Next step: think about edge cases such as empty input or duplicates.")
    edge = min(edge, correctness + 2)

    words = len(explanation.split())
    if words < 8:
        quality = min(quality, 7)
        notes.append("Next step: add a short note on your assumptions and what would change the answer, as you would say it in an interview."
                     if worked else "Next step: add a short explanation of your approach and its complexity, as you would say it in an interview.")
    elif words >= 25 and COMPLEXITY_WORDS.search(explanation):
        quality = min(9, quality + 1)
    quality = min(quality, correctness + 2)

    feedback = str(result.get("feedback", "")).strip()[:260] or "Thanks for submitting. Here is how your solution compares with a good one."
    if bugs:
        feedback += " Things to fix: " + "; ".join(bugs) + "."
    if missing:
        feedback += " To make it stronger, add: " + "; ".join(missing) + "."
    feedback += "".join(" " + n for n in notes)

    return {
        "technical_accuracy": correctness,
        "communication": quality,
        "confidence": edge,
        "overall_score": _overall(correctness, quality, edge),
        "feedback": feedback[:700],
        "covered": covered,
        "missing": missing,
    }
