# AI-written questions (bank used as examples)

* **How main questions are made now.** `QUESTION_MODE=generate` (default). For each main question
  (technical skill plan, typed topics, case study, behavioral, situational, job-domain) the LLM **writes a new
  question** for this candidate, given the target skill, difficulty and level (which adapt to the last answers),
  their experience level, skills and a project from the resume. Two or three bank questions on the same skill
  are shown to it as **style and depth examples only**, with the instruction not to reuse them.
* **Checks before a question is used** (`question_generation_agent._acceptable`): sensible length, looks like a
  question, is not a near-copy of an example or of anything already asked, and (technical) really mentions the
  skill. If any check fails, or the model is unreachable, the original path runs: bank question, then plain template.
  The older "reword a bank question" step and the "bank has nothing left" step got the same on-topic and
  no-repeat checks.
* **Still fixed on purpose:** the HR opener "Tell me about yourself". Follow-up questions were already AI-written
  from the candidate's own answer, and still are.
* **New sessions don't repeat old questions.** When a session starts (and for each next question) the app looks up
  the student's last 40 distinct main questions from **earlier sessions** (`main._past_question_texts`; follow-ups
  and practical problems are left out) and avoids them: they are excluded from bank picks, shown to the model in
  its "never repeat" list, and rejected if the model writes a near-copy. Practical problems from the last few
  sessions are skipped the same way (`main._past_coding_ids`). Further variety: every generation prompt gets a
  random *angle* hint (`SYNTH_ANGLES`), the style examples and equal-ranked bank questions are picked at random,
  fallback templates are chosen at random, and the extra model calls run at temperature 0.7 (they were 0.2).
  If every bank question for a skill was already seen, the order is: a newly written question, then a fresh
  template, and only then a repeat (a repeat is still better than no question). The window sizes are
  `PAST_QUESTION_WINDOW` and `PAST_CODING_WINDOW` in `main.py`.
* **Switch back:** `QUESTION_MODE=bank` restores bank-first questions (with `PERSONALIZE_QUESTIONS=first|all|off`
  as before). Cost: one extra model call, about as long as a follow-up, before each main question.

---

# Facial-expression confidence (webcam card)

* **Camera card.** While an interview runs, a small "You" card sits under the interviewer card and shows the
  candidate's own webcam, with a status line ("Face detected · Neutral", "No face detected. Face the camera").
  It is switched on from the **Options** checkbox "Camera: expression-based confidence" (on by default).
* **All in the browser.** `app/static/js/face_expression.js` runs the face model on the webcam about 4 times a
  second, but only while the candidate is answering (not while the interviewer is speaking). Video is never
  uploaded. With each answer the page sends a numeric summary: frames seen, frames with a face, and the mean
  probability of each expression (`neutral, happy, sad, angry, fearful, disgusted, surprised`).
* **Scoring.** `app/face_confidence.py` turns that summary into a 1-9 expression score (calm/happy scores
  high, fearful/sad low, and looking away costs up to 3 points). The final **Confidence** is
  60% wording (the existing hedging/filler/decisiveness score) + 40% expression, and Overall is recomputed.
  If fewer than ~8 frames were sampled or a face was visible in under 30% of them, the expression score is
  ignored and confidence is wording only. Practical (code) questions never use the camera.
* **Where it shows up.** Report: an "expression" average, an "Expression x/10" score on each answer, and in the
  PDF and shared page. Scores stay hidden during the interview; the card only shows face-found status and the
  current expression label, never a score.
* **Storage.** `interview_turns.face_summary` (JSON) and `interview_turns.score_face`; both columns are added
  automatically to existing database files on startup.
* **Plugging in a model.** The default adapter is face-api.js and its files are already in `app/static/face/` (see the README there); any other
  model can be registered as an adapter (`detect(video)` returns the expression probabilities or `null`).

---

# Report extras and live difficulty badge (latest)

* **Live difficulty badge.** While an interview runs, each question shows how the difficulty just
  adapted, e.g. **"Difficulty: Medium → Hard ↑"** (or ↓, "steady", "Follow-up"), a one-line reason in
  coaching language, and a row of dots showing the difficulty path so far. Scores stay hidden until
  the report; only the *direction* is shown. This is drawn in the browser from each turn's
  `difficulty` (the adaptive loop already chose it), so there is no extra server work.
  The report adds a **"How the difficulty adapted to you"** chart (bar height = difficulty, number = score).
* **Suggestions to improve my answer.** In the report, every written answer has a
  **"Give me suggestions to improve this answer"** button. `POST /interview/{id}/turns/{turn_id}/suggestions`
  (`app/agents/answer_suggestion_agent.py`) returns 2-4 short, practical tips: what to fix, add or tighten.
  There is no fixed answer format (no STAR), so factual and technical questions are coached on correctness and
  completeness. The tips never invent facts about the student, and the evaluator's "missing" points are used as
  the basis for them. The result is saved on the turn (`interview_turns.suggestions`), so it survives reloads
  and appears in the PDF and shared page. `?force=true` generates new ones. Practical (code) answers don't get
  suggestions.
* **PDF report.** `GET /interview/{id}/report.pdf` (login required, owner or admin) builds a take-away PDF with
  the summary, difficulty chart, every answer with its scores and feedback, and any answer suggestions
  (`app/report_export.py`, reportlab). Uses a system TrueType font when one is found (DejaVu / Liberation /
  Arial) so accents render; otherwise Helvetica.
* **Shareable link.** `POST /interview/{id}/share` creates a random 32-character link `/r/<token>` that anyone can
  open without logging in (read-only page and `/r/<token>/report.pdf`). It shows the student's **first name
  only**, is marked `noindex`, and `DELETE /interview/{id}/share` turns it off immediately. The report page
  warns that the link includes the student's answers.
* New columns (`interview_sessions.share_token`, `interview_turns.suggestions`) are added automatically
  to existing database files on startup. New dependency: `reportlab` (`pip install -r requirements.txt`).

---

# Interview Practice — an adaptive AI interview coach for students

## Purpose

This system is a **practice tool for students** preparing for interviews
(campus placements, internships and first jobs). It is **not** a hiring,
screening or grading system.

* **Goal:** help a student rehearse realistic interviews, get feedback on each
  answer, and see their own progress over time.
* **Who it is for:** students and freshers. Questions, difficulty levels and
  feedback are tuned for learning, not for ranking people against each other.
* **What the scores mean:** scores and readiness labels are only guidance for
  the student's own improvement. They must not be used to select, reject or
  compare candidates.
* **Admins** manage the question bank, role rules and see aggregate practice
  activity to improve the tool, not to evaluate individual students.

The sections below describe how it was built, stage by stage. Some internal
names (the "Candidate" role, "candidate" in API fields and code) are kept for
compatibility; in the interface they are shown as "Student".

## Adaptive interview loop (live scoring)

Each answer is now scored **during** the interview (hidden from the student until the
report), and that score steers what happens next:

* **Difficulty** steps up on a strong recent trend and down on a weak one (recency-weighted
  over the last 3 main answers, kept inside the chosen level's band).
* **Follow-ups** probe the points the student made / missed, and are skipped after a weak or
  empty answer.
* **Fallback:** if the LLM is unreachable, a fast heuristic estimate steers the interview, and the
  report re-scores the turn properly later.
* **Question kind adapts too** (`choose_category` in `interview_config.py`): once the student has
  met every kind they picked, alternate slots go to their weakest kind (average score under 6),
  the other slots keep the normal rotation, and no kind repeats more than twice in a row.
  With no scores (or `ADAPTIVE_SCORING=off`) it is the plain rotation.
* `ADAPTIVE_SCORING` env var: `llm` (default, most accurate, adds per-answer latency),
  `fast` (instant heuristic, no LLM wait), `off` (no adaptation).

## Student-friendly feedback (Phase 2)

* **Coaching tone:** the evaluator and the report agent are prompted as a
  supportive coach for a student practising, not as a strict interviewer.
* **Per-answer feedback** now says what went well, what to add
  ("To make it stronger, add: ..."), and **"A strong answer would include: ..."**
  so students can learn from each question.
* **Growth labels:** the stored readiness values are unchanged (so old reports
  and the database keep working), but students see
  *Just getting started / Building up / Almost there / Interview-ready*.
  "Areas to improve" is now "Next steps to work on".
* **Fresher-friendly questions:** every HR session opens with "Tell me about
  yourself"; new HR templates and ~16 new bank questions cover college projects,
  deadlines, teamwork, mistakes and "what would you do" situations for students.

## Interface redesign (Phase 3d)

* **One shared layout.** `base.html` now holds the design tokens (colours, type,
  spacing) and the shared components (page container, cards, form controls,
  buttons, tags, choice cards). Every signed-in page uses the same top bar
  (`_nav.html`) with links for Home, Resume, Practice and Reports (Dashboard for
  admins) and the current page highlighted. The old per-page top bars and
  duplicated CSS were removed.
* **Practice setup is split into sections** (Your resume, Type of interview,
  Level and length, Options), each with a heading and a one-line help text.
* **When an interview ends, the report comes first**, followed by "Your answers
  and feedback" with the scores for each question.
* Login and register keep their split-screen design and use the same colours.

## Scores in the report, practical questions at the end (Phase 3c)

* **Scoring happens at report time.** Answering a question no longer waits for an
  LLM score and no score or feedback is shown during the interview. When the
  interview ends, `_score_pending_turns()` (in `app/main.py`) scores every
  answer, then the session report is written. The completed-session page shows
  each question's scores and feedback together with the report. "Regenerate
  report" re-scores anything left unscored (e.g. the LLM was unreachable).
* **Trade-off:** with no per-answer score during the interview, difficulty no
  longer steps up/down mid-session (it holds at the level's own depth; stretch
  questions still work). Follow-ups now depend on the answer text alone (enough
  words, not "I don't know") instead of on a score.
* **Practical questions are not a separate round.** If enabled, the interview
  ends with `PRACTICAL_QUESTIONS` (2) coding/practical questions, one at a time,
  using the same flow, with no 20-minute timer and no "coding round" screen or
  labels. They are scored in the report like every other answer. Change the
  count with `PRACTICAL_QUESTIONS` in `app/main.py`.

## Progress and weak-topic practice (Phase 3)

* **Smoother difficulty:** the next question's difficulty now follows a
  recency-weighted average of the student's last 3 main answers (weights 1-2-3)
  instead of only the last one, so one nervous answer doesn't drop a tier.
  With only one scored answer so far, a clearer signal is needed (8+ to step up,
  3 or less to step down). Stretch questions, follow-ups and coding turns are
  left out of this average. Logic: `question_generation_agent.smoothed_score()`
  and `next_difficulty(..., recent_scores)`.
* **Progress across sessions:** `GET /progress/me` (logic in `app/progress.py`)
  returns the student's session timeline, per-skill averages with trends
  (*improving / steady / needs a refresh / new*), strengths and weak topics.
  A weak topic is a skill whose recent average (last 6 answers) is below 6/10.
  Weak stretch answers are not counted, same as in session reports.
* **Reports page:** a "Your progress" panel shows the score trend, a bar per
  skill and a **Practise my weak topics** button.
* **Retry weak topics:** `POST /interview/start` accepts `retry_weak: true`.
  The server then builds the session from the student's weak skills: typed
  topics become a technical topic interview, and weak Behavioral / Situational /
  Case Study areas map to their own focus. The chosen level is kept. If nothing
  is weak yet, the API returns a friendly 400.
* Coding-round feedback now uses the same coaching wording as written answers
  ("Things to fix", "To make it stronger, add", "Next step").
* Coding-round turns are not part of progress tracking (they can't be re-asked
  as a topic).

---

# Adaptive Multi-Agent AI Interview System — build stages 1 through 12

**Stage 1** covers **user registration, login, and the authenticated home
screen** — matching the Input/Processing/Output specifications on slides
9–10 of the proposal (JWT auth, bcrypt hashing, RBAC for Candidate vs
Admin).

**Stage 2** adds the **Resume / Role module**: resume upload and the
first of the five agents from slide 7 — the **Resume Analysis Agent** —
which extracts skills, projects, and experience level from the resume
text. (Job-role selection described here was later reworked in Stage 7
into a suggest-then-confirm flow — see below.)

**Stage 3** adds the **live adaptive interview loop** (slide 8):

- **Embeddings + Vector DB** (`app/vectorstore.py`, slide 6) — a seed
  question bank (`app/data/seed_questions.py`) embedded with
  `sentence-transformers` (MiniLM) into ChromaDB, so questions are
  retrieved by semantic similarity rather than exact skill-name matching.
- **Question Generation Agent** (`app/agents/question_generation_agent.py`)
  — retrieves a relevant seed question, then asks the LLM to
  personalise it for the candidate's resume/experience level.
- **Session/Proctoring Agent** (`app/agents/session_agent.py`) — rule-based,
  no LLM: enforces a max-question limit and a time budget per session.
- **Orchestrator** (`app/orchestrator.py`) — wires the three agents above
  together for `/interview/start` and `/interview/{id}/answer`.
- Live interview page at `/interview`.

The adaptation implemented here is the *scripted* half of slide 8's loop
(cycling skills, escalating difficulty on a fixed schedule). The
*response-driven* half — re-targeting difficulty based on how well the
candidate actually answered — needs the **Response Evaluation Agent**
(Stage 4), which doesn't exist yet; see the TODO in `orchestrator.py`.
The **Feedback & Recommendation Agent** and reports/dashboards are also
not part of this build yet.

**Stage 4** adds the **Response Evaluation Agent** (slide 7, LLM only)
and closes slide 8's adaptive loop:

- `app/agents/response_evaluation_agent.py` — the LLM scores each
  submitted answer 0–10 on technical accuracy, communication, and
  confidence, plus a short written rationale.
- `orchestrator.evaluate_answer()` runs this right after an answer is
  recorded; `orchestrator.next_turn()` now takes the previous turn's
  `overall_score` and uses it to move difficulty up a tier (score ≥ 7),
  down a tier (score ≤ 4), or hold steady (5–6, or unscored because the
  the LLM was unreachable) — see `question_generation_agent.next_difficulty()`.
- The interview page now shows per-question scores + feedback inline as
  you go.

Only the **Feedback & Recommendation Agent** (session-level summary
report) is left of the five agents from slide 7 — see the TODO in
`orchestrator.py`.

**Stage 5** adds the **Feedback & Recommendation Agent** (slide 7, LLM
only) — the fifth and last agent from the proposal:

- `app/agents/feedback_agent.py` — once a session completes, reads every
  turn's scores + per-answer feedback (Stage 4) and asks the LLM to
  synthesize one session-level report: a 2–3 sentence summary, up to 4
  strengths, up to 4 weaknesses, a concrete recommendation, and a
  readiness verdict (`needs significant practice` → `ready`). Numeric
  averages are computed in plain Python, not left to the LLM, so they're
  exact.
- Generated automatically the moment a session's status flips to
  `completed`; retryable via `POST /interview/{id}/report/regenerate`.
- Falls back to a score-only templated report if the LLM is
  unreachable — a session never ends without *some* report.
- New **`/reports` page** — every past session, its readiness verdict,
  and its summary, powering the home screen's "Review your reports" card
  that's been there since Stage 1. Clicking a session opens it in
  `/interview?session=<id>` to see the full per-question breakdown.

All five agents from slide 7 are now wired into the Orchestrator: Resume
Analysis, Question Generation, Session/Proctoring, Response Evaluation,
and Feedback & Recommendation.

## Interview type, focus and level (Stage 11)

Before starting, the candidate now chooses **what kind of interview** to take
(`POST /interview/start` fields `interview_type`, `focus`, `topics`, `level`,
`domain_mix`; logic in `app/interview_config.py`):

| Type | Focus options (pick one or more, rotated round-robin) |
|---|---|
| **HR** | `resume_role` (why this role, your projects), `behavioral` ("tell me about a time"), `situational` ("what would you do if") |
| **Technical** | `topic` (topics you type, e.g. Power BI, SQL — any topic works), `resume_role` (resume skills + what the role needs), `case` (scenario / case-study questions) |

* **Domain mix (HR):** every 3rd question is a light job-domain question so the
  interviewer also gauges knowledge and mindset in the target field.
* **Where questions come from:** exact filter over the question bank
  (`vectorstore.filter_questions` — right skill/category, right difficulty band,
  not already asked) -> the LLM writes a fresh one if the bank has nothing
  left (this is how any typed topic works) -> plain template as a last resort.
  The old semantic search is now only a fallback for resume skills the bank lacks.
* **Levels:** `low` = easy, may step up to medium; `medium` = easy-hard, starts
  medium; `hard` = medium-hard, starts hard. Answers still move difficulty up/down
  *inside* the band.
* **Stretch questions (fair scoring):** a question deeper than the chosen level
  (e.g. a medium question in a LOW interview) is tagged `stretch`. It is a one-off
  probe — the next question returns to the level's own depth. A weak answer to a
  stretch question is **not counted** (report averages and admin stats skip it);
  a strong one still counts and can only raise the score. Low-level answers are
  also judged against fundamentals only, and the evaluator tells the candidate
  when a question was a stretch.
* HR answers are scored with an HR rubric (own actions, result, judgement) and the
  "buzzwords without specifics" cap is technical-only.
* ~40 new bank questions (Behavioral, Situational, Case Study, Power BI, Excel,
  Tableau). Add more from the admin Question bank tab — use skill `Behavioral`,
  `Situational` or `Case Study` for those categories.
* **Follow-up questions (opt-out checkbox):** after an answer, the evaluator's verified
  "covered" and "missing" points feed a follow-up that builds on what the candidate
  actually said (LLM wording; plain template if the model is down). Rule-based limits
  (`session_agent.should_follow_up`): max one follow-up per main question, no chains,
  at most ~1/3 of the questions, and none after a very short, "I don't know" or weak
  (<4) answer — those just move on. Follow-ups keep their parent's difficulty and
  stretch flag, count toward the question limit, and never shift the topic rotation.
* Existing databases are upgraded automatically (new columns on sessions and turns).

## Hardware / electronics tracks (Stage 12, steps 1-2)

The system now serves ECE and computer-engineering students as well as
software students. The interview flow is unchanged (resume -> branch -> role
-> interview); the role the candidate picks decides what is asked.

* **New roles:** Embedded Engineer, Electronics / Hardware Engineer,
  VLSI / Digital Design Engineer (`JOB_ROLES` in `main.py`).
* **Roles offered: branch default + resume proof** (`app/role_eligibility.py`).
  Each role lists the branches it is open to by default (e.g. Embedded: CS, ECE,
  Other). A candidate from another branch can still *unlock* a role when the
  resume shows enough of that role's skill groups (default: 2, e.g. Embedded C +
  Arduino/STM32 + I2C for Embedded Engineer). Unlocked roles are labelled
  "Suggested from your resume (...)" on the role cards. A role can be set to
  *branch only* so it can never be unlocked. Matching is plain keyword matching
  on the extracted skills/projects (no LLM). Admins edit the branch ticks, the
  branch-only switch and the threshold on the new **Role rules** tab
  (`GET/PUT /admin/role-rules`, stored in `app/data/role_rules.json`; defaults
  are built in if the file does not exist). Rules apply to new uploads and to
  "Retry analysis"; a previously confirmed role that is no longer eligible is cleared.
* **Question bank:** +57 questions (easy/medium/hard) for the new roles —
  Embedded C, Microcontrollers, Communication Protocols, RTOS, Sensors and
  Interfacing, Analog, Digital, Network Theory, Power Electronics, PCB Design,
  Signals and Systems, Verilog, Digital Design, CMOS and VLSI, Computer
  Architecture, FPGA, plus case studies per role. Admins can add more from the
  Question bank tab (the role box now suggests the role list).
* Typing any topic (e.g. "Verilog") in the Technical > Topic focus works as before.
* **Hardware coding round (step 2):** two new coding languages, **Embedded C**
  and **Verilog**, with 8 problems each (easy/medium/hard) in
  `data/coding_problems.json` (`kind` = `embedded_c` / `verilog`). Examples:
  set/clear/toggle bit, button debounce, UART ring buffer, bit-banged SPI,
  wrap-safe timer; mux, flip-flop, counter, 1011 detector, ALU, FIFO, UART TX.
  The interview page preselects Embedded C / Verilog for hardware roles (the
  candidate can still change it). As with software code, nothing is compiled or
  run: static checks (balanced `begin/end`, `module/endmodule`, brackets,
  placeholder code) plus the LLM, which gets hardware-specific review
  rules (volatile, bit masks, ISR safety / non-blocking vs blocking
  assignments, latches, reset style). Scores reuse the same three columns
  (correctness / code quality / edge cases incl. reset and wrap-around).
* Calculation tasks for the other branches are now built (see "Worked problems" below). Circuit drawing is still not built.

## More branches and a bigger question bank (Stage 13)

* **New branches** (resume upload dropdown): EEE / Electrical, Mechanical, Civil, Chemical,
  MBA / Management, alongside CS, IT, ECE and Other (`BRANCHES` / `BRANCH_LABELS` in `main.py`,
  `BRANCHES` + `DEFAULT_RULES` in `role_eligibility.py`).
* **New roles (11):** Electrical Design Engineer, Control & Automation Engineer, Mechanical Design
  Engineer, Production / Manufacturing Engineer, Structural Engineer, Site / Construction Engineer,
  Process Engineer, Business Analyst, Marketing Executive, Finance Analyst, HR Executive.
  Each has resume keyword groups in `ROLE_KEYWORDS`, so a candidate from another branch can still
  unlock it from their resume. Software roles are now offered by default only to CS / IT / ECE /
  Other (other branches unlock them with resume proof); "Other" sees every role.
  Admins can still edit all of this on the Role rules tab (now 9 branch columns).
* **Question bank: 145 -> 547.** 11 new roles x (their skills x 9 questions + 3 case studies);
  every existing skill raised from 3 to 6 questions. IDs q147 onward.
* **Practical round for non-software roles:** the old `NON_CODING_ROLES` list that hid "Coding
  questions at the end" is gone (see "Worked problems" below): those roles now get calculation / case
  problems instead of a code editor.
* **After updating, click Reindex on the admin Question bank tab** (or delete `app/chroma_db/`)
  so the semantic fallback search sees the new questions. Exact selection uses the JSON bank and
  works immediately.
* To add another branch later: add it to the two `BRANCHES` lists and `BRANCH_LABELS`, add roles to
  `JOB_ROLES`, `DEFAULT_RULES`, `ROLE_KEYWORDS` and `BRANCH_DEFAULT_ROLES`, then add questions.

## Worked problems for non-software roles (Stage 14)

* **Who:** `WORKED_ROLES` in `main.py` (mirrored in `interview.html`): Electrical Design, Mechanical Design,
  Production / Manufacturing, Structural, Site / Construction, Process, Marketing, Finance Analyst and HR
  Executive. For these roles "Coding questions at the end" is shown again, but it asks **worked
  problems** instead of code, and the language list shows only "Worked problem". The server enforces
  this (these roles always get `worked`; software roles can never be given it).
* **Problems:** 45 in `data/coding_problems.json` (`kind` = `worked`, a `roles` list per problem):
  5 per role (2 easy, 2 medium, 1 hard). Examples: breaker sizing and power factor correction, shaft
  diameter, takt time / OEE / line balancing, RC beam steel and footing size, critical path and
  schedule crashing, evaporator and recycle balances, campaign ROI and A/B tests, NPV / WACC / DCF,
  attrition and hiring funnels. Each `expected_points` list contains the correct final numbers, so
  the reviewer can mark the answer. If a level runs out of unseen problems the nearest difficulty is used.
* **Marking:** the candidate writes their working in the same plain editor. Nothing is run. The local
  LLM marks it like an examiner (formula, substitution, arithmetic, units, final answer), then the usual
  caps apply. The three scores mean: correctness, clarity of working, and assumptions / sanity check.
  Static checks only catch empty or number-free answers.
* **Adding problems:** append objects to `coding_problems.json` with `"kind": "worked"` and
  `"roles": ["<exact role name>"]`. A role with no worked problems makes the server return an error
  when the practical round is requested, so give every new role in `WORKED_ROLES` at least one per level.
* **Roles not in `WORKED_ROLES`** (Business Analyst, Data roles, Control & Automation, software, hardware
  roles) keep the normal coding languages.

## Setup

```bash
pip install -r requirements.txt
```

### LLM (Groq)

The proposal's LLM Layer (slide 13) specifies a hosted API. This build uses
**[Groq](https://groq.com)'s free tier** (OpenAI-compatible API) running a Qwen3
model, so there is nothing to download or store locally:

```bash
# 1. Create a free key: https://console.groq.com/keys
# 2. Copy .env.example to .env and paste the key (or export GROQ_API_KEY=gsk_...)
# 3. Check that key + model work (also lists the model IDs your key can use):
python -m app.agents.local_llm
```

Env vars: `GROQ_API_KEY` (required), `GROQ_MODEL` (default `qwen/qwen3-32b` — Groq's
lineup changes, so copy a current ID from <https://console.groq.com/docs/models> if
this one is rejected), `GROQ_TIMEOUT`, `GROQ_MAX_RETRIES`, `GROQ_REASONING_EFFORT`.

Notes:
- Qwen3 "thinks" before answering by default. `app/agents/local_llm.py` sends
  `reasoning_effort="none"` for Qwen3 so replies are fast and parse as plain JSON. Models that
  don't accept it (e.g. gpt-oss, which uses low/medium/high) are handled: the client retries
  without the field, or set `GROQ_REASONING_EFFORT` explicitly.
- Free-tier limits are per organisation (requests and tokens per minute and per day; see Console →
  Limits). The client retries automatically on HTTP 429 and honours `Retry-After`. A
  full interview makes several LLM calls per answer, so for a demo, keep sessions short and
  avoid several people interviewing at once.
- Your resume text and answers are sent to Groq's servers (previously they stayed on the machine).
- The file is still called `local_llm.py` and the exception `LocalLLMError` so no agent had to change.

### Embeddings / vector DB (Question Generation Agent)

`sentence-transformers` and `chromadb` are in `requirements.txt`. The
first time the app retrieves a question, it downloads the MiniLM model
weights from Hugging Face (needs internet once) and embeds the seed
question bank into a local ChromaDB store at `app/chroma_db/` — fully
offline after that. If these packages aren't installed, or the download
can't happen (e.g. an air-gapped machine), the Question Generation Agent
automatically falls back to a generic templated question per skill so the
interview still runs — just without RAG-grounded question text. See
`app/vectorstore.py`.

### Run the app

```bash
uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000/register** in a browser.

## What's included

| Feature | Where |
|---|---|
| Register (Candidate / Admin) | `POST /auth/register`, page at `/register` |
| Login (returns JWT) | `POST /auth/login`, page at `/login` |
| Password hashing | bcrypt via `passlib` (`app/auth.py`) — never stored in plain text |
| Stateless sessions | JWT (`python-jose`), 60-minute expiry |
| Role-based access control | `require_role()` dependency in `app/auth.py`; see `GET /admin/ping` |
| Home screen | `GET /home` — role-aware placeholder dashboard (candidate vs admin cards) |
| Get current user | `GET /users/me` (requires `Authorization: Bearer <token>`) |
| Job role list | `GET /resume/job-roles` |
| Academic branch list | `GET /resume/branches` |
| Resume upload + analysis | `POST /resume/upload` (multipart: `file`, `branch`), page at `/resume` |
| Suggested-role confirmation | `POST /resume/{id}/select-role` (`{"role": ...}`) |
| Retry analysis | `POST /resume/{id}/reanalyze` |
| List my resumes | `GET /resume/me` |
| Resume Analysis Agent | `app/agents/resume_analysis_agent.py` — calls Qwen on Groq via `app/agents/local_llm.py` |
| PDF/DOCX/TXT text extraction | `app/resume_parser.py` |
| Start an interview | `POST /interview/start` (`{"resume_id": ...}`), page at `/interview` |
| Get a session | `GET /interview/{id}` |
| Submit an answer / get next question | `POST /interview/{id}/answer` (`{"answer_text": ...}`) |
| Question Generation Agent | `app/agents/question_generation_agent.py` |
| Session/Proctoring Agent | `app/agents/session_agent.py` (rule-based, max 5 questions / 30 min) |
| Response Evaluation Agent | `app/agents/response_evaluation_agent.py` — scores each answer via the LLM |
| Feedback & Recommendation Agent | `app/agents/feedback_agent.py` — session-level report via the LLM |
| List my sessions / reports | `GET /interview/me`, page at `/reports` |
| Regenerate a session's report | `POST /interview/{id}/report/regenerate` |
| Embeddings + Vector DB | `app/vectorstore.py` — sentence-transformers + ChromaDB |
| Orchestrator | `app/orchestrator.py` |
| Admin: candidate list + detail | `GET /admin/candidates`, `GET /admin/candidates/{id}` |
| Admin: platform trends | `GET /admin/stats` (readiness distribution, weakest/strongest skills, sessions per role) |
| Admin: question-bank CRUD | `GET/POST /admin/questions`, `DELETE /admin/questions/{id}` |
| Admin: reindex embeddings | `POST /admin/questions/reindex` |
| Admin dashboard page | `/admin` (candidates / trends / question bank tabs) |
| Session limits | `POST /interview/start` takes `max_questions` (3-15) and `time_limit_minutes` (5-90); first limit reached ends the interview |
| End an interview early | `POST /interview/{id}/finish` |
| Speak an answer | `POST /voice/transcribe` (multipart: `file`, a recorded audio blob) → `{"text": ...}` |
| Hear a question read aloud | Browser-side only — no endpoint, see the interview page |

## Database

Defaults to a local SQLite file (`interview_system.db`) so it runs with zero
setup. To use MySQL, as specified in the proposal, set:

```bash
export DATABASE_URL="mysql+pymysql://user:password@localhost:3306/interview_system"
pip install pymysql
```

## Voice input/output (Stage 8)

The `/interview` page now supports speaking instead of typing, and
hearing each question read aloud — both fully local/offline:

- **Speech-to-text (mic → text):** tap the mic button next to the answer
  box. The browser records via `MediaRecorder`, uploads the clip to
  `POST /voice/transcribe`, and the transcript (from a local
  **faster-whisper** model, CPU, no cloud speech API) is dropped into the
  answer box for you to review/edit before submitting — voice never
  bypasses your chance to correct it.
- **Text-to-speech (question → audio):** each question gets a "Listen"
  button, and the newest question is read aloud automatically the moment
  it appears. This uses the browser's built-in `SpeechSynthesis` API —
  no server involvement, no extra dependency, works offline in most
  browsers.
- Typing still works exactly as before; voice is additive, not a
  replacement — if the mic isn't available/permitted, or the model isn't
  downloaded yet, the candidate just types.

This started from a different desktop tool the user had for a different
job — capturing **system/speaker audio** on Windows via WASAPI loopback
(`pyaudiowpatch`) and transcribing it with faster-whisper, for a "hear
what's on a call, get an LLM reply" use case. That capture mechanism
doesn't carry over here: this is a web app, so audio has to come from the
candidate's browser **microphone**, uploaded as a blob — `pyaudiowpatch`
is Windows-only and solves a problem (loopback capture) this app doesn't
have. What *did* carry over is running the transcription model itself
fully locally via faster-whisper (see `app/voice.py`) rather than adding
a cloud speech dependency, consistent with the rest of this app's
"everything stays on this machine" design. Model loading is lazy (first
request, not app startup) and degrades to a clean `503` — never a
crash — if the package or model download isn't available yet, the same
pattern used for the LLM client (`app/agents/local_llm.py`) and the embeddings
model (`app/vectorstore.py`).

## Interview limits and role-anchored questions (Stage 9)

- **Limits:** before starting, the candidate picks a number of questions
  (3-15) and a time limit (5-90 min). Whichever is reached first ends the
  session and generates the report. The interview page shows
  "Question X of N" with a live countdown and an **End interview** button;
  if the timer hits zero mid-answer, that answer is submitted and scored,
  otherwise the open question is dropped. The server is the source of
  truth for time (`seconds_remaining`), so refreshing the page can't reset
  the clock.
- **Questions follow the job, not the last answer.** Each question is
  chosen from a skill plan built from the target role and the resume
  (`build_skill_plan()` in `question_generation_agent.py`): (1) resume
  skills the role uses, (2) skills the role requires that the resume
  doesn't mention, (3) other resume skills. Role skills come from the
  question bank, so admin edits steer what gets asked. The generator is
  told not to refer to earlier answers; the previous answer only affects
  *difficulty* (via its score).
- Databases created by older versions are upgraded automatically at
  startup (`ensure_columns()` in `database.py`) — no need to delete
  `interview_system.db`.

## Evaluation quality and latency (Stage 10)

**Evaluation was scoring fluency, not substance.** A small LLM asked
to grade 0-10 directly hands out 8s to anything well-written, praises
points the answer never made, and gives "10/10 confidence" to plain text.
`response_evaluation_agent.py` now splits the work by what each side is
actually good at:

- The LLM does *extraction*, not scoring: which specific points the answer
  makes ("covered"), which important points it leaves out ("missing"),
  and any factual errors ("incorrect") — small models are far more
  reliable at this than at producing a calibrated number.
- Code then verifies and caps: a "covered" point only counts if its words
  actually appear in the answer (hallucinated praise is dropped); missing
  points, errors, and answers that are all buzzwords with no named
  method/metric/tool cap the technical score; short-and-vague is capped
  harder than short-and-specific.
- Confidence is computed from the wording (hedging, filler, decisiveness,
  length) — deterministic, not an LLM guess, and capped at 9 (no text
  answer earns a 10).
- Overall is a weighted sum computed in code (60% technical / 25%
  communication / 15% confidence), not asked of the model.
- Feedback is built from the verified covered/missing/incorrect lists, so
  it references what the candidate actually said instead of generic praise.

This is the score that drives difficulty adaptation (slide 8's feedback
loop), so an inflated score doesn't just mislead the candidate — it also
ratchets difficulty up on answers that didn't earn it.

**Latency.** Several independent fixes, most visible on the first request
after starting the server:

- **Warm-up at startup** (`_warm_up()` in `main.py`): the embedding model and ChromaDB index are
  touched once in a background thread right after the server starts, so the *first* candidate's
  request isn't the one paying for loading them. Disable with `WARMUP=0` (or `WARMUP_VOICE=0` for
  just the speech model). There is no LLM warm-up: Groq is hosted, and a startup ping would waste
  a request from the free daily quota.
- **`max_tokens` caps** on every LLM call, sized to what that call actually needs (e.g. 60 tokens
  for a role-name list, 100 for a question, 300 for a score+feedback extraction) — this keeps
  replies short, fast, and inside the free tier's tokens-per-minute budget.
- **Per-call LLM breakdown** (`[llm] ...` line in the server console, silenced by `TIMING=0`): each
  call prints total time and prompt/generated token counts, and flags `HIT max_tokens CAP` (the
  reply was cut off, so that call's cap is too small).
- **Automatic retry on rate limits:** HTTP 429 (and transient 5xx) are retried up to
  `GROQ_MAX_RETRIES` times, waiting as long as Groq's `Retry-After` header says (capped at 20s).
- **Question personalization is skipped after the first question** by
  default (`PERSONALIZE_QUESTIONS=first`, also supports `all`/`off`) —
  rewriting every question through the LLM was the single biggest
  per-answer cost, and the seed bank is already tagged by role and skill,
  so only the opening question (where "I saw your *, so can you walk me
  through..." resume-reference actually matters) pays for it.
- **The session report generates in the background**, not inline: the
  candidate's last answer used to wait for scoring *and then* a full
  report synthesis. Now `/interview/{id}/answer` (and `/finish`) return as
  soon as the session is marked complete, and queue the report as a
  FastAPI `BackgroundTask`; the interview page shows "Session complete"
  immediately and polls until the report appears.
- **`app/timing.py`**: every slow step (`with timed("label"): ...`) prints
  `[timing] label: N.NNs` to the server console, so it's possible to see
  *where* time actually goes on a given machine instead of guessing. Set
  `TIMING=0` to silence it.

Two smaller fixes that fell out of chasing the first real transcript this
produced: `question_generation_agent.py` strips the stock "In your
experience, ..." opener models love to prepend, and the question's
displayed difficulty now always matches the *retrieved* seed question's
real difficulty rather than the one that was merely requested (retrieval
treats difficulty as a preference, not a guarantee, so the two could
disagree before).

## Notes on the demo pages

`/register`, `/login`, `/home`, and `/admin` are plain server-rendered
HTML/JS pages — a stand-in for the real **React.js** frontend described
in the proposal (slide 5). They exist only so you can click through the
whole flow, candidate and admin, without standing up the React app yet.
The JWT is stored in `localStorage` and sent as a Bearer token to fetch
`/users/me`, which is what `/home` uses to greet the user and decide
which set of cards (candidate vs admin) to show, and what `/admin`
uses to bounce non-admins back to `/home`.

**Stage 6** adds the **admin dashboard** (slide 13) — no new agent, just
read-side aggregation over what the five agents have already produced,
plus write access to the question bank they all draw from:

- **Candidates tab** (`GET /admin/candidates`, `GET /admin/candidates/{id}`)
  — every candidate, their resume/session counts, average score, and last
  activity; click through to their full session history and per-question
  scores.
- **Trends tab** (`GET /admin/stats`) — platform-wide averages, a
  readiness-verdict distribution across completed sessions, weakest/
  strongest skills by average score (useful for spotting what the
  question bank is under-covering), and session volume per job role.
  Averages are computed in plain Python from the Response Evaluation
  Agent's scores — no LLM call needed for this tab.
- **Question bank tab** (`GET/POST/DELETE /admin/questions`,
  `POST /admin/questions/reindex`) — add or remove seed questions
  directly against `app/data/seed_questions.json` (the vectorstore's
  source of truth), and force a re-embed into ChromaDB after a bulk edit
  or once the embedding model becomes available.
- Every `/admin/*` route requires the admin role via
  `require_role(RoleEnum.admin)` (slide 10's RBAC requirement) — verified
  candidates get a 403.

While building this I found and fixed two related robustness gaps in
`app/vectorstore.py`: `reindex()` could raise a raw `ModuleNotFoundError`
instead of `VectorStoreError` if chromadb wasn't installed at all, and
`_get_embedder()` only caught the package being missing, not the model
weights failing to download (e.g. no internet access to Hugging Face on
first run) — both now degrade to a clean `VectorStoreError` → `503`
instead of crashing the request. I also fixed a route-ordering bug in
`main.py` (`/interview/{session_id}` was shadowing `/interview/me`) and a
missing `renderReport()` function in `interview.html` that would have
thrown a JS error the moment any session completed — see Stage 5's notes.

**Stage 7** changes *when* the job role gets picked. Previously the
candidate chose a job role before uploading — now the Resume Analysis
Agent suggests roles after reading the resume, and the candidate picks
from those suggestions:

- At upload (`POST /resume/upload`), the candidate now only picks their
  **academic branch** (`GET /resume/branches` → `CS`, `IT`, `ECE`,
  `Other`) instead of a job role. The branch is passed to the Resume
  Analysis Agent as context and used as a last-resort default if nothing
  else can suggest a role.
- `suggest_job_roles()` (`app/agents/resume_analysis_agent.py`) then
  ranks the platform's fixed role list by fit, best-first, using the
  extracted skills + experience level + branch. It never raises: LLM
  ranking → seed-question-bank skill-overlap scoring (no embeddings
  needed) → fixed branch→role defaults, so the candidate always has
  something to choose from even with the LLM down.
- The candidate confirms one via `POST /resume/{id}/select-role`, which
  rejects anything not in that resume's actual suggested list. `job_role`
  stays `null` until this happens, and `POST /interview/start` now
  refuses to start until a role has been picked.
- Re-running analysis (`POST /resume/{id}/reanalyze`) re-suggests roles;
  if the previously confirmed role isn't even suggested anymore, the
  selection is cleared rather than silently kept stale.
- `/resume` page: branch dropdown replaces the old job-role dropdown at
  upload time; after analysis, suggested roles render as clickable
  cards ("Best fit" / "#2" / "#3") instead of a single fixed value.

I tested the full path end-to-end: branch validation, role-suggestion
generation, starting an interview before a role is picked (rejected),
picking a role not on the suggested list (rejected), picking a valid one,
starting successfully with the *chosen* role (not just the top
suggestion), the real (unmocked) fallback-scoring chain with the LLM
down, and stale-selection clearing on reanalyze.

## Project structure

```
app/
├── main.py             FastAPI app, routes (auth + resume + interview + admin + pages)
├── database.py         SQLAlchemy engine/session config
├── models.py           User, Resume, InterviewSession, InterviewTurn models
├── schemas.py          Pydantic request/response models
├── auth.py             bcrypt hashing, JWT create/verify, RBAC dependency
├── resume_parser.py    PDF/DOCX/TXT text extraction
├── voice.py             Speech-to-text via local faster-whisper (Stage 8)
├── vectorstore.py       sentence-transformers + ChromaDB (slide 6); also backs the admin question-bank tab
├── orchestrator.py      Wires all five agents together
├── agents/
│   ├── local_llm.py                    Groq client (generate_json)
│   ├── resume_analysis_agent.py        Resume Analysis Agent (slide 7)
│   ├── question_generation_agent.py    Question Generation Agent (slide 7)
│   ├── session_agent.py                Session/Proctoring Agent (slide 7)
│   ├── response_evaluation_agent.py    Response Evaluation Agent (slide 7)
│   └── feedback_agent.py               Feedback & Recommendation Agent (slide 7)
├── data/
│   └── seed_questions.json  Question bank (RAG source + admin-editable)
├── uploads/              Uploaded resume files (created at runtime)
├── chroma_db/            Persisted vector store (created at runtime)
└── templates/            register.html, login.html, home.html, resume.html, interview.html, reports.html, admin.html, base.html
requirements.txt
```

## Next stage (not yet built)

All five agents plus the admin dashboard exist now. What's left is scoped
beyond the agent pipeline itself:

- **React.js frontend** (slide 5): the current pages are server-rendered
  HTML/JS stand-ins, functional but not the polished SPA the proposal
  describes.
- **Proctoring signals** (tab-switch detection, webcam checks) — the
  Session/Proctoring Agent currently only enforces question/time limits,
  not actual proctoring.
- **MySQL in production** — currently defaults to SQLite for zero-setup
  local dev; MySQL is supported via `DATABASE_URL` but untested at scale.
- **Admin self-registration** — `POST /auth/register` currently lets
  anyone register directly as `role: "admin"`. Fine for a class demo, but
  a real deployment should gate admin account creation separately (e.g.
  invite-only, or promoted by an existing admin) rather than trusting the
  registration form's role field.
