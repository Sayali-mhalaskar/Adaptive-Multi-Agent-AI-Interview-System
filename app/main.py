"""
Adaptive Multi-Agent AI Interview System — Backend (Stage 1 + Stage 2)
=======================================================================

Stage 1 (slide 9): User registration/login, JWT + bcrypt, RBAC, home screen.

Stage 2 (slides 7 & 13, "Resume / Role module"): resume upload, job-role
selection, and the Resume Analysis Agent — the first of the five agents —
which extracts skills/projects/experience level via an LLM hosted on
Groq (free tier; see app/agents/local_llm.py).

Still out of scope: Question Generation, Session/Proctoring, Response
Evaluation, and Feedback & Recommendation agents, plus the ChromaDB
embeddings layer (slide 6) — see Stage 3+.

Run with:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/register in a browser.

Requires a Groq API key (free at https://console.groq.com/keys):
    export GROQ_API_KEY=gsk_...
"""

import json
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Depends, HTTPException, status, Request, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import models, schemas, auth, resume_parser, orchestrator, vectorstore, voice, interview_config, progress, report_export
from .agents.resume_analysis_agent import analyze_resume, suggest_job_roles
from .agents.local_llm import LocalLLMError
from . import role_eligibility, face_confidence
from .agents import coding_agent, response_evaluation_agent
from .database import engine, get_db, ensure_columns, SessionLocal
from .timing import timed

# Create tables on startup (fine for SQLite dev; use Alembic migrations
# against real MySQL in production).
models.Base.metadata.create_all(bind=engine)
# Upgrade path for database files created by earlier versions of the app.
ensure_columns(engine, {
    "interview_sessions": {
        "max_questions": "INTEGER NOT NULL DEFAULT 5",
        "time_limit_minutes": "INTEGER NOT NULL DEFAULT 30",
        "interview_type": "VARCHAR(20) NOT NULL DEFAULT 'technical'",
        "level": "VARCHAR(10) NOT NULL DEFAULT 'medium'",
        "focus": "VARCHAR(120) NOT NULL DEFAULT 'resume_role'",
        "topics": "VARCHAR(300) NOT NULL DEFAULT ''",
        "domain_mix": "INTEGER NOT NULL DEFAULT 0",
        "followups": "INTEGER NOT NULL DEFAULT 1",
        "coding_round": "INTEGER NOT NULL DEFAULT 0",
        "coding_language": "VARCHAR(20) NOT NULL DEFAULT 'python'",
        "share_token": "VARCHAR(64)",
    },
    "interview_turns": {
        "category": "VARCHAR(30) NOT NULL DEFAULT 'resume_role'",
        "is_stretch": "INTEGER NOT NULL DEFAULT 0",
        "is_followup": "INTEGER NOT NULL DEFAULT 0",
        "eval_points": "TEXT",
        "suggestions": "TEXT",
        "face_summary": "TEXT",
        "score_face": "INTEGER",
    },
})

app = FastAPI(title="Adaptive Multi-Agent AI Interview System — API")
templates = Jinja2Templates(directory="app/templates")

# Optional static files (e.g. app/static/interviewer.jpg to use a real photo as the interviewer)
from fastapi.staticfiles import StaticFiles
os.makedirs("app/static", exist_ok=True)
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# ---------------------------------------------------------------------------
# Warm-up — take the one-time costs off the first candidate's request
# ---------------------------------------------------------------------------

def _warm_up() -> None:
    """
    The first interview used to pay for: importing sentence-transformers,
    loading the embedding model and building the vector index (each several
    seconds). Doing that once in a background thread at startup means the
    first real request is as fast as the tenth. Every step is best-effort: if
    a component isn't installed it's skipped silently and the normal
    lazy/fallback paths still apply. Disable with WARMUP=0.
    (No LLM warm-up: Groq is hosted, so there's no model to load — and a
    startup ping would waste a request from the free daily quota.)
    """
    with timed("warm-up: embeddings + vector index"):
        try:
            vectorstore.retrieve_questions(skill="Python", job_role="Backend Developer", difficulty="easy", k=1)
        except Exception:
            pass
    if os.getenv("WARMUP_VOICE", "1") != "0":
        with timed("warm-up: speech-to-text model"):
            try:
                voice._get_model()
            except Exception:
                pass


@app.on_event("startup")
def _start_warm_up() -> None:
    if os.getenv("WARMUP", "1") != "0":
        threading.Thread(target=_warm_up, daemon=True).start()


UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


# ---------------------------------------------------------------------------
# Auth API endpoints
# ---------------------------------------------------------------------------

@app.post("/auth/register", response_model=schemas.UserOut, status_code=status.HTTP_201_CREATED)
def register(user_in: schemas.UserCreate, db: Session = Depends(get_db)):
    existing = db.query(models.User).filter(models.User.email == user_in.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="An account with this email already exists")

    user = models.User(
        full_name=user_in.full_name,
        email=user_in.email,
        hashed_password=auth.hash_password(user_in.password),  # bcrypt hash, never plain text
        role=user_in.role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@app.post("/auth/login", response_model=schemas.Token)
def login(credentials: schemas.LoginRequest, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.email == credentials.email).first()

    if not user or not auth.verify_password(credentials.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )

    access_token = auth.create_access_token(data={"sub": user.email, "role": user.role.value})
    return schemas.Token(access_token=access_token, role=user.role, full_name=user.full_name)


@app.get("/users/me", response_model=schemas.UserOut)
def read_current_user(current_user: models.User = Depends(auth.get_current_user)):
    """Any authenticated user (candidate or admin) can call this."""
    return current_user


# Example of an admin-only RBAC-protected route (slide 10: "RBAC separates
# Candidate and Admin permissions on every endpoint"). No implementation
# yet beyond the access check — placeholder for the future admin dashboard.
@app.get("/admin/ping")
def admin_only_ping(admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin))):
    return {"message": f"Hello Admin {admin_user.full_name}, you have access."}


# ---------------------------------------------------------------------------
# Admin dashboard (Stage 6, slide 13): candidate activity, aggregate
# trends, and question-bank management. Every route here requires the
# admin role via require_role() (slide 10's RBAC requirement).
# ---------------------------------------------------------------------------

READINESS_ORDER = ["needs significant practice", "needs some practice", "close to ready", "ready"]


def _parse_report(session: models.InterviewSession) -> Optional[dict]:
    if not session.report_json:
        return None
    try:
        return json.loads(session.report_json)
    except (json.JSONDecodeError, TypeError):
        return None


@app.get("/admin/candidates", response_model=list[schemas.CandidateSummary])
def list_candidates(
    db: Session = Depends(get_db),
    admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin)),
):
    """One row per candidate: activity counts + average score, most recent first by activity."""
    candidates = db.query(models.User).filter(models.User.role == models.RoleEnum.candidate).all()

    summaries = []
    for c in candidates:
        resumes = c.resumes
        sessions = (
            db.query(models.InterviewSession)
            .filter(models.InterviewSession.user_id == c.id)
            .all()
        )
        completed = [s for s in sessions if s.status == models.SessionStatusEnum.completed]

        all_scores = [
            t.overall_score
            for s in sessions
            for t in s.turns
            if t.overall_score is not None and not t.is_stretch
        ]
        avg_score = round(sum(all_scores) / len(all_scores), 1) if all_scores else None

        activity_times = [r.created_at for r in resumes] + [s.started_at for s in sessions]
        last_activity = max(activity_times) if activity_times else None

        summaries.append(schemas.CandidateSummary(
            id=c.id,
            full_name=c.full_name,
            email=c.email,
            created_at=c.created_at.isoformat(),
            resume_count=len(resumes),
            session_count=len(sessions),
            completed_session_count=len(completed),
            avg_overall_score=avg_score,
            last_activity=last_activity.isoformat() if last_activity else None,
        ))

    summaries.sort(key=lambda s: s.last_activity or "", reverse=True)
    return summaries


@app.get("/admin/candidates/{user_id}", response_model=schemas.CandidateDetail)
def get_candidate_detail(
    user_id: int,
    db: Session = Depends(get_db),
    admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin)),
):
    candidate = db.query(models.User).filter(
        models.User.id == user_id, models.User.role == models.RoleEnum.candidate
    ).first()
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found")

    resumes = sorted(candidate.resumes, key=lambda r: r.created_at, reverse=True)
    sessions = (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.user_id == user_id)
        .order_by(models.InterviewSession.started_at.desc())
        .all()
    )

    return schemas.CandidateDetail(
        id=candidate.id,
        full_name=candidate.full_name,
        email=candidate.email,
        created_at=candidate.created_at.isoformat(),
        resumes=[_resume_to_out(r) for r in resumes],
        sessions=[_session_to_out(s) for s in sessions],
    )


@app.get("/admin/stats", response_model=schemas.AdminStats)
def get_admin_stats(
    db: Session = Depends(get_db),
    admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin)),
):
    """
    Aggregate trends across the whole platform: readiness distribution,
    weakest/strongest skills by average score (surfaces what candidates
    collectively struggle with — useful for deciding what to add to the
    question bank), and session volume by job role.
    """
    total_candidates = db.query(models.User).filter(models.User.role == models.RoleEnum.candidate).count()
    total_resumes = db.query(models.Resume).count()

    sessions = db.query(models.InterviewSession).all()
    total_sessions = len(sessions)
    active_sessions = sum(1 for s in sessions if s.status == models.SessionStatusEnum.active)
    completed_sessions = total_sessions - active_sessions

    all_turns = db.query(models.InterviewTurn).filter(models.InterviewTurn.overall_score.isnot(None),
                                                         models.InterviewTurn.is_stretch == 0).all()
    platform_avg = round(sum(t.overall_score for t in all_turns) / len(all_turns), 1) if all_turns else None

    # Readiness distribution across completed sessions with a generated report.
    readiness_counts: dict = {}
    for s in sessions:
        report = _parse_report(s)
        if report and report.get("readiness"):
            readiness_counts[report["readiness"]] = readiness_counts.get(report["readiness"], 0) + 1
    readiness_distribution = [
        schemas.ReadinessCount(readiness=r, count=readiness_counts.get(r, 0))
        for r in READINESS_ORDER if readiness_counts.get(r, 0) > 0
    ]

    # Per-skill averages, computed in plain Python over scored turns.
    skill_scores: dict = {}
    for t in all_turns:
        skill_scores.setdefault(t.skill, []).append(t.overall_score)
    skill_averages = [
        schemas.SkillAverage(skill=skill, avg_overall_score=round(sum(scores) / len(scores), 1), answer_count=len(scores))
        for skill, scores in skill_scores.items()
        if len(scores) >= 1
    ]
    skill_averages_sorted = sorted(skill_averages, key=lambda s: s.avg_overall_score)
    weakest = skill_averages_sorted[:5]
    strongest = list(reversed(skill_averages_sorted))[:5]

    sessions_per_role: dict = {}
    for s in sessions:
        sessions_per_role[s.job_role] = sessions_per_role.get(s.job_role, 0) + 1

    return schemas.AdminStats(
        total_candidates=total_candidates,
        total_resumes=total_resumes,
        total_sessions=total_sessions,
        active_sessions=active_sessions,
        completed_sessions=completed_sessions,
        platform_avg_overall_score=platform_avg,
        readiness_distribution=readiness_distribution,
        weakest_skills=weakest,
        strongest_skills=strongest,
        sessions_per_job_role=sessions_per_role,
    )


@app.get("/admin/role-rules")
def get_role_rules(admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin))):
    """Eligibility rules behind the suggested-role list (see role_eligibility.py)."""
    return {**role_eligibility.load_rules(), "branches": BRANCHES, "branch_labels": BRANCH_LABELS,
            "role_order": JOB_ROLES}


@app.put("/admin/role-rules")
def save_role_rules(
    body: schemas.RoleRulesIn,
    admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin)),
):
    try:
        saved = role_eligibility.validate_and_save_rules(
            body.threshold, {r: c.model_dump() for r, c in body.roles.items()}, JOB_ROLES)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return saved


@app.get("/admin/questions", response_model=list[schemas.QuestionOut])
def list_questions(admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin))):
    return [schemas.QuestionOut(**q) for q in vectorstore.list_questions()]


@app.post("/admin/questions", response_model=schemas.QuestionOut, status_code=status.HTTP_201_CREATED)
def create_question(
    body: schemas.QuestionCreate,
    admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin)),
):
    question = vectorstore.add_question(skill=body.skill, role=body.role, difficulty=body.difficulty, text=body.text)
    return schemas.QuestionOut(**question)


@app.delete("/admin/questions/{question_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_question(
    question_id: str,
    admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin)),
):
    deleted = vectorstore.delete_question(question_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Question not found")


@app.post("/admin/questions/reindex", response_model=schemas.ReindexResult)
def reindex_questions(admin_user: models.User = Depends(auth.require_role(models.RoleEnum.admin))):
    """
    Rebuilds the ChromaDB index from the current JSON question bank.
    Useful after several add/delete calls happened while sentence-transformers
    wasn't available, or just to force a clean re-embed.
    """
    try:
        count = vectorstore.reindex()
    except vectorstore.VectorStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return schemas.ReindexResult(indexed_count=count)


# ---------------------------------------------------------------------------
# Resume / Role module (Stage 2) — upload, Resume Analysis Agent, retrieval
# ---------------------------------------------------------------------------

JOB_ROLES = [
    "Backend Developer",
    "Frontend Developer",
    "Full Stack Developer",
    "Data Analyst",
    "Data Scientist",
    "AI / ML Engineer",
    "DevOps Engineer",
    "QA / Test Engineer",
    # Hardware / electronics tracks (ECE and computer-engineering students)
    "Embedded Engineer",
    "Electronics / Hardware Engineer",
    "VLSI / Digital Design Engineer",
    # Electrical / EEE
    "Electrical Design Engineer",
    "Control & Automation Engineer",
    # Mechanical
    "Mechanical Design Engineer",
    "Production / Manufacturing Engineer",
    # Civil
    "Structural Engineer",
    "Site / Construction Engineer",
    # Chemical
    "Process Engineer",
    # MBA / management
    "Business Analyst",
    "Marketing Executive",
    "Finance Analyst",
    "HR Executive",
]

# Roles with no software coding practical. Instead of a code editor round they get "worked
# solution" problems (calculations / cases in coding_problems.json, kind "worked"): the
# "Coding questions at the end" option is shown for them too, and the server always uses
# the worked set for these roles (and never offers it to the software roles).
WORKED_ROLES = {
    "Electrical Design Engineer", "Mechanical Design Engineer", "Production / Manufacturing Engineer",
    "Structural Engineer", "Site / Construction Engineer", "Process Engineer",
    "Marketing Executive", "Finance Analyst", "HR Executive",
}

# Which roles a candidate is offered is decided in role_eligibility.py: the
# branch gives a default list, and a strong resume can unlock other roles.
# The rules are editable by an admin (Role rules tab).

BRANCHES = ["CS", "IT", "ECE", "EEE", "Mech", "Civil", "Chem", "MBA", "Other"]
BRANCH_LABELS = {
    "CS": "CS / Computer Engineering",
    "IT": "IT",
    "ECE": "ECE / Electronics",
    "EEE": "EEE / Electrical",
    "Mech": "Mechanical",
    "Civil": "Civil",
    "Chem": "Chemical",
    "MBA": "MBA / Management",
    "Other": "Other",
}


def _suggest_roles_for(extracted: dict, branch: str) -> list:
    """Branch defaults + roles the resume proves -> ranked suggestions (never raises)."""
    eligible, unlocked = role_eligibility.eligible_roles(
        branch, extracted.get("skills", []), extracted.get("projects", []), JOB_ROLES)
    suggested = suggest_job_roles(
        extracted["skills"], extracted["experience_level"], branch, eligible)
    return role_eligibility.ensure_unlocked(suggested, unlocked)


def _resume_to_out(resume: models.Resume) -> schemas.ResumeOut:
    extracted = None
    if resume.extracted_json:
        try:
            extracted = schemas.ExtractedProfile(**json.loads(resume.extracted_json))
        except (json.JSONDecodeError, TypeError):
            extracted = None
    suggested_roles = []
    if resume.suggested_roles_json:
        try:
            suggested_roles = json.loads(resume.suggested_roles_json)
        except (json.JSONDecodeError, TypeError):
            suggested_roles = []
    return schemas.ResumeOut(
        id=resume.id,
        filename=resume.filename,
        branch=resume.branch,
        job_role=resume.job_role,
        suggested_roles=suggested_roles,
        role_notes=(role_eligibility.role_notes(
            resume.branch, extracted.skills, extracted.projects, suggested_roles) if extracted else {}),
        analysis_status=resume.analysis_status,
        analysis_error=resume.analysis_error,
        extracted=extracted,
        created_at=resume.created_at.isoformat(),
    )


@app.get("/resume/job-roles")
def list_job_roles():
    """Full fixed role list — used by suggest_job_roles() and by the admin question-bank tab."""
    return {"roles": JOB_ROLES}


@app.get("/resume/branches")
def list_branches():
    """Academic branch options shown at resume upload time."""
    return {"branches": BRANCHES, "labels": BRANCH_LABELS}


@app.post("/resume/upload", response_model=schemas.ResumeOut, status_code=status.HTTP_201_CREATED)
def upload_resume(
    branch: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.require_role(models.RoleEnum.candidate)),
):
    if branch not in BRANCHES:
        raise HTTPException(status_code=400, detail=f"Branch must be one of: {', '.join(BRANCHES)}")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    # Save under a UUID name so we never collide or trust the client filename as a path.
    stored_name = f"{uuid.uuid4().hex}{ext}"
    dest_path = UPLOAD_DIR / stored_name

    with dest_path.open("wb") as out_file:
        shutil.copyfileobj(file.file, out_file)

    if dest_path.stat().st_size > MAX_UPLOAD_BYTES:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Resume file too large (max 5 MB).")

    try:
        raw_text = resume_parser.extract_text(str(dest_path))
    except resume_parser.UnsupportedFileType as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))

    if not raw_text.strip():
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Could not extract any text from that file.")

    # Don't create a second row for the same resume: if this user already
    # uploaded identical text under the same branch, reuse that entry.
    duplicate = (
        db.query(models.Resume)
        .filter(
            models.Resume.user_id == current_user.id,
            models.Resume.branch == branch,
            models.Resume.raw_text == raw_text,
        )
        .order_by(models.Resume.created_at.desc())
        .first()
    )
    if duplicate:
        dest_path.unlink(missing_ok=True)
        return _resume_to_out(duplicate)

    resume = models.Resume(
        user_id=current_user.id,
        filename=file.filename,
        filepath=str(dest_path),
        branch=branch,
        job_role=None,  # chosen later, via /resume/{id}/select-role, from suggested_roles
        raw_text=raw_text,
        analysis_status=models.AnalysisStatusEnum.analyzing,
    )
    db.add(resume)
    db.commit()
    db.refresh(resume)

    # Synchronous call to the Groq-hosted model — fast enough for a demo
    # request/response cycle. Move this to a background task / queue once
    # resumes get long.
    try:
        extracted = analyze_resume(raw_text, branch)
        resume.extracted_json = json.dumps(extracted)
        resume.analysis_status = models.AnalysisStatusEnum.done
        resume.analysis_error = None

        # suggest_job_roles() never raises — it degrades to a non-LLM
        # scoring fallback, so this always produces something to pick from.
        suggested = _suggest_roles_for(extracted, branch)
        resume.suggested_roles_json = json.dumps(suggested)
    except LocalLLMError as exc:
        resume.analysis_status = models.AnalysisStatusEnum.failed
        resume.analysis_error = str(exc)

    db.commit()
    db.refresh(resume)
    return _resume_to_out(resume)


@app.post("/resume/{resume_id}/select-role", response_model=schemas.ResumeOut)
def select_role(
    resume_id: int,
    body: schemas.SelectRoleRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.require_role(models.RoleEnum.candidate)),
):
    """
    Confirms which of the Resume Analysis Agent's suggested roles the
    candidate wants to interview for. Must be one of the roles actually
    suggested for this resume — pick from GET-ing the resume first.
    """
    resume = db.query(models.Resume).filter(models.Resume.id == resume_id).first()
    if not resume or resume.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Resume not found")
    if resume.analysis_status != models.AnalysisStatusEnum.done:
        raise HTTPException(status_code=400, detail="This resume hasn't finished analysis yet.")

    suggested = json.loads(resume.suggested_roles_json) if resume.suggested_roles_json else []
    if body.role not in suggested:
        raise HTTPException(
            status_code=400,
            detail=f"'{body.role}' wasn't one of the suggested roles for this resume: {', '.join(suggested)}",
        )

    resume.job_role = body.role
    db.commit()
    db.refresh(resume)
    return _resume_to_out(resume)


@app.post("/resume/{resume_id}/reanalyze", response_model=schemas.ResumeOut)
def reanalyze_resume(
    resume_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.get_current_user),
):
    """Retry the Resume Analysis Agent, e.g. after fixing the API key or a rate limit."""
    resume = db.query(models.Resume).filter(models.Resume.id == resume_id).first()
    if not resume or (resume.user_id != current_user.id and current_user.role != models.RoleEnum.admin):
        raise HTTPException(status_code=404, detail="Resume not found")

    try:
        extracted = analyze_resume(resume.raw_text or "", resume.branch)
        resume.extracted_json = json.dumps(extracted)
        resume.analysis_status = models.AnalysisStatusEnum.done
        resume.analysis_error = None

        suggested = _suggest_roles_for(extracted, resume.branch)
        resume.suggested_roles_json = json.dumps(suggested)
        # If re-analysis changed the picture enough that the previously
        # confirmed role isn't even suggested anymore, don't silently keep
        # a stale selection — make the candidate re-confirm.
        if resume.job_role and resume.job_role not in suggested:
            resume.job_role = None
    except LocalLLMError as exc:
        resume.analysis_status = models.AnalysisStatusEnum.failed
        resume.analysis_error = str(exc)

    db.commit()
    db.refresh(resume)
    return _resume_to_out(resume)


@app.get("/resume/me", response_model=list[schemas.ResumeOut])
def list_my_resumes(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.get_current_user),
):
    resumes = (
        db.query(models.Resume)
        .filter(models.Resume.user_id == current_user.id)
        .order_by(models.Resume.created_at.desc())
        .all()
    )
    return [_resume_to_out(r) for r in resumes]


# ---------------------------------------------------------------------------
# Interview module (Stage 3) — Orchestrator + Question Generation +
# Session/Proctoring agents
# ---------------------------------------------------------------------------

# Practical (coding) questions are not a separate round: they are simply the
# last questions of the interview, asked one at a time after the normal ones.
# They sit on top of max_questions and have no timer of their own.
PRACTICAL_QUESTIONS = 2

# How answers are scored during the interview to adapt the next question:
# llm = full evaluator (most accurate, +latency), fast = instant heuristic, off = no adaptation.
ADAPTIVE_SCORING = os.getenv("ADAPTIVE_SCORING", "llm").lower()


def _practical_turns(session: models.InterviewSession) -> list:
    return [t for t in sorted(session.turns, key=lambda t: t.sequence) if t.category == "coding"]


def _seconds_remaining(session: models.InterviewSession) -> Optional[int]:
    if session.status != models.SessionStatusEnum.active:
        return None
    if _practical_turns(session):     # the practical questions at the end are untimed
        return None
    from datetime import datetime as _dt_rem
    elapsed = (_dt_rem.utcnow() - session.started_at).total_seconds()
    return max(0, int(session.time_limit_minutes * 60 - elapsed))


def _session_to_out(session: models.InterviewSession) -> schemas.SessionOut:
    turns = sorted(session.turns, key=lambda t: t.sequence)
    report = None
    if session.report_json:
        try:
            report = schemas.ReportOut(**json.loads(session.report_json))
        except (json.JSONDecodeError, TypeError):
            report = None
    return schemas.SessionOut(
        id=session.id,
        resume_id=session.resume_id,
        job_role=session.job_role,
        status=session.status,
        end_reason=session.end_reason,
        max_questions=session.max_questions,
        time_limit_minutes=session.time_limit_minutes,
        interview_type=session.interview_type,
        level=session.level,
        focus=interview_config.parse_csv(session.focus),
        topics=interview_config.parse_csv(session.topics),
        domain_mix=bool(session.domain_mix),
        followups=bool(session.followups),
        seconds_remaining=_seconds_remaining(session),
        coding_round=bool(session.coding_round),
        practical_questions=PRACTICAL_QUESTIONS if session.coding_round else 0,
        coding_language=session.coding_language or "python",
        turns=[schemas.TurnOut.model_validate(t) for t in turns],
        report=report,
        share_token=session.share_token,
    )


def _session_config(session: models.InterviewSession) -> dict:
    """Rebuilds the interview config (type/focus/topics/level) stored on a session."""
    return {
        "interview_type": session.interview_type,
        "focus": interview_config.parse_csv(session.focus) or interview_config.DEFAULT_FOCUS.get(
            session.interview_type, ["resume_role"]),
        "topics": interview_config.parse_csv(session.topics),
        "level": session.level,
        "domain_mix": bool(session.domain_mix),
        "followups": bool(session.followups),
    }


def _turn_dict(t) -> dict:
    return {
        "skill": t.skill,
        "difficulty": t.difficulty,
        "is_stretch": bool(t.is_stretch),
        "category": t.category,
        "overall_score": t.overall_score,
        "score_technical": t.score_technical,
        "score_communication": t.score_communication,
        "score_confidence": t.score_confidence,
        "score_face": t.score_face,
        "eval_feedback": t.eval_feedback,
    }


def _apply_face_confidence(scores: dict, turn: models.InterviewTurn) -> None:
    """Blends the webcam expression score (if this answer has one) into the confidence score."""
    face = face_confidence.apply_to_scores(
        scores, face_confidence.loads(turn.face_summary), response_evaluation_agent._overall)
    turn.score_face = face


def _get_extracted_profile(resume: models.Resume) -> dict:
    if not resume.extracted_json:
        raise HTTPException(
            status_code=400,
            detail="This resume hasn't been analyzed yet (or analysis failed). "
                   "Upload/reanalyze it on the Resume page first.",
        )
    return json.loads(resume.extracted_json)


@app.post("/interview/start", response_model=schemas.SessionOut, status_code=status.HTTP_201_CREATED)
def start_interview(
    body: schemas.StartInterviewRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.require_role(models.RoleEnum.candidate)),
):
    resume = db.query(models.Resume).filter(models.Resume.id == body.resume_id).first()
    if not resume or resume.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Resume not found")
    if not resume.job_role:
        raise HTTPException(
            status_code=400,
            detail="Pick a job role for this resume first — see the suggested roles on the Resume page.",
        )

    profile = _get_extracted_profile(resume)

    interview_type, focus, topics, domain_mix = body.interview_type, body.focus, body.topics, body.domain_mix
    if body.retry_weak:
        plan = progress.plan_retry(_progress_for_user(db, current_user)["weak_topics"])
        if not plan:
            raise HTTPException(
                status_code=400,
                detail="No weak topics to practise yet. Finish a few practice sessions first, "
                       "or you may already be doing well everywhere.")
        interview_type, focus, topics, domain_mix = plan["interview_type"], plan["focus"], plan["topics"], False

    try:
        config = interview_config.normalize(
            interview_type, focus, topics, body.level, domain_mix,
            body.followups)
        coding_language = coding_agent.normalize_language(body.coding_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if resume.job_role in WORKED_ROLES:
        coding_language = coding_agent.WORKED_LANGUAGE          # no code editor for these roles
    elif coding_language == coding_agent.WORKED_LANGUAGE:
        coding_language = coding_agent.DEFAULT_LANGUAGE         # worked problems exist only for WORKED_ROLES

    session = models.InterviewSession(
        user_id=current_user.id,
        resume_id=resume.id,
        job_role=resume.job_role,
        max_questions=body.max_questions,
        time_limit_minutes=body.time_limit_minutes,
        interview_type=config["interview_type"],
        level=config["level"],
        focus=",".join(config["focus"]),
        topics=",".join(config["topics"]),
        domain_mix=1 if config["domain_mix"] else 0,
        followups=1 if config["followups"] else 0,
        coding_round=1 if body.coding_round else 0,
        coding_language=coding_language,
        status=models.SessionStatusEnum.active,
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    first_question = orchestrator.start_interview(
        profile, resume.job_role, config,
        past_texts=_past_question_texts(db, current_user.id, session.id))
    turn = models.InterviewTurn(
        session_id=session.id,
        sequence=0,
        skill=first_question["skill"],
        difficulty=first_question["difficulty"],
        category=first_question["category"],
        is_stretch=1 if first_question["is_stretch"] else 0,
        question_text=first_question["question_text"],
    )
    db.add(turn)
    db.commit()
    db.refresh(session)

    return _session_to_out(session)


def _progress_for_user(db: Session, user: models.User) -> dict:
    sessions = (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.user_id == user.id)
        .order_by(models.InterviewSession.started_at.asc())
        .all()
    )
    rows = []
    for s in sessions:
        rows.append({
            "id": s.id, "resume_id": s.resume_id, "job_role": s.job_role, "level": s.level,
            "interview_type": s.interview_type,
            "status": s.status.value if hasattr(s.status, "value") else str(s.status),
            "started_at": s.started_at.isoformat() if s.started_at else None,
            "turns": [_turn_dict(t) for t in sorted(s.turns, key=lambda t: t.sequence)
                      if t.answer_text is not None],
        })
    return progress.build_progress(rows)


@app.get("/progress/me")
def my_progress(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.get_current_user),
):
    """Student's own progress across sessions: timeline, per-skill trends, weak topics."""
    return _progress_for_user(db, current_user)


@app.get("/interview/me", response_model=list[schemas.SessionOut])
def list_my_interviews(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.get_current_user),
):
    """All of the current user's sessions, most recent first — powers the /reports page."""
    sessions = (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.user_id == current_user.id)
        .order_by(models.InterviewSession.started_at.desc())
        .all()
    )
    return [_session_to_out(s) for s in sessions]


@app.get("/interview/{session_id}", response_model=schemas.SessionOut)
def get_interview(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.get_current_user),
):
    session = db.query(models.InterviewSession).filter(models.InterviewSession.id == session_id).first()
    if not session or (session.user_id != current_user.id and current_user.role != models.RoleEnum.admin):
        raise HTTPException(status_code=404, detail="Interview session not found")
    return _session_to_out(session)


@app.post("/interview/{session_id}/report/regenerate", response_model=schemas.SessionOut)
def regenerate_report(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.get_current_user),
):
    """Retry the Feedback & Recommendation Agent, e.g. after fixing the API key or a rate limit."""
    session = db.query(models.InterviewSession).filter(models.InterviewSession.id == session_id).first()
    if not session or (session.user_id != current_user.id and current_user.role != models.RoleEnum.admin):
        raise HTTPException(status_code=404, detail="Interview session not found")
    if session.status != models.SessionStatusEnum.completed:
        raise HTTPException(status_code=400, detail="This session hasn't completed yet.")

    _score_pending_turns(db, session)   # retries anything left unscored (e.g. model was down)
    turns = sorted(session.turns, key=lambda t: t.sequence)
    turn_dicts = [_turn_dict(t) for t in turns]
    report = orchestrator.generate_session_report(
        job_role=session.job_role, turns=turn_dicts,
        interview_type=session.interview_type, level=session.level)
    session.report_json = json.dumps(report)
    db.commit()
    db.refresh(session)
    return _session_to_out(session)


# ---------------------------------------------------------------------------
# Report extras: answer suggestions, PDF download, share link
# ---------------------------------------------------------------------------

def _own_completed_session(db: Session, session_id: int, user: models.User,
                           owner_only: bool = False) -> models.InterviewSession:
    """Loads a session the user may see (owner, or admin for read-only things)."""
    session = db.query(models.InterviewSession).filter(models.InterviewSession.id == session_id).first()
    allowed = session and (session.user_id == user.id or (not owner_only and user.role == models.RoleEnum.admin))
    if not allowed:
        raise HTTPException(status_code=404, detail="Interview session not found")
    if session.status != models.SessionStatusEnum.completed:
        raise HTTPException(status_code=400, detail="This session hasn't completed yet.")
    return session


@app.post("/interview/{session_id}/turns/{turn_id}/suggestions", response_model=schemas.TurnOut)
def suggest_turn_answer(
    session_id: int,
    turn_id: int,
    force: bool = False,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.require_role(models.RoleEnum.candidate)),
):
    """
    "Suggestions to improve my answer": a few short, practical tips for the student's own
    answer (no fixed format such as STAR). Saved on the turn, so asking again returns the
    saved version unless ?force=true (the "Get new suggestions" button).
    """
    session = _own_completed_session(db, session_id, current_user, owner_only=True)
    turn = next((t for t in session.turns if t.id == turn_id), None)
    if turn is None or turn.answer_text is None:
        raise HTTPException(status_code=404, detail="Answer not found")
    if turn.category == "coding":
        raise HTTPException(status_code=400, detail="Practical (code) answers don't get written suggestions.")

    if turn.suggestions and not force:
        return schemas.TurnOut.model_validate(turn)

    try:
        missing = json.loads(turn.eval_points or "{}").get("missing", [])
    except json.JSONDecodeError:
        missing = []
    with timed("Answer suggestions (LLM)"):
        result = orchestrator.suggest_answer(
            job_role=session.job_role, question_text=turn.question_text, answer_text=turn.answer_text,
            interview_type=session.interview_type, category=turn.category, missing=missing)
    if not result["ok"]:
        raise HTTPException(status_code=400 if result["code"] == "too_short" else 503, detail=result["error"])

    turn.suggestions = json.dumps(result["suggestions"])
    db.commit()
    db.refresh(turn)
    return schemas.TurnOut.model_validate(turn)


def _pdf_response(view: dict, session_id: int) -> Response:
    try:
        pdf = report_export.render_pdf(view)
    except ImportError:
        raise HTTPException(status_code=503, detail="PDF export needs the 'reportlab' package: pip install reportlab")
    return Response(content=pdf, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="interview-report-{session_id}.pdf"',
        "Cache-Control": "no-store",
    })


@app.get("/interview/{session_id}/report.pdf")
def download_report_pdf(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.get_current_user),
):
    session = _own_completed_session(db, session_id, current_user)
    if not session.report_json:
        raise HTTPException(status_code=409, detail="The report isn't ready yet. Try again in a moment.")
    owner = db.get(models.User, session.user_id)
    return _pdf_response(report_export.build_view(session, owner.full_name if owner else "Student"), session.id)


@app.post("/interview/{session_id}/share")
def create_share_link(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.require_role(models.RoleEnum.candidate)),
):
    """Creates (or returns the existing) public read-only link to this report."""
    session = _own_completed_session(db, session_id, current_user, owner_only=True)
    if not session.report_json:
        raise HTTPException(status_code=409, detail="The report isn't ready yet. Try again in a moment.")
    if not session.share_token:
        session.share_token = uuid.uuid4().hex
        db.commit()
    return {"share_token": session.share_token, "share_path": f"/r/{session.share_token}"}


@app.delete("/interview/{session_id}/share", status_code=status.HTTP_204_NO_CONTENT)
def revoke_share_link(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.require_role(models.RoleEnum.candidate)),
):
    """Turns the public link off; the old URL stops working immediately."""
    session = _own_completed_session(db, session_id, current_user, owner_only=True)
    session.share_token = None
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _shared_session(db: Session, token: str) -> Optional[models.InterviewSession]:
    if len(token) != 32 or not all(c in "0123456789abcdef" for c in token):
        return None
    return (db.query(models.InterviewSession)
            .filter(models.InterviewSession.share_token == token,
                    models.InterviewSession.status == models.SessionStatusEnum.completed)
            .first())


@app.get("/r/{token}", response_class=HTMLResponse, include_in_schema=False)
def shared_report_page(token: str, request: Request, db: Session = Depends(get_db)):
    """Public, read-only report page (no login). Anyone holding the secret link can open it."""
    session = _shared_session(db, token)
    headers = {"Cache-Control": "no-store", "X-Robots-Tag": "noindex, nofollow"}
    if not session or not session.report_json:
        return templates.TemplateResponse("shared_report.html", {"request": request, "missing": True, "token": token},
                                          status_code=404, headers=headers)
    owner = db.get(models.User, session.user_id)
    view = report_export.build_view(session, owner.full_name if owner else "Student")
    view["student"] = view["first_name"]      # public page: first name only
    return templates.TemplateResponse("shared_report.html", {"request": request, "missing": False, "token": token,
                                                             "v": view}, headers=headers)


@app.get("/r/{token}/report.pdf", include_in_schema=False)
def shared_report_pdf(token: str, db: Session = Depends(get_db)):
    session = _shared_session(db, token)
    if not session or not session.report_json:
        raise HTTPException(status_code=404, detail="This report link is no longer available.")
    owner = db.get(models.User, session.user_id)
    view = report_export.build_view(session, owner.full_name if owner else "Student")
    view["student"] = view["first_name"]
    return _pdf_response(view, session.id)


def _answered_turn_dicts(turns: list) -> list:
    """Only *answered* turns feed the report, so a question still open when
    time ran out doesn't drag the averages down."""
    return [_turn_dict(t) for t in turns if t.answer_text is not None]


def _complete_session(session: models.InterviewSession, reason: str) -> None:
    """
    Marks a session finished. The Feedback & Recommendation report (an LLM
    call) is deliberately NOT generated here: doing it inline made the last
    answer wait for scoring *plus* a full report. Instead the caller queues
    _generate_report_in_background() to run after the response is sent, and
    the interview page polls until the report appears (it also survives the
    candidate closing the tab).
    """
    from datetime import datetime as _dt_done

    session.status = models.SessionStatusEnum.completed
    session.end_reason = reason
    session.ended_at = _dt_done.utcnow()
    session.report_json = None
    session.report_error = None


def _score_pending_turns(db: Session, session: models.InterviewSession) -> None:
    """
    Scores every answered turn that has no score yet, writing score + feedback
    onto the turn. This is where all answer scoring happens now (it used to run
    after each answer). Regular answers go to the Response Evaluation Agent,
    practical questions to the code reviewer. Never raises: a turn the model
    can't score keeps eval_error and "Regenerate report" retries it.
    """
    for turn in sorted(session.turns, key=lambda t: t.sequence):
        if turn.answer_text is None or turn.overall_score is not None:
            continue
        if turn.category == "coding":
            try:
                problem_id = json.loads(turn.eval_points or "{}").get("problem_id")
            except json.JSONDecodeError:
                problem_id = None
            problem = coding_agent.get_problem(problem_id) or {}
            with timed("code review (LLM)"):
                result = orchestrator.evaluate_code(
                    language=session.coding_language or "python",
                    question_text=turn.question_text,
                    expected_points=problem.get("expected_points", []),
                    submission=turn.answer_text,
                    level=session.level,
                )
            extra = {"problem_id": problem_id}
        else:
            with timed("answer scoring (LLM)"):
                result = orchestrator.evaluate_answer(
                    job_role=session.job_role, skill=turn.skill, difficulty=turn.difficulty,
                    question_text=turn.question_text, answer_text=turn.answer_text,
                    interview_type=session.interview_type, level=session.level,
                    is_stretch=bool(turn.is_stretch),
                )
            extra = {}
        if result["ok"]:
            s = result["scores"]
            if turn.category != "coding":
                _apply_face_confidence(s, turn)
            turn.score_technical = s["technical_accuracy"]
            turn.score_communication = s["communication"]
            turn.score_confidence = s["confidence"]
            turn.overall_score = s["overall_score"]
            turn.eval_feedback = s["feedback"]
            turn.eval_points = json.dumps({**extra, "covered": s.get("covered", []),
                                            "missing": s.get("missing", [])})
            turn.eval_error = None
        else:
            turn.eval_error = result["error"]
        db.commit()   # save each turn as soon as it is scored


def _generate_report_in_background(session_id: int) -> None:
    """Runs after the HTTP response is sent; uses its own DB session.
    Scores all answers first, then writes the session report."""
    db = SessionLocal()
    try:
        session = db.get(models.InterviewSession, session_id)
        if not session or session.report_json:
            return
        _score_pending_turns(db, session)
        turns = sorted(session.turns, key=lambda t: t.sequence)
        with timed("session report (LLM)"):
            report = orchestrator.generate_session_report(
                job_role=session.job_role, turns=_answered_turn_dicts(turns),
                interview_type=session.interview_type, level=session.level
            )
        session.report_json = json.dumps(report)
        session.report_error = None
        db.commit()
    finally:
        db.close()


PAST_QUESTION_WINDOW = 40      # how many of a student's earlier questions new sessions try to avoid
PAST_CODING_WINDOW = 8


def _past_turns(db: Session, user_id: int, exclude_session_id: Optional[int]):
    """The student's questions from EARLIER sessions, newest first."""
    q = (db.query(models.InterviewTurn.question_text, models.InterviewTurn.is_followup,
                  models.InterviewTurn.category, models.InterviewTurn.eval_points)
           .join(models.InterviewSession, models.InterviewSession.id == models.InterviewTurn.session_id)
           .filter(models.InterviewSession.user_id == user_id))
    if exclude_session_id is not None:
        q = q.filter(models.InterviewSession.id != exclude_session_id)
    return q.order_by(models.InterviewTurn.id.desc()).limit(PAST_QUESTION_WINDOW * 4).all()


def _past_question_texts(db: Session, user_id: int, exclude_session_id: Optional[int] = None) -> List[str]:
    """
    Main written questions this student already got in earlier sessions (oldest-first, newest last).
    Follow-ups are skipped (they depend on one answer) and so are practical problems (tracked by id).
    New sessions steer away from these, so the same settings don't produce the same questions.
    """
    seen, out = set(), []
    for text, is_followup, category, _ in _past_turns(db, user_id, exclude_session_id):
        if is_followup or category == "coding" or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= PAST_QUESTION_WINDOW:
            break
    return out[::-1]


def _past_coding_ids(db: Session, user_id: int, exclude_session_id: Optional[int] = None) -> List[str]:
    """Practical problem ids from earlier sessions (most recent few), so they rotate too."""
    ids = []
    for _, _, category, eval_points in _past_turns(db, user_id, exclude_session_id):
        if category != "coding":
            continue
        try:
            pid = json.loads(eval_points or "{}").get("problem_id")
        except json.JSONDecodeError:
            pid = None
        if pid and pid not in ids:
            ids.append(pid)
        if len(ids) >= PAST_CODING_WINDOW:
            break
    return ids


def _new_coding_turn(session: models.InterviewSession, profile: dict, sequence: int) -> models.InterviewTurn:
    """Builds the next practical question (problem picked from the bank, no LLM)."""
    used = []
    for t in _practical_turns(session):
        try:
            used.append(json.loads(t.eval_points or "{}").get("problem_id"))
        except json.JSONDecodeError:
            pass
    from sqlalchemy.orm import object_session
    db = object_session(session)
    earlier = _past_coding_ids(db, session.user_id, session.id) if db is not None else []
    q = orchestrator.create_coding_question(
        profile, session.job_role, _session_config(session), session.coding_language or "python",
        exclude_ids=[u for u in used if u] + earlier)
    return models.InterviewTurn(
        session_id=session.id,
        sequence=sequence,
        skill=q["skill"],
        difficulty=q["difficulty"],
        category="coding",
        is_stretch=0,
        is_followup=0,
        question_text=q["question_text"],
        eval_points=json.dumps({"problem_id": q["problem_id"]}),
    )


@app.post("/interview/{session_id}/finish", response_model=schemas.SessionOut)
def finish_interview(
    session_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.get_current_user),
):
    """
    Ends an active session now — used by the "End interview" button and by
    the countdown timer reaching zero while no answer is being written.
    An unanswered open question is discarded (it was never answered, so it
    shouldn't appear in the transcript or the report).
    """
    session = db.query(models.InterviewSession).filter(models.InterviewSession.id == session_id).first()
    if not session or session.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Interview session not found")
    if session.status != models.SessionStatusEnum.active:
        raise HTTPException(status_code=400, detail="This interview session has already ended.")

    turns = sorted(session.turns, key=lambda t: t.sequence)
    if turns and turns[-1].answer_text is None:
        db.delete(turns[-1])
        turns = turns[:-1]

    timed_out = _seconds_remaining(session) == 0
    if timed_out and session.coding_round and not any(t.category == "coding" for t in turns):
        # Question time is up, but the candidate asked for practical questions: start them now.
        resume = db.query(models.Resume).filter(models.Resume.id == session.resume_id).first()
        db.add(_new_coding_turn(session, _get_extracted_profile(resume), len(turns)))
        db.commit()
        db.refresh(session)
        return _session_to_out(session)
    _complete_session(
        session,
        f"Session time limit of {session.time_limit_minutes} minutes reached." if timed_out
        else "Interview ended early by the candidate.",
    )
    db.commit()
    background_tasks.add_task(_generate_report_in_background, session.id)
    db.refresh(session)
    return _session_to_out(session)


@app.post("/interview/{session_id}/answer", response_model=schemas.SessionOut)
def submit_answer(
    background_tasks: BackgroundTasks,
    session_id: int,
    body: schemas.AnswerRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth.require_role(models.RoleEnum.candidate)),
):
    session = db.query(models.InterviewSession).filter(models.InterviewSession.id == session_id).first()
    if not session or session.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Interview session not found")
    if session.status != models.SessionStatusEnum.active:
        raise HTTPException(status_code=400, detail="This interview session has already ended.")

    turns = sorted(session.turns, key=lambda t: t.sequence)
    current_turn = turns[-1]
    if current_turn.answer_text is not None:
        raise HTTPException(status_code=400, detail="The current question already has an answer recorded.")

    if current_turn.category == "coding" and len(body.answer_text) > coding_agent.MAX_SUBMISSION_CHARS:
        raise HTTPException(status_code=400, detail="That submission is too long (max 20,000 characters).")

    current_turn.answer_text = body.answer_text
    current_turn.answered_at = None  # set below after commit-safe import
    from datetime import datetime as _dt
    current_turn.answered_at = _dt.utcnow()
    if current_turn.category != "coding" and body.face is not None:
        current_turn.face_summary = face_confidence.dumps(body.face.model_dump())
    db.commit()

    if current_turn.category == "coding":
        return _after_practical_answer(session, current_turn, background_tasks, db)

    # Adaptive loop: score this answer now (hidden from the student until the
    # report) so the next question's difficulty, follow-up and topic respond to
    # how they actually did. ADAPTIVE_SCORING = llm (default) | fast | off.
    resume = db.query(models.Resume).filter(models.Resume.id == session.resume_id).first()
    profile = _get_extracted_profile(resume)
    asked_texts = [t.question_text for t in turns]
    past_texts = _past_question_texts(db, session.user_id, session.id)

    with timed("live answer scoring"):
        live = orchestrator.live_score(
            job_role=session.job_role, skill=current_turn.skill, difficulty=current_turn.difficulty,
            question_text=current_turn.question_text, answer_text=current_turn.answer_text,
            interview_type=session.interview_type, level=session.level,
            is_stretch=bool(current_turn.is_stretch), mode=ADAPTIVE_SCORING)
    covered, missing = [], []
    if live["scores"]:
        s_ = live["scores"]
        _apply_face_confidence(s_, current_turn)
        current_turn.score_technical = s_["technical_accuracy"]
        current_turn.score_communication = s_["communication"]
        current_turn.score_confidence = s_["confidence"]
        current_turn.overall_score = s_["overall_score"]
        current_turn.eval_feedback = s_["feedback"]
        current_turn.eval_points = json.dumps({"covered": s_.get("covered", []),
                                               "missing": s_.get("missing", [])})
        current_turn.eval_error = None
        covered, missing = s_.get("covered", []), s_.get("missing", [])
        db.commit()
    steer = live["steer"]

    last_turn = {
        "question_text": current_turn.question_text,
        "answer_text": current_turn.answer_text,
        "skill": current_turn.skill,
        "difficulty": current_turn.difficulty,
        "category": current_turn.category,
        "is_stretch": bool(current_turn.is_stretch),
        "is_followup": bool(current_turn.is_followup),
        "overall_score": steer,
        "covered": covered,
        "missing": missing,
        "unscored": steer is None,
    }
    # Steering history: this answer plus earlier main (non-follow-up, non-stretch,
    # non-coding) answers that were scored. Oldest first.
    history = [t.overall_score for t in turns[:-1]
               if t.overall_score is not None and not t.is_followup
               and not t.is_stretch and t.category != "coding"]
    # (kind, score) of every MAIN question so far incl. this one, for adaptive question kinds
    category_history = [(t.category, None if t.is_stretch else t.overall_score) for t in turns[:-1]
                        if not t.is_followup and t.category != "coding"]
    if not current_turn.is_followup and current_turn.category != "coding":
        category_history.append((current_turn.category, None if current_turn.is_stretch else steer))
    recent_scores = history + ([steer] if steer is not None and not current_turn.is_stretch else [])
    # Difficulty adapts from the last MAIN question's level (a follow-up
    # keeps its parent's difficulty anyway).
    core_turns = [t for t in turns if not t.is_followup]

    with timed("next question (total)"):
        result = orchestrator.next_turn(
            extracted_profile=profile,
            job_role=session.job_role,
            questions_asked=len(turns),
            started_at=session.started_at,
            asked_texts=asked_texts,
            last_difficulty=current_turn.difficulty,
            last_overall_score=steer,
            recent_scores=recent_scores or None,
            category_history=category_history,
            max_questions=session.max_questions,
            session_minutes=session.time_limit_minutes,
            config=_session_config(session),
            last_turn=last_turn,
            core_asked=len(core_turns),
            followups_asked=len(turns) - len(core_turns),
            past_texts=past_texts,
        )

    report_needed = False
    if result["continue"]:
        next_q = result["question"]
        new_turn = models.InterviewTurn(
            session_id=session.id,
            sequence=len(turns),
            skill=next_q["skill"],
            difficulty=next_q["difficulty"],
            category=next_q["category"],
            is_stretch=1 if next_q["is_stretch"] else 0,
            is_followup=1 if next_q.get("is_followup") else 0,
            question_text=next_q["question_text"],
        )
        db.add(new_turn)
    elif session.coding_round and not any(t.category == "coding" for t in turns):
        # Interview questions are done -> the practical questions come next.
        db.add(_new_coding_turn(session, profile, len(turns)))
    else:
        _complete_session(session, result["reason"])
        report_needed = True

    db.commit()
    if report_needed:
        background_tasks.add_task(_generate_report_in_background, session.id)
    db.refresh(session)
    return _session_to_out(session)


def _after_practical_answer(session, turn, background_tasks, db):
    """A practical question was answered (code is never executed). Ask the next
    one, or close the interview once all of them are done. Scoring happens later,
    together with every other answer, when the report is built."""
    turns = sorted(session.turns, key=lambda t: t.sequence)
    if len(_practical_turns(session)) < PRACTICAL_QUESTIONS:
        resume = db.query(models.Resume).filter(models.Resume.id == session.resume_id).first()
        db.add(_new_coding_turn(session, _get_extracted_profile(resume), len(turns)))
        db.commit()
        db.refresh(session)
        return _session_to_out(session)

    _complete_session(session, "Interview completed.")
    db.commit()
    background_tasks.add_task(_generate_report_in_background, session.id)
    db.refresh(session)
    return _session_to_out(session)


# ---------------------------------------------------------------------------
# Voice input (Stage 8) — speech-to-text for spoken answers
# ---------------------------------------------------------------------------

MAX_VOICE_UPLOAD_BYTES = 15 * 1024 * 1024  # ~15MB is generous for a single spoken answer


@app.post("/voice/transcribe")
def transcribe_voice(
    file: UploadFile = File(...),
    current_user: models.User = Depends(auth.get_current_user),
):
    """
    Transcribes a recorded answer (browser MediaRecorder blob -> local
    faster-whisper) so the candidate can speak instead of type. Returns
    plain text for the frontend to drop into the answer box — this
    endpoint doesn't touch InterviewTurn rows itself, submitting the
    transcribed answer is still a separate POST /interview/{id}/answer
    call, same as a typed answer.
    """
    audio_bytes = file.file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="No audio received.")
    if len(audio_bytes) > MAX_VOICE_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Recording too large (max ~15MB / a few minutes).")

    suffix = Path(file.filename).suffix or ".webm"
    try:
        text = voice.transcribe_audio(audio_bytes, suffix=suffix)
    except voice.VoiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if not text:
        raise HTTPException(status_code=422, detail="Couldn't detect any speech in that recording — try again.")

    return {"text": text}


# ---------------------------------------------------------------------------
# Simple server-rendered pages (login / register / home screen)
# ---------------------------------------------------------------------------
# Note: the project's real frontend will be React.js (per slide 5). These
# routes exist only so the auth flow can be demoed end-to-end up through
# the home screen without standing up the React app yet.

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/login")


@app.get("/register", response_class=HTMLResponse, include_in_schema=False)
def register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})


@app.get("/login", response_class=HTMLResponse, include_in_schema=False)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})


@app.get("/home", response_class=HTMLResponse, include_in_schema=False)
def home_page(request: Request):
    # Auth check happens client-side via the JWT + /users/me call (see
    # home.html), since this is a plain server-rendered placeholder page
    # rather than the real React SPA.
    return templates.TemplateResponse("home.html", {"request": request})


@app.get("/resume", response_class=HTMLResponse, include_in_schema=False)
def resume_page(request: Request):
    return templates.TemplateResponse("resume.html", {"request": request, "branches": BRANCHES, "branch_labels": BRANCH_LABELS})


@app.get("/interview", response_class=HTMLResponse, include_in_schema=False)
def interview_page(request: Request):
    return templates.TemplateResponse("interview.html", {"request": request})


@app.get("/reports", response_class=HTMLResponse, include_in_schema=False)
def reports_page(request: Request):
    return templates.TemplateResponse("reports.html", {"request": request})


@app.get("/admin", response_class=HTMLResponse, include_in_schema=False)
def admin_page(request: Request):
    return templates.TemplateResponse("admin.html", {"request": request})
