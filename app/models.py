import enum
from datetime import datetime

from sqlalchemy import Column, Integer, String, Enum, DateTime, Text, ForeignKey
from sqlalchemy.orm import relationship
from .database import Base


class RoleEnum(str, enum.Enum):
    candidate = "candidate"
    admin = "admin"


class User(Base):
    """
    Matches the 'Users' entity referenced in the spec (slide 9/10):
    email + hashed password, role for RBAC (Candidate vs Admin).
    """
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(120), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(Enum(RoleEnum), default=RoleEnum.candidate, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    resumes = relationship("Resume", back_populates="owner", cascade="all, delete-orphan")


class AnalysisStatusEnum(str, enum.Enum):
    pending = "pending"
    analyzing = "analyzing"
    done = "done"
    failed = "failed"


class SessionStatusEnum(str, enum.Enum):
    active = "active"
    completed = "completed"


class InterviewSession(Base):
    """
    Stage 3 (slide 7 Orchestrator + Session/Proctoring Agent; slide 8
    adaptive loop). One row per live interview attempt against a specific
    analyzed resume.
    """
    __tablename__ = "interview_sessions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    resume_id = Column(Integer, ForeignKey("resumes.id"), nullable=False, index=True)
    job_role = Column(String(120), nullable=False)

    # Limits the candidate picked when starting: whichever is hit first
    # ends the session (see agents/session_agent.py).
    max_questions = Column(Integer, default=5, nullable=False)
    time_limit_minutes = Column(Integer, default=30, nullable=False)

    # Stage 11: what kind of interview this is (see interview_config.py).
    interview_type = Column(String(20), default="technical", nullable=False)  # hr | technical
    level = Column(String(10), default="medium", nullable=False)               # low | medium | hard
    focus = Column(String(120), default="resume_role", nullable=False)         # comma-separated sources
    topics = Column(String(300), default="", nullable=False)                   # comma-separated, technical "topic" focus
    domain_mix = Column(Integer, default=0, nullable=False)                    # HR: add job-domain questions
    followups = Column(Integer, default=1, nullable=False)                     # ask follow-ups based on answers
    # Optional practical "write the code" round added after the normal questions.
    coding_round = Column(Integer, default=0, nullable=False)
    coding_language = Column(String(20), default="python", nullable=False)

    status = Column(Enum(SessionStatusEnum), default=SessionStatusEnum.active, nullable=False)
    end_reason = Column(String(255), nullable=True)

    started_at = Column(DateTime, default=datetime.utcnow)
    ended_at = Column(DateTime, nullable=True)

    # Feedback & Recommendation Agent output (Stage 5, slide 7:
    # "Synthesizes session-level feedback — LLM only"). Generated once,
    # right after the session completes.
    report_json = Column(Text, nullable=True)
    report_error = Column(Text, nullable=True)

    # Public read-only link to this session's report (None = not shared).
    # Random 32-hex token; the student can create / revoke it from the report.
    share_token = Column(String(64), nullable=True, index=True)

    turns = relationship("InterviewTurn", back_populates="session", cascade="all, delete-orphan")


class InterviewTurn(Base):
    """One question/answer pair within an InterviewSession, in order."""
    __tablename__ = "interview_turns"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("interview_sessions.id"), nullable=False, index=True)
    sequence = Column(Integer, nullable=False)  # 0-based question number

    skill = Column(String(120), nullable=False)
    difficulty = Column(String(20), nullable=False)
    # Stage 11: which question source produced this (behavioral, case, topic, ...)
    category = Column(String(30), default="resume_role", nullable=False)
    # Deeper than the chosen level -> a weak answer is not held against the candidate.
    is_stretch = Column(Integer, default=0, nullable=False)
    # Follow-up to the previous question, built from the candidate's own answer.
    is_followup = Column(Integer, default=0, nullable=False)
    # JSON {"covered": [...], "missing": [...]} from the Response Evaluation Agent;
    # the raw material for choosing a follow-up.
    eval_points = Column(Text, nullable=True)
    question_text = Column(Text, nullable=False)
    answer_text = Column(Text, nullable=True)

    # Response Evaluation Agent output (Stage 4, slide 7: "Scores each
    # answer — LLM only"). Populated right after answer_text is submitted.
    score_technical = Column(Integer, nullable=True)     # 0-10
    score_communication = Column(Integer, nullable=True)  # 0-10
    score_confidence = Column(Integer, nullable=True)     # 0-10
    overall_score = Column(Integer, nullable=True)        # 0-10, drives difficulty adaptation
    eval_feedback = Column(Text, nullable=True)           # 1-2 sentence rationale
    eval_error = Column(Text, nullable=True)              # set if scoring failed (e.g. LLM unreachable)
    # "Suggestions to improve my answer": JSON {"suggestions": [str, ...]}
    # written by the Answer Suggestion Agent on request (None until the student asks).
    suggestions = Column(Text, nullable=True)

    # Facial-expression confidence (see face_confidence.py). The browser sends a numeric
    # summary of the webcam frames seen while this question was answered; no video is stored.
    face_summary = Column(Text, nullable=True)           # JSON {frames, face_frames, expressions{...}, model}
    score_face = Column(Integer, nullable=True)          # 1-9 from the expression mix; None = not scored

    asked_at = Column(DateTime, default=datetime.utcnow)
    answered_at = Column(DateTime, nullable=True)

    session = relationship("InterviewSession", back_populates="turns")


class Resume(Base):
    """
    Stage 2 (Resume / Role module — slide 13 'Data Layer' + slide 7
    'Resume Analysis Agent'). One row per uploaded resume. The raw file
    lives on disk (app/uploads/); this row stores the extracted text plus
    whatever the local LLM (Resume Analysis Agent) pulls out of it.

    Stage 7: job_role is no longer chosen at upload time. The candidate
    only picks their academic branch; the Resume Analysis Agent suggests
    candidate job roles from the extracted skills, stored in
    suggested_roles_json, and job_role stays NULL until the candidate
    confirms one via POST /resume/{id}/select-role.
    """
    __tablename__ = "resumes"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)

    filename = Column(String(255), nullable=False)
    filepath = Column(String(500), nullable=False)
    branch = Column(String(20), nullable=False)  # e.g. "CS", "IT", "ECE", "Other"
    job_role = Column(String(120), nullable=True)  # confirmed only after select-role

    raw_text = Column(Text, nullable=True)

    # Structured output of the Resume Analysis Agent, stored as JSON text
    # (skills, projects, experience_level) so we don't need a MySQL JSON
    # column dependency for the SQLite dev path.
    extracted_json = Column(Text, nullable=True)
    suggested_roles_json = Column(Text, nullable=True)  # list[str], from suggest_job_roles()
    analysis_status = Column(Enum(AnalysisStatusEnum), default=AnalysisStatusEnum.pending, nullable=False)
    analysis_error = Column(Text, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)

    owner = relationship("User", back_populates="resumes")
    sessions = relationship("InterviewSession", backref="resume", cascade="all, delete-orphan")
