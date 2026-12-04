import json
from typing import Dict, List, Optional
from pydantic import BaseModel, EmailStr, Field, field_validator
from .models import RoleEnum, AnalysisStatusEnum, SessionStatusEnum


class UserCreate(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6)
    role: RoleEnum = RoleEnum.candidate


class UserOut(BaseModel):
    id: int
    full_name: str
    email: EmailStr
    role: RoleEnum

    class Config:
        from_attributes = True


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: RoleEnum
    full_name: str


# --- Resume / Role module (Stage 2) ---------------------------------------

class ExtractedProfile(BaseModel):
    """Structured output of the Resume Analysis Agent."""
    skills: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    experience_level: str = "unknown"  # e.g. "fresher", "junior", "mid", "senior"
    top_skill: Optional[str] = None  # used by Question Generation Agent (Stage 3)


class ResumeOut(BaseModel):
    id: int
    filename: str
    branch: str
    job_role: Optional[str] = None
    suggested_roles: List[str] = Field(default_factory=list)
    role_notes: dict = Field(default_factory=dict)   # role -> "Suggested from your resume (...)"
    analysis_status: AnalysisStatusEnum
    analysis_error: Optional[str] = None
    extracted: Optional[ExtractedProfile] = None
    created_at: str

    class Config:
        from_attributes = True


class RoleRuleIn(BaseModel):
    branches: List[str] = Field(default_factory=list)
    unlock: str = "resume"          # resume | never


class RoleRulesIn(BaseModel):
    threshold: int = Field(2, ge=1, le=6)
    roles: dict[str, RoleRuleIn]


class SelectRoleRequest(BaseModel):
    role: str = Field(..., min_length=1, max_length=120)


# --- Interview module (Stage 3) --------------------------------------------

class StartInterviewRequest(BaseModel):
    resume_id: int
    # Session limits — whichever is reached first ends the interview.
    max_questions: int = Field(5, ge=3, le=15)
    time_limit_minutes: int = Field(30, ge=5, le=90)
    # Stage 11 — kind of interview (validated in interview_config.normalize)
    interview_type: str = "technical"            # "hr" | "technical"
    level: str = "medium"                        # "low" | "medium" | "hard"
    focus: List[str] = Field(default_factory=list)   # [] -> sensible default per type
    topics: List[str] = Field(default_factory=list)  # technical "topic" focus, e.g. ["Power BI", "SQL"]
    domain_mix: bool = True                      # HR only: add job-domain questions
    followups: bool = True                       # ask follow-ups based on the candidate's answers
    coding_round: bool = False                   # add practical (coding) questions at the end of the interview
    coding_language: str = "python"              # python | javascript | java | cpp | sql | embedded_c | verilog | worked
    # Phase 3: ignore type/focus/topics and build the session from the student's weak topics.
    retry_weak: bool = False


class TurnOut(BaseModel):
    id: int
    sequence: int
    skill: str
    difficulty: str
    question_text: str
    category: str = "resume_role"
    is_stretch: bool = False
    is_followup: bool = False
    answer_text: Optional[str] = None

    # Response Evaluation Agent output (Stage 4)
    score_technical: Optional[int] = None
    score_communication: Optional[int] = None
    score_confidence: Optional[int] = None
    overall_score: Optional[int] = None
    eval_feedback: Optional[str] = None
    eval_error: Optional[str] = None

    # "Suggestions to improve my answer" {"suggestions": [...]} (None until the student asks for them)
    suggestions: Optional[dict] = None

    # Facial-expression confidence (None when the camera was off / no face was seen)
    score_face: Optional[int] = None
    face_summary: Optional[dict] = None

    @field_validator("suggestions", "face_summary", mode="before")
    @classmethod
    def _parse_json_field(cls, v):
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                return None
        return v if isinstance(v, dict) else None

    class Config:
        from_attributes = True


class ReportOut(BaseModel):
    summary: str
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    recommendation: str
    readiness: str
    averages: dict


class SessionOut(BaseModel):
    id: int
    resume_id: int
    job_role: str
    status: SessionStatusEnum
    end_reason: Optional[str] = None
    max_questions: int = 5
    time_limit_minutes: int = 30
    interview_type: str = "technical"
    level: str = "medium"
    focus: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    domain_mix: bool = False
    followups: bool = True
    seconds_remaining: Optional[int] = None  # None once the session has ended (or during the practical questions)
    coding_round: bool = False                # True = practical questions are asked at the end
    practical_questions: int = 0              # how many practical questions that is (0 if not enabled)
    coding_language: str = "python"
    turns: List[TurnOut] = Field(default_factory=list)
    report: Optional[ReportOut] = None
    share_token: Optional[str] = None   # set while the report has a public share link

    class Config:
        from_attributes = True


class FaceSummary(BaseModel):
    """Numeric summary of the webcam frames seen while one answer was given. No images."""
    frames: int = Field(..., ge=0, le=100000)          # frames sampled
    face_frames: int = Field(..., ge=0, le=100000)     # of those, frames with a face found
    expressions: Dict[str, float] = Field(default_factory=dict)   # mean probability per expression
    model: str = Field("", max_length=40)


class AnswerRequest(BaseModel):
    answer_text: str = Field(..., min_length=1)
    face: Optional[FaceSummary] = None


# --- Admin dashboard (Stage 6) ---------------------------------------------

class CandidateSummary(BaseModel):
    """One row in the admin candidate-activity list."""
    id: int
    full_name: str
    email: EmailStr
    created_at: str
    resume_count: int
    session_count: int
    completed_session_count: int
    avg_overall_score: Optional[float] = None
    last_activity: Optional[str] = None


class CandidateDetail(BaseModel):
    """Full drill-down for one candidate."""
    id: int
    full_name: str
    email: EmailStr
    created_at: str
    resumes: List[ResumeOut] = Field(default_factory=list)
    sessions: List[SessionOut] = Field(default_factory=list)


class SkillAverage(BaseModel):
    skill: str
    avg_overall_score: float
    answer_count: int


class ReadinessCount(BaseModel):
    readiness: str
    count: int


class AdminStats(BaseModel):
    total_candidates: int
    total_resumes: int
    total_sessions: int
    active_sessions: int
    completed_sessions: int
    platform_avg_overall_score: Optional[float] = None
    readiness_distribution: List[ReadinessCount] = Field(default_factory=list)
    weakest_skills: List[SkillAverage] = Field(default_factory=list)  # lowest avg score first
    strongest_skills: List[SkillAverage] = Field(default_factory=list)  # highest avg score first
    sessions_per_job_role: dict = Field(default_factory=dict)


class QuestionOut(BaseModel):
    id: str
    skill: str
    role: str
    difficulty: str
    text: str


class QuestionCreate(BaseModel):
    skill: str = Field(..., min_length=1, max_length=80)
    role: str = Field(..., min_length=1, max_length=120)
    difficulty: str = Field(..., pattern="^(easy|medium|hard)$")
    text: str = Field(..., min_length=10, max_length=500)


class ReindexResult(BaseModel):
    indexed_count: int
