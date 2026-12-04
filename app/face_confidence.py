"""
Facial-expression confidence.

The browser runs the face model on the candidate's webcam and sends ONLY a
small numeric summary per answer (how many frames, how many had a face, and
the mean expression probabilities). No video or images ever reach the server.

This module turns that summary into a 1-9 "expression confidence" score and
blends it with the wording-based confidence from
agents/response_evaluation_agent.compute_confidence().

Expressions are the 7 standard classes most face models output:
neutral, happy, sad, angry, fearful, disgusted, surprised.
(Models that use other names can be mapped in static/js/face_expression.js.)

The score is deliberately gentle: it is coaching feedback about how calm and
engaged you look, not a lie-detector. It is ignored when too few frames
contained a face (camera off, covered, looking away the whole time).
"""

import json
from typing import Optional

EXPRESSIONS = ("neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised")

# How "confident-looking" each expression is (1.0 = most).
WEIGHTS = {
    "happy": 1.0,
    "neutral": 0.8,
    "surprised": 0.5,
    "angry": 0.35,
    "disgusted": 0.3,
    "sad": 0.25,
    "fearful": 0.1,
}

MIN_FRAMES = 8            # ~2 s of video at 4 fps; below this the summary is noise
MIN_PRESENCE = 0.30       # share of frames with a face; below this we don't score
FACE_SHARE = 0.4          # weight of the face score in the final confidence (text gets 0.6)


def _clamp(v: float, lo: int = 1, hi: int = 9) -> int:
    return max(lo, min(hi, round(v)))


def clean_summary(summary: Optional[dict]) -> Optional[dict]:
    """Validates/normalises the client summary. Returns None if unusable."""
    if not isinstance(summary, dict):
        return None
    try:
        frames = int(summary.get("frames", 0))
        face_frames = int(summary.get("face_frames", 0))
        raw = summary.get("expressions") or {}
        expr = {k: max(0.0, float(raw.get(k, 0.0))) for k in EXPRESSIONS}
    except (TypeError, ValueError):
        return None
    if frames <= 0 or face_frames <= 0 or face_frames > frames:
        return None
    total = sum(expr.values())
    if total <= 0:
        return None
    expr = {k: round(v / total, 3) for k, v in expr.items()}   # make them sum to 1
    return {
        "frames": frames,
        "face_frames": face_frames,
        "expressions": expr,
        "model": str(summary.get("model") or "")[:40],
    }


def face_score(summary: Optional[dict]) -> Optional[int]:
    """1-9 from the expression mix and how often the face was in view; None if unreliable."""
    s = clean_summary(summary)
    if not s or s["frames"] < MIN_FRAMES:
        return None
    presence = s["face_frames"] / s["frames"]
    if presence < MIN_PRESENCE:
        return None
    raw = sum(WEIGHTS[k] * s["expressions"][k] for k in EXPRESSIONS)    # 0.1 .. 1.0
    score = 1 + 8 * raw
    score -= (1 - presence) * 3          # looking away / out of frame costs up to 3 points
    return _clamp(score)


def dominant_expression(summary: Optional[dict]) -> Optional[str]:
    s = clean_summary(summary)
    if not s:
        return None
    return max(s["expressions"], key=s["expressions"].get)


def blend(text_confidence: int, face: Optional[int]) -> int:
    """Final confidence: wording (60%) + expression (40%). Wording only if there is no face score."""
    if face is None:
        return text_confidence
    return _clamp((1 - FACE_SHARE) * text_confidence + FACE_SHARE * face)


def apply_to_scores(scores: dict, summary: Optional[dict], overall_fn) -> Optional[int]:
    """
    Mutates an evaluator `scores` dict in place: replaces "confidence" with the
    blended value and recomputes "overall_score". Returns the face score (or None).
    """
    face = face_score(summary)
    if face is None:
        return None
    scores["confidence_text"] = scores["confidence"]
    scores["confidence"] = blend(scores["confidence"], face)
    scores["overall_score"] = overall_fn(
        scores["technical_accuracy"], scores["communication"], scores["confidence"])
    return face


def dumps(summary: Optional[dict]) -> Optional[str]:
    s = clean_summary(summary)
    return json.dumps(s) if s else None


def loads(text: Optional[str]) -> Optional[dict]:
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
