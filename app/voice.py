"""
Voice input (Stage 8): local, offline speech-to-text for spoken answers.

Adapted from a separate desktop tool the user had for a different job:
capturing Windows *system/speaker* audio via WASAPI loopback
(pyaudiowpatch) and transcribing it with faster-whisper. That capture
mechanism doesn't apply here — this is a web app, so audio comes from the
candidate's browser *microphone* (recorded client-side with the MediaRecorder
API and uploaded as a blob), not from OS-level loopback, and
pyaudiowpatch is Windows-only regardless. What *does* carry over, and is
the actually reusable part, is running faster-whisper fully locally
instead of a cloud speech API — same "everything stays on this machine"
principle as the LLM client (app/agents/local_llm.py).

Question playback (the other half of "voice in, voice out") doesn't need
a server-side TTS engine at all: the interview page uses the browser's
built-in SpeechSynthesis API to read questions aloud client-side. That
keeps this module scoped to speech-to-text only.

Model loads lazily on first use (not at import time) so app startup never
blocks on a ~150MB download, and follows the same
try/except-and-degrade-to-a-typed-error pattern as local_llm.py and
vectorstore.py — a candidate without the model downloaded yet can still
type their answer instead of speaking it.
"""

import os
import tempfile
from pathlib import Path

# tiny / base / small — bigger = more accurate but slower on CPU. "base" is
# a good speed/accuracy balance for spoken interview answers; set
# WHISPER_MODEL_SIZE=small if accuracy matters more than speed.
# English-only ".en" models are more accurate than the multilingual ones of the
# same size (and a little faster). "small.en" is the best accuracy that is still
# practical on a laptop CPU; use "base.en" if it is too slow, "medium.en" for
# the best accuracy on a strong machine.
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small.en")
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "1"))   # 1 = fastest; 2-5 = slightly more accurate
# Biases decoding toward vocabulary that comes up in technical interviews, so
# "SQL", "REST API", "Python" are not heard as similar-sounding words.
WHISPER_PROMPT = os.getenv(
    "WHISPER_PROMPT",
    "Interview answer about software, data and engineering: Python, Java, SQL, REST API, "
    "machine learning, database, algorithm, JavaScript, React, Docker, cloud.",
)
# Interviews here are English-only (multi-language voice is out of scope in
# the proposal). Fixing the language skips Whisper's language-detection
# pass, which saves time and stops short clips being mis-detected.
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "en") or None

_whisper_model = None


class VoiceError(Exception):
    """Raised when speech-to-text isn't available or a recording can't be transcribed."""


def _get_model():
    global _whisper_model
    if _whisper_model is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc
        except Exception as exc:
            # Same principle as vectorstore._get_embedder(): any import-time
            # failure (e.g. an environment/dependency conflict, not just
            # the package being absent) should degrade to a typed error
            # instead of crashing the request with a raw 500.
            raise VoiceError(
                f"Could not import faster-whisper (environment issue): {exc}"
            ) from exc
        try:
            _whisper_model = WhisperModel(
                WHISPER_MODEL_SIZE, device="cpu", compute_type="int8",
                cpu_threads=os.cpu_count() or 4,   # default is 4; use all cores
            )
        except Exception as exc:
            # Covers the model weights not being downloadable (no internet
            # on first run) the same way vectorstore._get_embedder() does.
            raise VoiceError(
                f"Could not load the Whisper speech-to-text model "
                f"(first run needs internet access to download it): {exc}"
            ) from exc
    return _whisper_model


def transcribe_audio(file_bytes: bytes, suffix: str = ".webm") -> str:
    """
    Transcribes a recorded answer. `file_bytes` is whatever the browser's
    MediaRecorder produced (webm/opus by default in Chrome/Edge; other
    browsers may send other containers — faster-whisper decodes via
    ffmpeg/av under the hood, so most common formats work as long as
    `suffix` roughly matches so the decoder can sniff the container).

    Returns the transcript (may be an empty string if no speech was
    detected — callers should treat that as "nothing to submit", not an
    error). Raises VoiceError if the model itself is unavailable.
    """
    model = _get_model()

    # NamedTemporaryFile(delete=True) keeps its own handle open for the
    # life of the `with` block. On Linux/macOS a second handle can still
    # open that same path (POSIX allows multiple open handles), which is
    # why this worked in testing — but on Windows the OS enforces an
    # exclusive lock on the still-open handle, so faster-whisper's
    # internal decoder can't reopen tmp.name and fails with
    # "PermissionError: [Errno 13] Permission denied". Fix: write with
    # delete=False, close our handle *before* handing the path to
    # faster-whisper, then clean up manually in `finally` — this works
    # identically on both platforms.
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(file_bytes)
        tmp.close()
        segments, _ = model.transcribe(
            tmp.name,
            language=WHISPER_LANGUAGE,
            beam_size=WHISPER_BEAM_SIZE,
            # Voice-activity filter: drops silence and background noise BEFORE Whisper
            # sees it. Faster (less audio to decode) and stops noise being "heard"
            # as made-up words.
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
            # Don't let one bad phrase (or noise) poison the next; avoids repeated/looping text.
            condition_on_previous_text=False,
            initial_prompt=WHISPER_PROMPT or None,
            no_speech_threshold=0.6,
            temperature=0.0,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()
    except Exception as exc:
        raise VoiceError(f"Could not transcribe that recording: {exc}") from exc
    finally:
        Path(tmp.name).unlink(missing_ok=True)
