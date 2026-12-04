"""
LLM client — talks to Groq's OpenAI-compatible API (hosted Qwen3 etc.).

This file keeps its old name (local_llm.py) and the old exception name
(LocalLLMError) so no agent had to change: every agent calls generate_json(),
never the provider directly. Swapping providers again means touching only
this file.

Setup:
    1. Create a free key at https://console.groq.com/keys
    2. Put GROQ_API_KEY=gsk_... in a .env file in the project root (see .env.example),
       or export it: export GROQ_API_KEY=gsk_...   (PowerShell: $env:GROQ_API_KEY="gsk_...")
    3. Optional: export GROQ_MODEL=<model id from https://console.groq.com/docs/models>

Quick check that your key + model work:
    python -m app.agents.local_llm

Free-tier notes: limits are per organisation (requests/min, requests/day,
tokens/min, tokens/day) and vary by model. Check Console -> Limits. This
client retries automatically on HTTP 429 (rate limit), honouring Groq's
Retry-After header, before giving up with a readable error.
"""

import json
import os
import re
import time
from typing import Optional

import requests

try:  # optional: lets you keep GROQ_API_KEY in a .env file (python-dotenv)
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from ..timing import ENABLED as _TIMING
except ImportError:          # imported outside the package (tests, scripts)
    _TIMING = False

GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")
REQUEST_TIMEOUT_SECONDS = int(os.getenv("GROQ_TIMEOUT", "60"))
MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "3"))      # extra attempts after a 429/5xx
MAX_BACKOFF_SECONDS = 20                                    # never sleep longer than this per retry

# Qwen3 "thinks" by default (emits <think>...</think>), which is slow and eats tokens.
# On Groq, reasoning_effort="none" turns that off for Qwen3. Other models (e.g. gpt-oss)
# use low/medium/high instead and reject "none". Override with GROQ_REASONING_EFFORT
# ("" = don't send the field at all). If Groq rejects the field, we retry without it.
_default_effort = "none" if GROQ_MODEL.lower().startswith("qwen/qwen3") else ""
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", _default_effort)

# One pooled HTTP session: reuses the TLS connection instead of reconnecting per call.
_session = requests.Session()


class LocalLLMError(Exception):
    """Raised when the LLM API is unreachable or returns something unusable."""


LLMError = LocalLLMError  # clearer alias for new code


def _api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise LocalLLMError(
            "GROQ_API_KEY is not set. Create a free key at https://console.groq.com/keys "
            "and set it as an environment variable before starting the server."
        )
    return key


def generate_json(prompt: str, *, temperature: float = 0.2, max_tokens: Optional[int] = None) -> dict:
    """
    Sends `prompt` to the Groq model and returns a parsed dict.
    The prompt must instruct the model to reply with JSON only (Groq's JSON mode
    requires the word "JSON" to appear in the messages — every prompt here does).
    Models sometimes wrap JSON in prose or fences anyway, so parsing is defensive.

    `max_tokens` caps the reply length; each caller passes a cap sized to the
    JSON it expects. Note: for reasoning models the cap can include thinking tokens,
    which is another reason reasoning is turned off for Qwen3 above.
    """
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if REASONING_EFFORT:
        payload["reasoning_effort"] = REASONING_EFFORT

    headers = {"Authorization": f"Bearer {_api_key()}", "Content-Type": "application/json"}
    url = f"{GROQ_BASE_URL}/chat/completions"

    started = time.perf_counter()
    response = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = _session.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.ConnectionError as exc:
            raise LocalLLMError(f"Could not reach Groq at {GROQ_BASE_URL}. Check your internet connection.") from exc
        except requests.exceptions.Timeout as exc:
            raise LocalLLMError("Groq request timed out.") from exc

        if response.status_code == 400 and "reasoning" in response.text.lower() and "reasoning_effort" in payload:
            # This model doesn't accept our reasoning setting — drop it and retry immediately.
            payload.pop("reasoning_effort", None)
            continue

        if response.status_code in (429, 500, 502, 503) and attempt < MAX_RETRIES:
            time.sleep(_retry_delay(response, attempt))
            continue
        break

    if response.status_code >= 400:
        raise LocalLLMError(_explain_http_error(response))

    body = response.json()
    if _TIMING:
        _log_breakdown(body, time.perf_counter() - started, max_tokens)
    try:
        raw_text = body["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise LocalLLMError(f"Unexpected response from Groq: {str(body)[:200]}") from exc
    return _parse_json_loosely(raw_text)


def _retry_delay(response: "requests.Response", attempt: int) -> float:
    try:
        wait = float(response.headers.get("retry-after", ""))
    except ValueError:
        wait = 2.0 * (attempt + 1)
    return min(max(wait, 1.0), MAX_BACKOFF_SECONDS)


def _explain_http_error(response: "requests.Response") -> str:
    try:
        detail = response.json().get("error", {}).get("message") or response.text
    except ValueError:
        detail = response.text
    detail = (detail or "")[:300]
    code = response.status_code
    if code == 401:
        return "Groq rejected the API key (401). Check GROQ_API_KEY."
    if code == 429:
        return (f"Groq rate limit reached (429) — free-tier requests/tokens per minute or per day. "
                f"Wait a bit and retry. Details: {detail}")
    if code in (400, 404) and "model" in detail.lower():
        return (f"Groq doesn't recognise model '{GROQ_MODEL}'. Pick a current ID from "
                f"https://console.groq.com/docs/models and set GROQ_MODEL. Details: {detail}")
    return f"Groq returned HTTP {code}: {detail}"


def _log_breakdown(body: dict, elapsed: float, max_tokens: Optional[int]) -> None:
    """One line per call: total time and token counts, so slow or capped calls are visible."""
    usage = body.get("usage") or {}
    prompt_n = usage.get("prompt_tokens") or 0
    gen_n = usage.get("completion_tokens") or 0
    flags = []
    choice = (body.get("choices") or [{}])[0]
    if choice.get("finish_reason") == "length" or (max_tokens and gen_n >= max_tokens):
        flags.append("HIT max_tokens CAP")
    print(f"[llm] total {elapsed:.2f}s | prompt {prompt_n} tok | generate {gen_n} tok"
          + (f"  <-- {', '.join(flags)}" if flags else ""), flush=True)


def _parse_json_loosely(text: str) -> dict:
    # Defensive: strip any <think>...</think> block if the model emitted one anyway.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fall back: grab the first {...} block in case the model added prose or fences.
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise LocalLLMError(f"Model did not return valid JSON: {text[:200]!r}")


if __name__ == "__main__":
    # python -m app.agents.local_llm  -> verifies key + model, lists available model IDs
    print(f"Model: {GROQ_MODEL}   reasoning_effort: {REASONING_EFFORT or '(not sent)'}")
    try:
        print("Reply:", generate_json('Reply with the JSON {"ok": true}', max_tokens=20))
    except LocalLLMError as err:
        print("FAILED:", err)
    try:
        r = _session.get(f"{GROQ_BASE_URL}/models", headers={"Authorization": f"Bearer {_api_key()}"}, timeout=15)
        ids = sorted(m["id"] for m in r.json().get("data", []))
        print("Available models:", ", ".join(ids))
    except Exception as err:  # noqa: BLE001
        print("Could not list models:", err)
