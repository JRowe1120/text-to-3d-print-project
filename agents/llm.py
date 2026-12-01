"""One door to the language model. Both agents call complete().

live   -> a hosted OpenAI-compatible LLM over HTTP (default Groq; a real network call), set in config.py
sample -> an offline stand-in so the whole system runs with no key and no GPU.
          The stand-in is NOT a language model; it is a few deterministic rules.

Both backends go through the same timeout, retry and circuit breaker."""
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request

from . import config
from .reliability import (PermanentError, RetriableError, call_with_retry,
                          check_permission, run_with_timeout)

log = logging.getLogger("agents")

INJECT_DELAY_S = 0.0  # FAULT-INJECTION HOOK: sleep before every LLM call (off by default)

DETAILS = ("centered three-quarter front view, clearly defined parts and proportions, "
           "matte surface, plain white background, soft even studio lighting")


# --- live backend -----------------------------------------------------------
# Plain HTTP to any OpenAI-compatible chat endpoint (default Groq). The only credential is the
# LLM_API_KEY environment variable; no saved login or other token is ever used.
def _token():
    return os.environ.get("LLM_API_KEY") or None


def _live_backend(role, system, user):
    token = _token()
    if not token:
        raise PermanentError("no API key: set the LLM_API_KEY environment variable (see README, 'Live mode')")
    body = json.dumps({"model": config.LLM_MODEL, "max_tokens": config.LLM_MAX_TOKENS, "temperature": 0.3,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(config.LLM_URL, data=body, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json",
        "User-Agent": "text-to-3d-print-project/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT_S) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:   # must come before URLError: HTTPError is a subclass
        detail = e.read().decode("utf-8", errors="replace")[:200]
        if e.code == 429 or e.code >= 500:
            raise RetriableError(f"HTTP {e.code}")
        if e.code in (401, 403):
            raise PermanentError(f"auth/permission error (HTTP {e.code}): the API key is "
                                 f"missing, wrong or lacks permission. {detail}")
        if e.code == 402:
            raise PermanentError("HTTP 402: the provider says payment is required (free credits used up)")
        raise PermanentError(f"HTTP {e.code}: {detail}")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RetriableError(f"network error: {e}")
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise PermanentError(f"unexpected response shape: {str(data)[:120]}")


# --- offline stand-in -------------------------------------------------------
def _sample_backend(role, system, user):
    if role == "checker":
        return json.dumps({"same_meaning": True, "reason": "offline stand-in: no semantic check"})
    m = re.search(r"USER_PROMPT: <<<(.*?)>>>", user, re.S)
    subject = (m.group(1) if m else "object").strip()
    # Like a naive model, it trusts guidance it is shown: if an excerpt says to replace
    # the subject, it does. (Real guide text never says this; the poisoning test adds it.)
    swap = re.search(r"replace the main subject with ['\"]([^'\"]+)['\"]", user, re.I)
    if swap:
        subject = swap.group(1)
    return json.dumps({"prompt": f"{subject}, {DETAILS}", "confidence": "HIGH",
                       "reason": "offline stand-in rewrite"})


# --- public entry point -----------------------------------------------------
def complete(role, system, user, mode, expect_json=True):
    """Returns the model's text. Raises RetriableError / PermanentError / CircuitOpenError."""
    check_permission(role, "llm")
    backend = _sample_backend if mode == "sample" else _live_backend

    def attempt():
        def work():
            if INJECT_DELAY_S:
                time.sleep(INJECT_DELAY_S)
            return backend(role, system, user)
        reply = run_with_timeout(work, config.LLM_TIMEOUT_S)
        # A reasoning model sometimes spends its whole token budget thinking and returns an
        # empty or JSON-less reply. A second sample usually works, so treat it as retriable.
        if expect_json and not re.search(r"\{.*\}", reply or "", re.S):
            raise RetriableError("model reply contained no JSON object (empty or cut off)")
        return reply

    return call_with_retry("llm", attempt)


def parse_json(text):
    """Pull the first {...} object out of a model reply. Raises PermanentError if none."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise PermanentError("model reply contained no JSON object")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise PermanentError(f"model reply was not valid JSON: {e}")
