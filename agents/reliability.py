"""Retry with backoff, circuit breakers, idempotency keys, tool permissions.

Everything an agent needs to survive a flaky dependency lives here, so the
agents themselves stay short and the same rules apply to every dependency."""
import hashlib
import logging
import random
import threading
import time

from . import config

log = logging.getLogger("agents")


class RetriableError(Exception):
    """Transient: timeout, connection reset, HTTP 429/5xx. Worth retrying."""


class PermanentError(Exception):
    """Will not get better by retrying: bad key (401/403), bad request (400), bad output."""


class CircuitOpenError(Exception):
    """The breaker for this dependency is open: we do not even try the call."""


class CircuitBreaker:
    """closed -> (N consecutive failures) -> open -> (cooldown) -> half_open
    half_open lets ONE trial call through: success closes it, failure re-opens it."""

    def __init__(self, name):
        self.name = name
        self.failures = 0
        self.state = "closed"
        self.opened_at = 0.0

    def before_call(self):
        if self.state == "open":
            if time.time() - self.opened_at >= config.BREAKER_COOLDOWN_S:
                self.state = "half_open"
                log.info("breaker %s HALF_OPEN (trial call allowed)", self.name)
            else:
                raise CircuitOpenError(f"circuit breaker '{self.name}' is open")

    def record_success(self):
        if self.state != "closed":
            log.info("breaker %s CLOSED (trial call succeeded)", self.name)
        self.failures = 0
        self.state = "closed"

    def record_failure(self):
        self.failures += 1
        if self.state == "half_open" or self.failures >= config.BREAKER_MAX_FAILURES:
            self.state = "open"
            self.opened_at = time.time()
            log.warning("breaker %s OPEN after %d consecutive failures", self.name, self.failures)


BREAKERS = {"llm": CircuitBreaker("llm"), "guide": CircuitBreaker("guide")}


def reset_breakers():
    for name in BREAKERS:
        BREAKERS[name] = CircuitBreaker(name)


def call_with_retry(name, fn):
    """Run fn() under the breaker called `name`.
    Retriable errors: retry up to RETRY_MAX_ATTEMPTS with exponential backoff + full jitter.
    Permanent errors: raise immediately and do NOT count toward the breaker."""
    for attempt in range(1, config.RETRY_MAX_ATTEMPTS + 1):
        breaker = BREAKERS[name]
        breaker.before_call()  # may raise CircuitOpenError
        try:
            result = fn()
            breaker.record_success()
            return result
        except RetriableError as e:
            breaker.record_failure()
            if attempt == config.RETRY_MAX_ATTEMPTS:
                log.error("%s failed after %d attempts: %s", name, attempt, e)
                raise
            wait = random.uniform(0, config.BACKOFF_BASE_S * 2 ** (attempt - 1))
            log.warning("%s attempt %d/%d failed (%s); retrying in %.2fs",
                        name, attempt, config.RETRY_MAX_ATTEMPTS, e, wait)
            time.sleep(wait)


def run_with_timeout(fn, timeout_s):
    """Run fn() in a daemon thread; raise RetriableError if it takes too long."""
    box = {}

    def worker():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller below
            box["error"] = e

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise RetriableError(f"timeout after {timeout_s:g}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def idempotency_key(*parts):
    """Same inputs -> same key. Used to name the run folder, so a repeated request
    returns the saved result instead of generating (and writing) everything again."""
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


# --- Tool permissions (least privilege) -------------------------------------
ALLOWED_TOOLS = {
    "enhancer": {"guide_fetch", "llm"},
    "checker": {"llm", "image_read"},
    "orchestrator": {"generator", "file_write"},
}


def check_permission(agent, tool):
    """Raise PermissionError if `agent` is not allowed to use `tool`."""
    if tool not in ALLOWED_TOOLS.get(agent, set()):
        log.error("DENIED: agent '%s' tried to use tool '%s'", agent, tool)
        raise PermissionError(f"agent '{agent}' is not allowed to use tool '{tool}'")
