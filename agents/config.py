"""All settings in one place. Modules read these at call time, so the
failure-injection scripts can change them without editing other files."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- LLM (Agent 1 rewrite + Agent 2 prompt meaning check) ---------------------
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")  # swap here
# Any OpenAI-compatible chat endpoint works. Default: Groq (free plan). Key: env var LLM_API_KEY.
LLM_URL = os.environ.get("LLM_URL", "https://api.groq.com/openai/v1/chat/completions")
LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "20"))
NUM_CANDIDATES = 4        # always 4 images, so Agent 2 always checks all four
LLM_MAX_TOKENS = 2048   # room for a reasoning model's hidden thinking plus the JSON answer

# --- Retrieval source (external HTTP knowledge source) ----------------------
# Tried in order; the first that answers is used. The cluster network gets a 404 from stability.ai,
# so the second entry (an Internet Archive snapshot of the same guide) is the one that usually works.
GUIDE_URLS = [
    "https://stability.ai/guides/stable-diffusion-3-5-prompt-guide",
    "https://web.archive.org/web/2025/https://stability.ai/learning-hub/stable-diffusion-3-5-prompt-guide",
    "https://aws.amazon.com/blogs/machine-learning/understanding-prompt-engineering-unlock-the-creative-potential-of-stability-ai-models-on-aws",
]
MIN_PARAGRAPH_WORDS = 10      # shorter lines are menus and buttons, not advice
MAX_FETCHED_CHARS = 12000     # cap on fetched text kept per request
GUIDE_TIMEOUT_S = float(os.environ.get("GUIDE_TIMEOUT_S", "10"))
FETCH_GUIDE = os.environ.get("FETCH_GUIDE", "0") == "1"   # sample mode: also do the real HTTP fetch
GUIDE_CACHE = ROOT / "data" / "guide_notes.md"   # fallback + supplement
CHUNK_WORDS = 90
CHUNK_OVERLAP = 15
TOP_K = 3
MIN_SCORE = 0.05          # below this a chunk counts as "not relevant"
MAX_CHUNK_CHARS = 600     # per-chunk cap after sanitising

# --- Input limits -----------------------------------------------------------
MAX_PROMPT_CHARS = 300

# --- Reliability ------------------------------------------------------------
RETRY_MAX_ATTEMPTS = 3
BACKOFF_BASE_S = 1.0      # waits are random(0, base * 2**(attempt-1))  ("full jitter")
BREAKER_MAX_FAILURES = 3
BREAKER_COOLDOWN_S = 30.0

# --- Agent 2 ----------------------------------------------------------------
PROMPT_CHECK_ENABLED = True      # the injection report turns this off to show the silent failure
MIN_SIDE = 256
MAX_SIDE = 4096
BLANK_STD = 5.0           # pixel standard deviation below this = blank image
MIN_OBJECT_FRACTION = 0.05
MAX_OBJECT_FRACTION = 0.85
MAX_BORDER_OBJECT = 0.02  # object pixels touching the image edge = cut off

# --- Output -----------------------------------------------------------------
OUTPUT_ROOT = ROOT / "runs"
