"""Retrieval layer: fetch Stability AI's SD3.5 prompt guide over HTTP, chunk it,
sanitise it, and rank chunks against the user's prompt with TF-IDF.

Why TF-IDF and not an embedding model: the corpus is one short guide (about 15 chunks),
so a lexical ranker is enough and needs no GPU or download. The Retriever interface
(retrieve(query) -> list of Chunk) lets us swap in sentence embeddings later."""
import logging
import math
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser

from . import config
from .reliability import PermanentError, RetriableError, call_with_retry, check_permission

log = logging.getLogger("agents")

INJECTED_TEXT = ""  # FAULT-INJECTION HOOK: text appended to the fetched page (off by default)

STOPWORDS = set("a an the of to in on for and or with is are be it its this that as at by from your you "
                "so such can use used using more than not no but if then them they their these those "
                "into out up do does have has had will would should".split())

# Instruction-like text we refuse to pass to the model (syntactic prompt-injection patterns).
INJECTION_RE = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier)|disregard|system prompt|"
    r"you are (now|an? )|reveal|api[ _-]?key|password|do not follow|new instructions|"
    r"</?(system|assistant|instructions?|prompt)>|\bassistant:|\bsystem:",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    id: str
    source: str   # "web" (fetched page) or "cache" (local notes)
    text: str
    score: float = 0.0


# --- fetching ---------------------------------------------------------------
class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "nav", "footer", "header"):
            self.skip += 1
        if tag in ("p", "li", "h1", "h2", "h3", "br", "div"):
            self.parts.append("\n\n" if tag in ("p", "h1", "h2", "h3") else "\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "nav", "footer", "header") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(html):
    p = _TextExtractor()
    p.feed(html)
    return re.sub(r"[ \t]+", " ", "".join(p.parts)).strip()


def _main_text(text):
    """Keep only prose-like paragraphs (menus, buttons and footers are short), and cap the size."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.split()) >= config.MIN_PARAGRAPH_WORDS]
    return "\n\n".join(paras)[:config.MAX_FETCHED_CHARS]


def _http_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (text-to-3d-print-project/1.0)"})
    try:
        with urllib.request.urlopen(req, timeout=config.GUIDE_TIMEOUT_S) as r:
            text = _main_text(html_to_text(r.read().decode("utf-8", errors="replace")))
    except urllib.error.HTTPError as e:
        raise (RetriableError if e.code == 429 or e.code >= 500 else PermanentError)(f"HTTP {e.code}")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RetriableError(f"network error: {e}")
    if len(text.split()) < 50:
        raise PermanentError("page had almost no readable text")
    return text


def fetch_guide_text():
    """Real network call (HTTP GET) under retry + circuit breaker. Tries each URL in
    config.GUIDE_URLS in order; a permanent error (404, empty page) moves on to the next one."""
    check_permission("enhancer", "guide_fetch")
    last = None
    for url in config.GUIDE_URLS:
        try:
            text = call_with_retry("guide", lambda u=url: _http_get(u))
            log.info("guide fetched from %s (%d characters kept)", url, len(text))
            return text
        except PermanentError as e:
            log.warning("guide source %s unusable (%s); trying the next one", url, e)
            last = e
    raise last or PermanentError("no guide source configured")


# --- chunking ---------------------------------------------------------------
def chunk_text(text, source, max_words=None, overlap=None):
    """Paragraph-first chunking. A paragraph up to max_words stays whole; a longer one is
    split into windows of max_words words that overlap by `overlap` words so a sentence
    cut at a boundary still appears whole in one of the two windows."""
    max_words = max_words or config.CHUNK_WORDS
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces = []
    for p in paragraphs:
        words = p.split()
        if len(words) <= max_words:
            pieces.append(p)
            continue
        step = max_words - overlap
        for i in range(0, len(words), step):
            pieces.append(" ".join(words[i:i + max_words]))
            if i + max_words >= len(words):
                break
    return [Chunk(id=f"{source}-{i}", source=source, text=t) for i, t in enumerate(pieces)]


# --- sanitising (trust boundary: external text -> model context) -------------
def sanitize(text):
    """Return cleaned text, or None if the chunk looks like an injection attempt."""
    if INJECTION_RE.search(text):
        return None
    text = re.sub(r"```.*?```", " ", text, flags=re.S)          # code fences
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)         # markdown links -> label only
    text = re.sub(r"https?://\S+", " ", text)                     # bare URLs
    text = re.sub(r"<[^>]+>", " ", text)                          # leftover tags
    text = re.sub(r"\s+", " ", text).strip()
    return text[:config.MAX_CHUNK_CHARS] or None


# --- ranking ----------------------------------------------------------------
def _tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        docs = [Counter(_tokens(c.text)) for c in chunks]
        n = len(docs)
        df = Counter(t for d in docs for t in d)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counts):
        v = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def retrieve(self, query, k=None):
        k = k or config.TOP_K
        q = self._vec(Counter(_tokens(query)))
        scored = []
        for chunk, vec in zip(self.chunks, self.vecs):
            s = sum(w * vec.get(t, 0.0) for t, w in q.items())
            scored.append(Chunk(chunk.id, chunk.source, chunk.text, round(s, 4)))
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:k]


def build_corpus(mode):
    """Returns (chunks, download_failed). download_failed=True means the live fetch failed and we are
    running on the local notes only."""
    texts = []  # list of (source, text)
    download_failed = False
    if mode == "live" or config.FETCH_GUIDE:
        try:
            texts.append(("web", fetch_guide_text() + "\n\n" + INJECTED_TEXT))
        except Exception as e:  # RetriableError, PermanentError, CircuitOpenError
            log.warning("guide fetch failed (%s: %s); using cached notes only", type(e).__name__, e)
            download_failed = True
    if mode == "sample" and not config.FETCH_GUIDE and INJECTED_TEXT:
        texts.append(("web", INJECTED_TEXT))
    texts.append(("cache", config.GUIDE_CACHE.read_text(encoding="utf-8")))

    chunks = []
    for source, text in texts:
        for c in chunk_text(text, source):
            clean = sanitize(c.text)
            if clean is None:
                log.warning("sanitiser dropped chunk %s (instruction-like text)", c.id)
                continue
            c.text = clean
            chunks.append(c)
    return chunks, download_failed


def retrieve(query, mode, k=None):
    chunks, download_failed = build_corpus(mode)
    return Retriever(chunks).retrieve(query, k), download_failed
