"""Agent 2: the Checker. It does two checks, both before anything reaches the 3D step.
It never looks at what an image depicts, so it cannot say which image best matches the prompt.

Check 1, check_prompt_meaning(): does Agent 1's rewritten prompt still mean what the user asked?
    (a) cheap keyword check, (b) one LLM call. If either says no, or the LLM is unavailable,
    we FAIL CLOSED: use the user's original prompt.
Check 2, check_images(): technical checks on every candidate image (size, blank, object size,
    cut off at the edge). It marks each image PASS or FAIL. It does not rank the passing images:
    the user chooses among them.

Tools : llm, image_read.   Denied: guide_fetch, generator, file_write.
Context: stateless; each call sees only the two prompts or one image.
Confidence: approved=False (and a reason) is the LOW signal; status 'no_valid_image' means
            none of the candidates passed."""
import logging
import re
from dataclasses import asdict, dataclass

from . import config, llm
from .reliability import CircuitOpenError, PermanentError, RetriableError, check_permission

log = logging.getLogger("agents")

FILLER = set("a an the of to in on for and or with my me please make create generate model "
             "3d print printable image picture photo small big".split())

SYSTEM = (
    "You are a strict checker. You get an ORIGINAL request and a REWRITTEN image prompt. "
    "Decide whether the rewritten prompt still describes the same single object as the original, "
    "adding only detail (shape, color, material, view, lighting) and no different object, "
    "subject or unrelated instruction. Reply with JSON only: "
    "{\"same_meaning\": true|false, \"reason\": \"...\"}."
)


@dataclass
class PromptCheckResult:
    approved: bool
    final_prompt: str
    reason: str
    check_unavailable: bool = False   # True = the LLM check could not run

    def to_dict(self):
        return asdict(self)


def _stem(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def subject_words(prompt):
    return {_stem(w) for w in re.findall(r"[^\W_]+", prompt.lower()) if w not in FILLER}


def keyword_overlap(original, enhanced):
    want = subject_words(original)
    if not want:
        return 1.0
    return len(want & subject_words(enhanced)) / len(want)


def check_prompt_meaning(handoff, mode):
    """handoff is an EnhancerHandoff. Returns a PromptCheckResult."""
    original, enhanced = handoff.original_prompt, handoff.enhanced_prompt
    if handoff.used_fallback:
        return PromptCheckResult(True, original, "Agent 1 already fell back to the original prompt")
    if not config.PROMPT_CHECK_ENABLED:
        return PromptCheckResult(True, enhanced, "prompt check disabled (injection test)")

    overlap = keyword_overlap(original, enhanced)
    if overlap < 0.6:
        log.warning("Agent 2 REJECTED prompt: only %.0f%% of the subject words survive", overlap * 100)
        return PromptCheckResult(False, original, f"subject drift: keyword overlap {overlap:.0%}")

    check_permission("checker", "llm")
    try:
        reply = llm.complete("checker", SYSTEM, f"ORIGINAL: {original}\nREWRITTEN: {enhanced}", mode)
        data = llm.parse_json(reply)
    except (RetriableError, PermanentError, CircuitOpenError) as e:
        log.warning("Agent 2 LLM check unavailable (%s); failing closed", e)
        return PromptCheckResult(False, original, f"prompt meaning check unavailable: {type(e).__name__}", True)

    if data.get("same_meaning") is not True:
        log.warning("Agent 2 REJECTED prompt: %s", data.get("reason"))
        return PromptCheckResult(False, original,
                                 f"LLM check: {str(data.get('reason', 'meaning changed'))[:160]}")
    return PromptCheckResult(True, enhanced, "same meaning")


# --- check 2: image checks ---------------------------------------------------
def check_image(path):
    """Returns {ok, reasons}. Uses only Pillow + numpy, so it runs on any CPU."""
    check_permission("checker", "image_read")
    import numpy as np
    from PIL import Image

    reasons = []
    try:
        with Image.open(path) as im:
            im.load()
            w, h = im.size
            rgb = np.asarray(im.convert("RGB").resize((256, 256)), dtype=float)
    except Exception as e:  # noqa: BLE001 - any unreadable file is a failed candidate
        return {"ok": False, "reasons": [f"unreadable image: {e}"]}

    if min(w, h) < config.MIN_SIDE or max(w, h) > config.MAX_SIDE:
        reasons.append(f"size {w}x{h} outside {config.MIN_SIDE}-{config.MAX_SIDE}px")
    if rgb.std() < config.BLANK_STD:
        return {"ok": False, "reasons": reasons + ["blank image"]}

    edge = np.concatenate([rgb[:4].reshape(-1, 3), rgb[-4:].reshape(-1, 3),
                           rgb[:, :4].reshape(-1, 3), rgb[:, -4:].reshape(-1, 3)])
    bg = np.median(edge, axis=0)
    mask = np.abs(rgb - bg).max(axis=2) > 30           # True where pixel differs from background
    frac = float(mask.mean())
    border = float(np.concatenate([mask[:4].ravel(), mask[-4:].ravel(),
                                   mask[:, :4].ravel(), mask[:, -4:].ravel()]).mean())
    if frac < config.MIN_OBJECT_FRACTION:
        reasons.append(f"object too small or missing ({frac:.0%} of frame)")
    if frac > config.MAX_OBJECT_FRACTION:
        reasons.append(f"object fills the frame ({frac:.0%})")
    if border > config.MAX_BORDER_OBJECT:
        reasons.append(f"object touches the image edge ({border:.0%} of border): cut off")
    return {"ok": not reasons, "reasons": reasons}


def check_images(candidates):
    """candidates: list of {"path", "seed"}. Returns a report list: each item is the candidate
    plus {ok, reasons}. Agent 2 does NOT rank the passing images or say which looks best."""
    report = []
    for c in candidates:
        r = check_image(c["path"])
        report.append({**c, **r})
        log.info("Agent 2 image %s seed=%s ok=%s %s", c["path"], c.get("seed"), r["ok"], r["reasons"])
    return report
