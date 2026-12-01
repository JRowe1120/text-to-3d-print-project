"""Orchestrator: validates input, runs Agent 1 -> Agent 2 -> generator -> Agent 2,
and writes one result.json per request.

Flow:  input check -> Agent 1 (rewrite) -> Agent 2 (does the rewrite still mean the same thing?)
       -> generator (4 candidates) -> Agent 2 (technical checks on each image) -> result
       The USER then chooses one of the images that passed. Agent 2 does not rank them.

status values:
  ok                a normal run: nothing needed a fallback
  ok_with_fallback  a result was produced, but something failed along the way and a safe
                    fallback was used (for example the original prompt instead of the rewrite)
  rejected_input    the prompt was refused before any work started
  no_valid_image    all 4 images failed Agent 2's checks
  error             the image generator crashed"""
import json
import logging
import time
from pathlib import Path

from . import A1_prompt_enhancer, A2_checker, config, generator, retrieval
from .reliability import check_permission, idempotency_key

log = logging.getLogger("agents")


def validate_input(prompt):
    """Returns an error string, or None if the prompt is acceptable."""
    if not isinstance(prompt, str) or not prompt.strip():
        return "prompt is empty"
    if len(prompt) > config.MAX_PROMPT_CHARS:
        return f"prompt is longer than {config.MAX_PROMPT_CHARS} characters"
    if retrieval.INJECTION_RE.search(prompt):
        return "prompt contains instruction-like text"
    return None


def run(prompt, mode="sample", seed=0, count=config.NUM_CANDIDATES, out_root=None, use_cache=True):
    out_root = Path(out_root or config.OUTPUT_ROOT)
    err = validate_input(prompt)
    if err:
        log.warning("input rejected: %s", err)
        return {"status": "rejected_input", "reason": err, "prompt": prompt}

    # Idempotency: same request -> same run folder -> return the saved result, write nothing new.
    # A random seed (-1) means "give me something new", so it is deliberately not idempotent.
    run_id = idempotency_key(prompt, mode, seed, count, config.LLM_MODEL, time.time() if seed < 0 else "")
    run_dir = out_root / run_id
    result_file = run_dir / "result.json"
    if use_cache and result_file.exists():
        log.info("idempotent hit: returning saved result %s", run_id)
        return {**json.loads(result_file.read_text()), "cached": True}

    # Agent 1
    handoff = A1_prompt_enhancer.enhance(prompt, mode)
    # Agent 2, check 1: does the rewrite still mean the same thing? (before spending GPU time)
    verdict = A2_checker.check_prompt_meaning(handoff, mode)
    final_prompt = verdict.final_prompt

    # Generator tool
    try:
        candidates = generator.generate_candidates(final_prompt, seed, count, mode, run_dir)
    except Exception as e:  # noqa: BLE001 - e.g. no GPU, CUDA out of memory, missing weights
        log.error("generator failed: %s: %s", type(e).__name__, e)
        return {"status": "error", "reason": f"image generator failed: {type(e).__name__}: {e}",
                "prompt": prompt, "final_prompt": final_prompt}
    # Agent 2, check 2: technical checks on every image (pass or fail; no ranking)
    report = A2_checker.check_images(candidates)
    passed = [r["path"] for r in report if r["ok"]]

    fallback_used = (handoff.used_fallback or not verdict.approved or handoff.used_saved_notes
                or verdict.check_unavailable)
    result = {
        "run_id": run_id, "mode": mode, "prompt": prompt,
        "status": "no_valid_image" if not passed else ("ok_with_fallback" if fallback_used else "ok"),
        "final_prompt": final_prompt,
        "enhancer": handoff.to_dict(),
        "prompt_check": verdict.to_dict(),
        "images": report,
        "passed_images": passed,
        "cached": False,
    }
    check_permission("orchestrator", "file_write")
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=2))
    log.info("run %s finished: status=%s final_prompt=%r", run_id, result["status"], final_prompt)
    return result
