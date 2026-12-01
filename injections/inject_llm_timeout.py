"""Injection 2 (TRANSIENT INFRASTRUCTURE): the LLM endpoint becomes slow.

What it changes: llm.INJECT_DELAY_S = 3 (every LLM call sleeps 3 s) while the call timeout
is 1 s, so every call times out. Backoff, cooldown shortened so the demo is quick.

Expected: Call 1 retries 3 times, the breaker opens, Agent 1 returns LOW + original prompt.
          Call 2 fails fast (breaker open, no waiting).
          Call 3, after the delay is removed and the cooldown passes, recovers (half-open -> closed).

  python injections/inject_llm_timeout.py                # sample mode
  python injections/inject_llm_timeout.py --mode live    # real LLM (report this one)
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agents  # noqa: E402
from agents import config, faults, llm, orchestrator, reliability  # noqa: E402

PROMPT = "a ceramic coffee mug"


def call(label, mode):
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        res = orchestrator.run(PROMPT, mode, 0, 4, out_root=tmp, use_cache=False)
    took = time.time() - t0
    enh = res["enhancer"]
    print(f"  -> {label}: status={res['status']} confidence={enh['confidence']} "
          f"used_fallback={enh['used_fallback']} breaker={reliability.BREAKERS['llm'].state} took={took:.1f}s")
    print(f"     reason: {enh['reason']}")
    return {"label": label, "status": res["status"], "confidence": enh["confidence"],
            "used_fallback": enh["used_fallback"], "breaker": reliability.BREAKERS["llm"].state,
            "seconds": round(took, 1), "reason": enh["reason"], "final_prompt": res["final_prompt"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sample", "live"], default="sample")
    a = ap.parse_args()
    agents.setup_logging(str(Path(__file__).parent / "results" / f"llm_timeout_{a.mode}.log"))
    faults.reset()
    faults.slow_llm(delay_s=3.0, timeout_s=1.0, backoff_s=0.2, cooldown_s=300.0)
    normal_timeout = faults._DEFAULTS["LLM_TIMEOUT_S"]

    out = []
    print("\n[1] LLM slow, breaker closed")
    out.append(call("call 1 (slow)", a.mode))
    print("\n[2] LLM still slow, breaker should be open: expect a fast failure")
    out.append(call("call 2 (breaker open)", a.mode))
    print("\n[3] Delay removed, wait for the cooldown, then call again")
    llm.INJECT_DELAY_S = 0.0
    config.LLM_TIMEOUT_S = normal_timeout   # the real LLM needs more than the 1 s used to force timeouts
    config.BREAKER_COOLDOWN_S = 3.0         # was 300 s so call 2 could not recover by accident
    time.sleep(config.BREAKER_COOLDOWN_S + 0.5)
    out.append(call("call 3 (recovered)", a.mode))

    faults.reset()
    p = Path(__file__).parent / "results" / f"llm_timeout_{a.mode}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
