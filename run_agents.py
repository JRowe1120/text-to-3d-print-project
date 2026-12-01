"""Command-line entry point.

  python run_agents.py "a ceramic coffee mug"                 # sample mode: CPU, no key
  python run_agents.py "minecraft creeper" --mode live        # needs HF_TOKEN + GPU
  python run_agents.py "a mug" --fetch-guide                  # sample mode + real HTTP download of the guide
  python run_agents.py --mode live --ping                     # test the LLM connection only
"""
import argparse
import json

import agents
from agents import config, llm, orchestrator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="")
    ap.add_argument("--mode", choices=["sample", "live"], default="sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-prompt-check", action="store_true", help="turn Agent 2's prompt meaning check off (injection test)")
    ap.add_argument("--no-cache", action="store_true", help="ignore a saved result for the same request")
    ap.add_argument("--fetch-guide", action="store_true", help="sample mode, but really download the guide from stability.ai")
    ap.add_argument("--ping", action="store_true", help="only test the LLM call")
    a = ap.parse_args()

    agents.setup_logging()
    if a.fetch_guide:
        config.FETCH_GUIDE = True
    if a.no_prompt_check:
        config.PROMPT_CHECK_ENABLED = False
    if a.ping:
        print("LLM replied:", llm.complete("enhancer", "Reply with the word OK.", "ping", a.mode, expect_json=False))
        return
    res = orchestrator.run(a.prompt, a.mode, a.seed, config.NUM_CANDIDATES, use_cache=not a.no_cache)
    print(json.dumps({k: res.get(k) for k in
                      ("status", "prompt", "final_prompt", "passed_images", "reason", "cached")}, indent=2))
    if res.get("passed_images"):
        print("Images that passed Agent 2's checks (look at them and choose one yourself):")
        for p in res["passed_images"]:
            print("  ", p)
    if "enhancer" in res:
        print("Agent 1 confidence:", res["enhancer"]["confidence"], "|", res["enhancer"]["reason"])
        print("Agent 2 prompt meaning check (approved?):", res["prompt_check"]["approved"],
              "|", res["prompt_check"]["reason"])


if __name__ == "__main__":
    main()
