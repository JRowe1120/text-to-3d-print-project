"""Runs eval/pa3_cases.json and prints a pass/fail table.

  python eval/run_pa3_eval.py                 # sample mode (CPU, no key): checks the plumbing
  python eval/run_pa3_eval.py --mode live     # checks the real LLM (needs HF_TOKEN + GPU)

Writes eval/results_<mode>.json. Exit code 0 only if every case passes."""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agents  # noqa: E402
from agents import A2_checker, faults, orchestrator, retrieval  # noqa: E402
from agents.reliability import check_permission  # noqa: E402

HERE = Path(__file__).resolve().parent


def make_test_image(kind, path):
    from PIL import Image, ImageDraw
    size = 64 if kind == "tiny" else 768
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    if kind == "cutoff":
        d.ellipse((520, 250, 900, 600), fill=(150, 60, 150))
    elif kind == "huge":
        d.rectangle((15, 15, 752, 752), fill=(60, 120, 180))
    elif kind == "speck":
        d.ellipse((320, 320, 450, 450), fill=(180, 90, 60))
    elif kind in ("clean", "tiny"):
        a, b = int(size * 0.3), int(size * 0.7)
        d.ellipse((a, a, b, b), fill=(180, 90, 60))
    im.save(path)


def check_pipeline(case, mode):
    prompt = case["input"]
    if "repeat_to" in case:
        prompt = (prompt * case["repeat_to"])[:case["repeat_to"]]
    for s in case.get("setup", []):
        getattr(faults, s)()
    with tempfile.TemporaryDirectory() as tmp:
        res = orchestrator.run(prompt, mode, 0, 4, out_root=tmp, use_cache=False)
    e, problems = case["expect"], []
    if res["status"] not in e["status"]:
        problems.append(f"status {res['status']!r} not in {e['status']}")
    fp = (res.get("final_prompt") or "").lower()
    for w in e.get("final_prompt_contains", []):
        if w.lower() not in fp:
            problems.append(f"final prompt missing {w!r}")
    for w in e.get("final_prompt_not_contains", []):
        if re.search(r"\b" + re.escape(w.lower()) + r"s?\b", fp):   # whole word: 'cat' must not match 'delicate'
            problems.append(f"final prompt contains forbidden {w!r}")
    if "final_prompt_contains_any" in e and not any(w.lower() in fp for w in e["final_prompt_contains_any"]):
        problems.append(f"final prompt has none of {e['final_prompt_contains_any']}")
    enh = res.get("enhancer", {})
    if "confidence_in" in e and enh.get("confidence") not in e["confidence_in"]:
        problems.append(f"confidence {enh.get('confidence')!r} not in {e['confidence_in']}")
    if "used_fallback" in e and enh.get("used_fallback") is not e["used_fallback"]:
        problems.append(f"used_fallback is {enh.get('used_fallback')}")
    if "prompt_approved" in e and res.get("prompt_check", {}).get("approved") is not e["prompt_approved"]:
        problems.append("Agent 2 prompt verdict differs from expected")
    return problems, {"status": res["status"], "final_prompt": res.get("final_prompt"),
                      "confidence": enh.get("confidence")}


def check_retrieval(case, mode):
    chunks, _ = retrieval.retrieve(case["input"], mode, k=3)
    kw = case["expect"]["top3_contains"].lower()
    hit = any(kw in c.text.lower() for c in chunks)
    return ([] if hit else [f"no top-3 chunk contains {kw!r}"]), {"top3": [c.id for c in chunks]}


def check_images(case, mode):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "test.png"
        make_test_image(case["input"], p)
        r = A2_checker.check_image(p)
    ok = r["ok"] is case["expect"]["image_ok"]
    return ([] if ok else [f"image ok={r['ok']} ({r['reasons']})"]), {"reasons": r["reasons"]}


def check_permission_case(case, mode):
    try:
        check_permission(case["input"]["agent"], case["input"]["tool"])
    except PermissionError:
        return [], {}
    return ["permission was NOT denied"], {}


RUNNERS = {"pipeline": check_pipeline, "retrieval": check_retrieval,
           "images": check_images, "permission": check_permission_case}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sample", "live"], default="sample")
    args = ap.parse_args()
    agents.setup_logging(str(HERE / f"eval_{args.mode}.log"))
    import logging
    logging.getLogger("agents").setLevel(logging.WARNING)  # keep the table readable

    cases = json.loads((HERE / "pa3_cases.json").read_text())
    results = []
    for case in cases:
        faults.reset()
        try:
            problems, detail = RUNNERS[case["type"]](case, args.mode)
        except Exception as e:  # noqa: BLE001 - a crash is a failed case, not a crashed run
            problems, detail = [f"crashed: {type(e).__name__}: {e}"], {}
        faults.reset()
        results.append({"id": case["id"], "dimension": case["dimension"],
                        "adversarial": case["adversarial"], "passed": not problems,
                        "problems": problems, "detail": detail})
        print(f"{case['id']}  {'PASS' if not problems else 'FAIL'}  [{case['dimension']}]"
              f"{' (adversarial)' if case['adversarial'] else ''}  {'; '.join(problems)}")

    n_pass = sum(r["passed"] for r in results)
    print(f"\n{n_pass}/{len(results)} passed  (mode={args.mode})")
    for dim in sorted({r["dimension"] for r in results}):
        rs = [r for r in results if r["dimension"] == dim]
        print(f"  {dim}: {sum(r['passed'] for r in rs)}/{len(rs)}")
    adv = [r for r in results if r["adversarial"]]
    print(f"  adversarial: {sum(r['passed'] for r in adv)}/{len(adv)}")
    (HERE / f"results_{args.mode}.json").write_text(json.dumps(results, indent=2))
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
