# Text-to-3D Print Project: agentic prompt pipeline (PA3)

A user types a short description ("minecraft creeper"). Two agents turn it into a good
source image for a 3D-printing pipeline:

1. **Agent 1, Prompt Enhancer** fetches Stability AI's Stable Diffusion 3.5 prompt guide over HTTP,
   retrieves the most relevant tips, and asks an LLM to rewrite the prompt with detail.
2. **Agent 2, Checker** does two checks. First it checks the rewritten prompt still means the same
   thing as the user's (if not, the user's original prompt is used). After the image model runs
   (always 4 images) it runs technical checks on each image: right size, not blank, object not
   too small or too large, not cut off at the edge. It marks each image PASS or FAIL. It does not
   look at what the image shows, so it cannot say which image best matches the prompt.

The user chooses one of the images. A failed image can still be chosen (the user may judge it fine), but the app shows a warning. That image goes on to the existing image-to-3D
pipeline (`pipeline.py`, `app.py`; Hunyuan3D, out of scope for this assignment).

```
user prompt -> input check -> Agent 1 (guide fetch + LLM) -> Agent 2 (prompt meaning check)
            -> image generator (4 images) -> Agent 2 (image checks: pass/fail) -> result.json
            -> user chooses an image (a failed one can be chosen too, with a warning)
```

## Quick start for the grader: sample mode (about 1 minute, CPU only, no key, no GPU)

Needs Python 3.10 or newer.

```
git clone <this repo>
cd text-to-3d-print-project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pillow numpy

python run_agents.py "a ceramic coffee mug"      # run the system once
python eval/run_pa3_eval.py                       # run the 23-case eval suite
python injections/inject_poisoned_chunk.py        # failure injection 1 (semantic)
python injections/inject_llm_timeout.py           # failure injection 2 (transient)
```

Sample mode is **offline**. The LLM is replaced by a few deterministic rules (not a real language
model) and the image generator returns four saved placeholder shapes (not Stable Diffusion output;
one is deliberately cut off so Agent 2 has something to reject). It proves the agents, handoffs,
retries, circuit breaker, permissions and checks work end to end. Judging the actual model
behavior needs live mode.

Expected output of `python eval/run_pa3_eval.py`: `23/23 passed (mode=sample)`.

## Live mode (real LLM call over the network, real Stable Diffusion)

Needs an API key for an OpenAI-compatible LLM endpoint (default: a free Groq key from
console.groq.com) and a GPU for the image step.

```
export LLM_API_KEY=gsk_xxx                       # your own key; never commit it (or copy .env.example to .env, fill it in, and load it)
python run_agents.py --mode live --ping          # tests only the LLM call
python run_agents.py "minecraft creeper" --mode live --fetch-guide
```

- **LLM settings:** `LLM_URL` and `LLM_MODEL` (environment variables or `agents/config.py`)
  default to Groq and `openai/gpt-oss-20b`. Any OpenAI-compatible endpoint works.
- **Web app:** `AGENT_MODE=live python agent_app.py` on a GPU node (sample mode: `AGENT_MODE=sample`).
  It shows all 4 images with each one's PASS/FAIL, and you choose the one to turn into 3D. A failed
  image can still be chosen (you may judge it fine); the app shows a warning. You can also upload your
  own image (JPG/JPEG/PNG, 256 to 4096 px per side). The STL is named after the prompt, or after the
  uploaded file's name.
- **Settings:** all environment variables are listed in `.env.example` (copy it to `.env`; `.env` is git-ignored).
- **LLM only, no GPU:** `--ping` and the first steps work without a GPU; the image step needs one.
- **Image generation** uses `text2image.py` (Stable Diffusion 3.5 Medium) and needs the GPU
  packages in `requirements-lock.txt` plus a Hugging Face login that accepted the SD 3.5 license.
- **Live guide fetch:** Agent 1 tries stability.ai (404 from some networks), then an Internet
  Archive copy of the same guide, then an AWS blog post. It always also uses `data/guide_notes.md`.
  If every download fails it uses only the saved notes and sets `used_saved_notes` in the result.

## What is in the repo

| Path | What it is |
|---|---|
| `agents/A1_prompt_enhancer.py` | Agent 1 |
| `agents/A2_checker.py` | Agent 2 (prompt meaning check + image pass/fail checks) |
| `agents/orchestrator.py` | Runs the flow, input checks, idempotent result files |
| `agents/retrieval.py` | HTTP fetch, chunking, sanitising, TF-IDF ranking |
| `agents/llm.py` | The single door to the LLM (timeout, retry, breaker) |
| `agents/reliability.py` | Retry/backoff, circuit breakers, idempotency key, tool permissions |
| `agents/faults.py` | Switches used to inject failures |
| `.env.example` | Names of the environment variables (no real values) |
| `eval/pa3_cases.json`, `eval/run_pa3_eval.py` | Eval suite (23 cases, 4 dimensions, 10 adversarial) |
| `injections/` | The two failure-injection scripts and their saved output (`results/`) |
| `docs/` | FMA table, architecture document, failure injection report, reflection |
| `data/guide_notes.md` | Local fallback copy of the guide notes |

## Output

Each request writes `runs/<id>/result.json` and the 4 images (`passed_images` lists the ones that
passed Agent 2's checks). `status` is one of:

- `ok`: normal run, nothing needed a fallback.
- `ok_with_fallback`: a result was produced, but something failed along the way and a safe fallback
  was used (for example the original prompt instead of the rewrite). Check `reason` fields in the file.
- `rejected_input`: the prompt was refused before any work started.
- `no_valid_image`: all 4 images failed Agent 2's checks.
- `error`: the image generator crashed.

The same request (same prompt, seed, mode, model) returns the saved result instead of
running again.
