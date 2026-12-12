"""Agentic text-to-3D app. Agent 1 improves the prompt; Agent 2 checks the rewrite and then runs
technical checks on all 4 images (not blank, not cut off, sensible size). Agent 2 does NOT judge
whether an image looks like your prompt. YOU choose an image (a failed one needs a deliberate click, with a warning), and only then
does it go to the 3D model.

Run on a GPU node:
    T2I_USE_T5=1 srun --nodelist=frutiger --gres=gpu:1 --time=02:00:00 python -u agent_app.py
Then open the forwarded port (Ports tab in VS Code).

AGENT_MODE=sample runs the agents offline with placeholder images and no GPU (3D step disabled).
"""
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr

import agents
from agents import config, generator, orchestrator

PORT = 7860
MODE = os.environ.get("AGENT_MODE", "live")          # "live" or "sample"
OUTPUT_DIR = Path(tempfile.mkdtemp(prefix="agent3d_"))
agents.setup_logging("agent_app.log")

MODEL = T2I = None
if MODE == "live":
    import pipeline
    import text2image
    print("Loading 3D model (once)...", flush=True)
    MODEL = pipeline.load_model()
    print("Loading text-to-image model (once)...", flush=True)
    T2I = text2image.load_text_to_image()
    generator._PIPE = T2I        # the generator reuses this model: no second copy in GPU memory
    print("Models loaded.", flush=True)

GPU_LOCK = threading.Lock()   # the GPU handles one job at a time


def slug(prompt, max_words=4):
    words = re.findall(r"[a-z0-9]+", prompt.lower())[:max_words]
    return "_".join(words) or "model"


def clean_name(name, max_len=40):
    """Make an uploaded file's name safe to use in an output file name."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:max_len] or "upload"


def run_agents(prompt, seed):
    """Step 1 (wrapper): same as _run_agents, and clears the upload name so path 1 keeps its prompt-based name."""
    return (*_run_agents(prompt, seed), "")


def _run_agents(prompt, seed):
    """Step 1. Returns (gallery items, image info for the click handler, chosen image, agent report, status)."""
    with GPU_LOCK:
        res = orchestrator.run(prompt or "", MODE, int(seed if seed is not None else -1), config.NUM_CANDIDATES,
                               out_root=OUTPUT_DIR, use_cache=False)
    if res["status"] in ("rejected_input", "error"):
        return [], [], None, "", f"{res['status']}: {res['reason']}"

    e, v = res["enhancer"], res["prompt_check"]
    report = (
        f"You asked for : {res['prompt']}\n"
        f"Agent 1 wrote : {e['enhanced_prompt']}\n"
        f"  confidence {e['confidence']}"
        f"{' (fell back to your prompt)' if e['used_fallback'] else ''}"
        f"{', guide download failed (saved notes used)' if e['used_saved_notes'] else ''}\n"
        f"Agent 2 prompt check: {'same meaning, approved' if v['approved'] else 'REJECTED, using your original prompt'} ({v['reason']})\n"
        f"Sent to image model: {res['final_prompt']}"
    )
    items, info = [], []
    for img in res["images"]:
        caption = "PASSED" if img["ok"] else "FAILED: " + "; ".join(img["reasons"])
        items.append((img["path"], caption))
        info.append({"path": img["path"], "ok": img["ok"], "reasons": img["reasons"]})
    passed = res["passed_images"]
    if not passed:
        return items, info, None, report, "All 4 images failed Agent 2's checks. Change the prompt or seed, or click an image anyway if you think it is fine."
    pre = passed[0] if len(passed) == 1 else None      # only one option -> nothing to choose between
    how = ("Only one image passed, so it is selected." if pre else
           f"{len(passed)} of 4 images passed. Agent 2 does not judge which looks best: "
           "click the one that matches your idea.")
    return items, info, pre, report, f"Run status: {res['status']}. {how} Then press 'Make 3D model'."


def choose(info, evt: gr.SelectData):
    """Click an image to choose it. An image that failed Agent 2's checks can still be chosen (the user may
    judge it fine), with a warning. The last value clears the upload name, so path 1 keeps naming the STL
    after the prompt."""
    img = info[evt.index]
    if not img["ok"]:
        return img["path"], ("WARNING: this image failed Agent 2's checks (" + "; ".join(img["reasons"]) +
                             "). You chose it anyway. Press 'Make 3D model' if you think it is fine, "
                             "or click a different image."), ""
    return img["path"], "Image chosen. Press 'Make 3D model' when you are happy with it.", ""


def make_3d(image_path, prompt, upload_name):
    """Step 2: same image-to-3D steps as app.py.
    The files are named after the uploaded image (path 2) or after the prompt (path 1)."""
    if MODE != "live":
        return None, None, "3D generation needs live mode on a GPU node (sample mode stops at the image)."
    if image_path is None:
        return None, None, "Choose an image first (click one of the images above)."
    start = time.time()
    try:
        pipeline.validate_image(image_path)
        image = pipeline.prepare_image(image_path)
    except Exception as e:
        return None, None, f"Rejected: {e}"
    base = clean_name(upload_name) if upload_name else slug(prompt or "")
    stem = f"{base}_{int(start)}"
    cutout_path = OUTPUT_DIR / f"{stem}_cutout.png"
    image.save(cutout_path)
    try:
        with GPU_LOCK:
            mesh = pipeline.generate_mesh(MODEL, image)
        mesh = pipeline.check_mesh(mesh)
    except Exception as e:
        return str(cutout_path), None, f"Mesh failed: {type(e).__name__}: {e}"
    stl_path = OUTPUT_DIR / f"{stem}.stl"
    mesh.export(str(stl_path))
    return str(cutout_path), str(stl_path), (
        f"Done in {time.time() - start:.1f} s. {len(mesh.faces):,} faces, "
        f"extents {[round(float(x), 2) for x in mesh.extents]}, watertight: {mesh.is_watertight}.")


def use_upload(path):
    """Upload tab: use your own picture instead of generating one. No agents are involved."""
    if not path:
        return None, "Upload an image first.", ""
    return (path, "Uploaded image chosen. Press 'Make 3D model' (the 3D step checks the image itself).",
            clean_name(Path(path).stem))


with gr.Blocks(title="Agentic text to 3D") as demo:
    gr.Markdown("# Text to 3D print\nDescribe an object and let the agents help, or upload your own picture. "
                "Either way, you choose the image before the 3D model is made.")
    info_state = gr.State([])
    upload_name = gr.State("")   # empty = path 1 (name the STL after the prompt); set = path 2 (name it after the upload)
    with gr.Tabs():
        with gr.Tab("Describe it (agents)"):
            gr.Markdown("Agent 1 improves your prompt. Agent 2 checks the new prompt and checks all 4 images are "
                        "usable (not blank, not cut off). Agent 2 cannot tell whether an image looks like your idea, "
                        "so you pick one.")
            with gr.Row():
                with gr.Column():
                    prompt = gr.Textbox(label="Describe the object", lines=2, placeholder="a small ceramic coffee mug")
                    seed = gr.Number(label="Seed (-1 = random)", value=-1, precision=0)
                    go_btn = gr.Button("1. Run the agents", variant="primary")
                    report = gr.Textbox(label="What the agents did", lines=7, interactive=False)
                with gr.Column():
                    gallery = gr.Gallery(label="The 4 images (click one to choose it)", columns=2,
                                         allow_preview=False)
        with gr.Tab("Upload an image"):
            upload = gr.Image(label="Your image (a single object on a plain background works best)",
                              type="filepath", sources=["upload"])
            use_btn = gr.Button("1. Use this image", variant="primary")
    status = gr.Textbox(label="Status", interactive=False)
    with gr.Row():
        with gr.Column():
            chosen = gr.Image(label="Chosen image (this one is turned into 3D)", type="filepath", interactive=False)
            td_btn = gr.Button("2. Make 3D model", variant="primary")
        with gr.Column():
            cutout = gr.Image(label="Cutout the model sees", type="filepath", interactive=False)
            stl = gr.File(label="Download STL")
    go_btn.click(run_agents, [prompt, seed], [gallery, info_state, chosen, report, status, upload_name])
    gallery.select(choose, info_state, [chosen, status, upload_name])
    use_btn.click(use_upload, upload, [chosen, status, upload_name])
    td_btn.click(make_3d, [chosen, prompt, upload_name], [cutout, stl, status])

if __name__ == "__main__":
    demo.queue(max_size=4)
    demo.launch(server_name="0.0.0.0", server_port=PORT)
