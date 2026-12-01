"""Local web app: text or an uploaded image becomes a 3D mesh.

Run on a GPU node:
    srun --nodelist=zac --gres=gpu:1 --time=02:00:00 python -u app.py
Then open http://127.0.0.1:7860 in your browser (the SSH config forwards the port).
"""
import re
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr

import pipeline
import text2image

PORT = 7860
OUTPUT_DIR = Path(tempfile.mkdtemp(prefix="img23d_"))

print("Loading 3D model (once)...", flush=True)
MODEL = pipeline.load_model()
print("3D model loaded.", flush=True)

# The text-to-image model is optional: if it fails to load (for example the Hugging Face
# license was not accepted yet), the app still starts and the upload tab keeps working.
T2I = None
T2I_ERROR = None
try:
    print("Loading text-to-image model (once)...", flush=True)
    T2I = text2image.load_text_to_image()
    print("Text-to-image model loaded.", flush=True)
except Exception as e:
    T2I_ERROR = f"{type(e).__name__}: {e}"
    print(f"Text-to-image model failed to load: {T2I_ERROR}", flush=True)

# The GPU handles one job at a time.
GPU_LOCK = threading.Lock()

# Words skipped when turning a prompt into a file name.
FILLER_WORDS = {"a", "an", "the", "of", "with", "and", "in", "on", "small", "big", "large"}


def name_from_prompt(prompt, max_words=4, max_chars=40):
    """'a small ceramic coffee mug' -> 'ceramic_coffee_mug'."""
    words = re.findall(r"[a-z0-9]+", prompt.lower())
    words = [w for w in words if w not in FILLER_WORDS] or words
    name = "_".join(words[:max_words])[:max_chars].strip("_")
    return name or "model"


def unique_path(stem, suffix):
    """OUTPUT_DIR/stem+suffix, adding _2, _3, ... if that name is already taken."""
    path = OUTPUT_DIR / f"{stem}{suffix}"
    n = 2
    while path.exists():
        path = OUTPUT_DIR / f"{stem}_{n}{suffix}"
        n += 1
    return path


def make_images(prompt, seed, count):
    """Text tab, step 1. Returns (gallery items, list of paths, first path, status text)."""
    if T2I is None:
        return [], [], None, f"Text-to-image is not available: {T2I_ERROR}"
    if not prompt or not prompt.strip():
        return [], [], None, "Type a prompt first."
    start = time.time()
    try:
        with GPU_LOCK:
            results = text2image.generate_images(T2I, prompt, seed, count)
    except Exception as e:
        return [], [], None, f"Image generation failed: {type(e).__name__}: {e}"
    stem = name_from_prompt(prompt)
    paths, items = [], []
    for image, used_seed in results:
        path = unique_path(stem, ".png")
        image.save(path)
        paths.append(str(path))
        items.append((str(path), f"seed {used_seed}"))
    status = (
        f"Made {len(paths)} image(s) in {time.time() - start:.1f} s. "
        "Click the one you like (the first is selected by default), then click Make 3D model."
    )
    return items, paths, paths[0], status


def pick_image(paths, evt: gr.SelectData):
    """Gallery click: the clicked picture becomes the selected one."""
    if not paths or evt.index is None or evt.index >= len(paths):
        return gr.update()
    return paths[evt.index]


def run(image_path):
    """Image to 3D. Returns (cutout image or None, stl file path or None, status text)."""
    if image_path is None:
        return None, None, "Upload or generate an image first."

    start = time.time()
    try:
        pipeline.validate_image(image_path)
    except Exception as e:
        return None, None, f"Rejected: {e}"

    try:
        image = pipeline.prepare_image(image_path)
    except ValueError as e:
        return None, None, f"Rejected: {e}"
    except Exception as e:
        return None, None, f"Background removal failed: {type(e).__name__}: {e}"

    stem = Path(image_path).stem
    cutout_path = unique_path(f"{stem}_cutout", ".png")
    image.save(cutout_path)

    try:
        with GPU_LOCK:
            mesh = pipeline.generate_mesh(MODEL, image)
        mesh = pipeline.check_mesh(mesh)
    except Exception as e:
        # Show the cutout anyway so you can see what the model was given.
        return str(cutout_path), None, f"Mesh failed: {type(e).__name__}: {e}"

    stl_path = unique_path(stem, ".stl")
    mesh.export(str(stl_path))

    elapsed = time.time() - start
    status = (
        f"Done in {elapsed:.1f} s. {len(mesh.faces):,} faces, "
        f"extents {[round(float(x), 2) for x in mesh.extents]}, "
        f"watertight: {mesh.is_watertight}."
    )
    return str(cutout_path), str(stl_path), status


with gr.Blocks(title="Image to 3D") as demo:
    gr.Markdown("# Image to 3D print\nDescribe an object or upload a photo of one. "
                "The background is removed, then a mesh is generated.")

    with gr.Tab("Text to 3D"):
        paths_state = gr.State([])
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(label="Describe the object", lines=2,
                                    placeholder="a small ceramic coffee mug")
                with gr.Row():
                    seed = gr.Number(label="Seed (-1 = random)", value=-1, precision=0)
                    count = gr.Slider(1, 4, value=4, step=1, label="Number of images")
                img_btn = gr.Button("1. Generate images")
                gallery = gr.Gallery(label="Click the one you like", columns=4, height="auto",
                                     object_fit="contain", allow_preview=False, interactive=False)
                chosen = gr.Image(label="Selected image", type="filepath", interactive=False)
                t_btn = gr.Button("2. Make 3D model", variant="primary")
            with gr.Column():
                t_cutout = gr.Image(label="Cutout the model sees", type="filepath", interactive=False)
                t_stl = gr.File(label="Download STL")
                t_status = gr.Textbox(label="Status", interactive=False)
        img_btn.click(make_images, inputs=[prompt, seed, count],
                      outputs=[gallery, paths_state, chosen, t_status])
        gallery.select(pick_image, inputs=paths_state, outputs=chosen)
        t_btn.click(run, inputs=chosen, outputs=[t_cutout, t_stl, t_status])

    with gr.Tab("Upload image"):
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="filepath", label="Your image", sources=["upload"])
                btn = gr.Button("Generate 3D model", variant="primary")
            with gr.Column():
                cutout = gr.Image(label="Cutout the model sees", type="filepath", interactive=False)
                stl = gr.File(label="Download STL")
                status = gr.Textbox(label="Status", interactive=False)
        btn.click(run, inputs=inp, outputs=[cutout, stl, status])

if __name__ == "__main__":
    demo.queue(max_size=4)
    demo.launch(server_name="0.0.0.0", server_port=PORT)