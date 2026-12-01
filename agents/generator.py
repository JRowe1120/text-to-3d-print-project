"""Image generator tool (owned by the orchestrator, not by either agent).

live   -> Stable Diffusion 3.5 Medium via text2image.py (needs a GPU)
sample -> saved placeholder images, so graders without a GPU can run the full flow"""
import logging
import shutil
from pathlib import Path

from . import config
from .reliability import check_permission

log = logging.getLogger("agents")
_PIPE = None


def generate_candidates(prompt, seed, count, mode, out_dir):
    """Returns a list of {"path": str, "seed": int}."""
    check_permission("orchestrator", "generator")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    if mode == "sample":
        seed = max(seed, 0)
        for i in range(count):
            src = config.ROOT / "data" / "sample_images" / f"sample_{i % 4}.png"
            dst = out_dir / f"candidate_{i}.png"
            shutil.copy(src, dst)
            items.append({"path": str(dst), "seed": seed + i})
        return items

    global _PIPE
    import text2image  # lives in the project root on the cluster
    if _PIPE is None:
        _PIPE = text2image.load_text_to_image()
    for i, (img, used_seed) in enumerate(text2image.generate_images(_PIPE, prompt, seed, count)):
        dst = out_dir / f"candidate_{i}.png"
        img.save(dst)
        items.append({"path": str(dst), "seed": used_seed})
    return items
