from pathlib import Path
from PIL import Image
import argparse
import numpy as np
import trimesh
import logging
import time
import os

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_SIDE = 256
MAX_SIDE = 4096
MAX_MESH_EXTENT = 10.0
MAX_TRIANGLES = 2000000
MIN_OBJECT_FRACTION = 0.01  # at least 1 percent of the pixels must be object
MIN_PIXEL_STD = 2.0         # below this, the image is one flat color (0 to 255 scale)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("pipeline")

def validate_image(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if Path(path).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Invalid image format: Only JPG and PNG are supported.")
    try:
        with Image.open(path) as img:
            width, height = img.size
            img.verify()
    except Exception as e:
        raise ValueError(f"Invalid image file: {e}")
    if width < MIN_SIDE or height < MIN_SIDE:
        raise ValueError(f"Image dimensions are too small: Minimum side length is {MIN_SIDE}px.")
    if width > MAX_SIDE or height > MAX_SIDE:
        raise ValueError(f"Image dimensions are too large: Maximum side length is {MAX_SIDE}px.")
    return width, height

_remover = None


def get_remover():
    """Create the background remover session once and reuse it (creating it loads a model)."""
    global _remover
    if _remover is None:
        from rembg import new_session
        _remover = new_session("u2net")
    return _remover


def prepare_image(path):
    """Background removal stage. Returns an RGBA PIL image with a transparent background.

    Runs the remover only if the image has no real transparency yet. Rejects images that
    are one flat color (the remover would invent an object in them) and rejects images
    where nothing is left afterwards. Both raise ValueError.
    """
    with Image.open(path) as img:
        rgba = img.convert("RGBA")

    low, _ = rgba.getchannel("A").getextrema()
    if low < 255:
        log.info("Image already has transparency, skipping background removal.")
        image = rgba
    else:
        rgb = rgba.convert("RGB")
        pixel_std = float(np.asarray(rgb, dtype=np.float32).std())
        log.info(f"Pixel standard deviation is {pixel_std:.2f}.")
        if pixel_std < MIN_PIXEL_STD:
            raise ValueError(
                f"Image is blank: all pixels are nearly the same color "
                f"(standard deviation {pixel_std:.2f}, minimum is {MIN_PIXEL_STD})."
            )
        log.info("Image has no transparency, removing background.")
        from rembg import remove
        image = remove(rgb, session=get_remover())

    alpha = np.asarray(image.getchannel("A"))
    fraction = float((alpha > 127).mean())
    log.info(f"Object covers {fraction:.1%} of the image.")
    if fraction < MIN_OBJECT_FRACTION:
        raise ValueError(
            f"No object found in the image after background removal "
            f"(object covers {fraction:.1%}, minimum is {MIN_OBJECT_FRACTION:.0%})."
        )
    return image


def load_model():
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    model = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2mini', subfolder='hunyuan3d-dit-v2-mini')
    return model

def generate_mesh(model, image):
    mesh = model(image=image)[0]
    return mesh

def check_mesh(mesh):
    log.info(f"Checking mesh: Vertices={len(mesh.vertices)}, Faces={len(mesh.faces)}, Extents={mesh.extents}")
    parts = mesh.split(only_watertight=False)
    log.info(f"Mesh split into {len(parts)} parts.")
    mesh = max(parts, key=lambda p: len(p.faces))
    log.info(f"Kept largest part: {len(mesh.faces)} faces.")
    if not mesh.is_watertight:
        log.warning("Generated mesh is not watertight, attempting to repair...")
        trimesh.repair.fill_holes(mesh)
        if not mesh.is_watertight:
            raise ValueError("Mesh is not watertight and could not be repaired.")
    if mesh.extents.max() > MAX_MESH_EXTENT:
        raise ValueError(f"Mesh is too large: Maximum extent is {MAX_MESH_EXTENT}.")
    if len(mesh.faces) > MAX_TRIANGLES:
        raise ValueError(f"Mesh has too many triangles: Maximum is {MAX_TRIANGLES}.")
    return mesh

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    args = parser.parse_args()

    t0 = time.time()
    width, height = validate_image(args.image_path)
    log.info(f"Image validation completed in {time.time() - t0:.2f} seconds.")
    file_size = os.path.getsize(args.image_path)
    log.info(f"Input: {Path(args.image_path).name}, Size: {file_size} bytes, Dimensions: {width}x{height}")

    log.info("image is valid")

    t_prep = time.time()
    image = prepare_image(args.image_path)
    cutout_name = Path(args.image_path).stem + "_cutout.png"
    image.save(cutout_name)
    log.info(f"Image preparation completed in {time.time() - t_prep:.2f} seconds. Cutout saved as {cutout_name}")

    t1 = time.time()
    model = load_model()
    log.info(f"Model loaded in {time.time() - t1:.2f} seconds.")

    t2 = time.time()
    mesh = generate_mesh(model, image)
    log.info(f"Mesh generated in {time.time() - t2:.2f} seconds.")

    t3 = time.time()
    mesh = check_mesh(mesh)
    log.info(f"Mesh validation and repair completed in {time.time() - t3:.2f} seconds.")

    t4 = time.time()
    output_name = Path(args.image_path).stem + ".stl"
    mesh.export(output_name)
    log.info(f"Mesh exported in {time.time() - t4:.2f} seconds.")

    log.info(f"Total processing time: {time.time() - t0:.2f} seconds.")
    log.info(f"Mesh generated and saved as {output_name}")
    log.info(f"Mesh details: Vertices={len(mesh.vertices)}, Faces={len(mesh.faces)}, Extents={mesh.extents}")
    log.info(f"Output file size: {os.path.getsize(output_name)} bytes")

    print(f"Mesh generated and saved as {output_name}")

if __name__ == "__main__":
    main()