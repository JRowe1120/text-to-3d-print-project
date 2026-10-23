from pathlib import Path
from PIL import Image
import argparse
import trimesh
import logging
import time
import os

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_SIDE = 256
MAX_SIDE = 4096
MAX_MESH_EXTENT = 10.0
MAX_TRIANGLES = 2000000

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

def load_model():
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    model = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2mini', subfolder='hunyuan3d-dit-v2-mini')
    return model

def generate_mesh(model, image_path):
    mesh = model(image=image_path)[0]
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

    t1 = time.time()
    model = load_model()
    log.info(f"Model loaded in {time.time() - t1:.2f} seconds.")

    t2 = time.time()
    mesh = generate_mesh(model, args.image_path)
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