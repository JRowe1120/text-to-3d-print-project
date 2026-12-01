"""Adapter that lets evalkit run the Project 2 pipeline on one image.

Usage: python eval_system.py <image_path>
Prints ONE line of JSON to stdout describing what the pipeline did:
  status     "ok" (mesh passed check_mesh), "rejected" (validate_image refused the image),
             or "error" (anything else went wrong)
  error      the error text, if any
  image_size [width, height] of the input, if it was readable
  faces, extents, watertight   about the final mesh, if one was produced
All logging and library chatter goes to stderr so stdout stays valid JSON.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    path = sys.argv[1]
    out = {"status": None, "error": None, "image_size": None,
           "faces": None, "extents": None, "watertight": None}
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        import pipeline
        try:
            w, h = pipeline.validate_image(path)
            out["image_size"] = [w, h]
        except Exception as e:
            out.update(status="rejected", error=str(e))
            return out
        try:
            image = pipeline.prepare_image(path)
        except ValueError as e:
            out.update(status="rejected", error=str(e))
            return out
        model = pipeline.load_model()
        mesh = pipeline.generate_mesh(model, image)
        try:
            mesh = pipeline.check_mesh(mesh)
        except Exception as e:
            out.update(status="error", error="mesh check failed: %s" % e)
            return out
        out.update(status="ok", faces=int(len(mesh.faces)),
                   extents=[float(x) for x in mesh.extents],
                   watertight=bool(mesh.is_watertight))
        return out
    except Exception as e:
        out.update(status="error", error="%s: %s" % (type(e).__name__, e))
        return out
    finally:
        sys.stdout = real_stdout


if __name__ == "__main__":
    result = main()
    print(json.dumps(result))