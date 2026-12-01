"""Custom meaning checks for the image-to-3D pipeline. Each takes (case, result)
and returns (ok, message). result["json"] is what eval_system.py printed.

What I know about this system that a generic check would not:
  - Hunyuan3D-2mini normalizes every real object to about 2 units across. In my
    runs of 004, 1310 and 1738 the longest side was 1.99 to 2.00 (the numbers are
    unitless). The blank-image mesh was only 0.36 across.
  - Real meshes in my runs had 470,000 to 1,060,000 faces. The blank-image mesh
    had 6,036.
  - A watertight mesh that is thinner than a sheet of paper is not a printable object
    of the thing in the photo, even though it passes every check in check_mesh.
"""

MIN_SIDE_RATIO = 0.15      # shortest side / longest side
SCALE_RANGE = (1.8, 2.2)   # expected longest side, in model units


def _mesh(result):
    js = result["json"] or {}
    return js.get("status"), js.get("extents")


def not_a_sliver(case, result):
    """Property check: the mesh must not be a flat sliver. Only judged when a mesh exists."""
    status, ext = _mesh(result)
    if status != "ok" or not ext:
        return True, "no mesh to judge (status=%r)" % status
    ratio = min(ext) / max(ext)
    return ratio >= MIN_SIDE_RATIO, "shortest/longest side = %.3f, need >= %.2f" % (ratio, MIN_SIDE_RATIO)


def normalized_scale(case, result):
    """Property check: this model always returns real objects about 2 units across."""
    status, ext = _mesh(result)
    if status != "ok" or not ext:
        return True, "no mesh to judge (status=%r)" % status
    longest = max(ext)
    return SCALE_RANGE[0] <= longest <= SCALE_RANGE[1], "longest side = %.3f, expected %.1f to %.1f" % (
        longest, SCALE_RANGE[0], SCALE_RANGE[1])


def no_mesh_when_rejected(case, result):
    """Status honesty: a rejected input must not also report a mesh."""
    js = result["json"] or {}
    if js.get("status") == "rejected":
        return js.get("faces") is None, "rejected with faces=%r" % js.get("faces")
    return True, "not rejected"


ROUND_MIN_RATIO = 0.7      # shortest side / longest side for a sphere


def roughly_round(case, result):
    """Reference-style check: the input is a sphere, so the mesh must be roughly round.
    This asks whether the mesh resembles the object, which none of the pipeline's own
    checks do. A mesh can be watertight, the right scale and not a sliver and still not
    be a ball."""
    status, ext = _mesh(result)
    if status != "ok" or not ext:
        return False, "no mesh to judge (status=%r)" % status
    ratio = min(ext) / max(ext)
    return ratio >= ROUND_MIN_RATIO, "shortest/longest side = %.3f, a sphere needs >= %.2f" % (ratio, ROUND_MIN_RATIO)


def enough_faces(case, result):
    """Property check: a real mesh from this model has at least 50,000 faces.
    Only judged when a mesh exists; a crash or rejection has no mesh to judge."""
    js = result["json"] or {}
    if js.get("status") != "ok" or js.get("faces") is None:
        return True, "no mesh to judge (status=%r)" % js.get("status")
    return js["faces"] >= 50000, "faces=%d, need >= 50000" % js["faces"]
