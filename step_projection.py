"""Project a 3D object from a STEP file onto a camera image plane.

Conventions
-----------
Camera frame (OpenCV style): the camera sits at the origin, +x points right,
+y points down and +z points forward along the optical axis. The object's
position (x, y, z) and the pixel size ``imgPx`` must use the same length unit
as the STEP model, which is usually millimetres.

Object pose: the object is first rotated about its own (local) axes, by rx
about x, then ry about the new y, then rz about the newest z (intrinsic
X-Y'-Z''). Its origin is then placed at (x, y, z) in the camera frame:

    p_cam = Rx(rx) @ Ry(ry) @ Rz(rz) @ p_local + [x, y, z]

Image: ``Nx`` columns by ``Ny`` rows. Pixel (u, v) = (column, row) has its
centre at integer coordinates. The optical axis crosses the image centre
((Nx - 1) / 2, (Ny - 1) / 2).

Projection model:
  * perspective pinhole (default): u = cx + f * X / (Z * imgPx) and
    v = cy + f * Y / (Z * imgPx), with f = ``focal_length``. Here imgPx is the
    sensor pixel pitch and f the lens focal length, both in model units.
  * orthographic (``orthographic=True``): u = cx + X / imgPx and
    v = cy + Y / imgPx. Each pixel covers imgPx x imgPx of the scene and
    focal_length is ignored.

Reading STEP files needs the OpenCascade bindings, ``pip install cadquery-ocp``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass
class Projection:
    image: np.ndarray   # (Ny, Nx) uint8, shaded render, background 0
    depth: np.ndarray   # (Ny, Nx) float64, camera-frame Z of the visible surface, inf on background
    mask: np.ndarray    # (Ny, Nx) bool, True where the object is visible
    bbox: tuple[int, int, int, int] | None  # (u_min, v_min, u_max, v_max) of the mask, None if not visible


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def project_step(step_file, x, y, z, rx, ry, rz, imgPx, Nx, Ny, focal_length, *,
                 orthographic=False, degrees=True, near=None,
                 linear_deflection=None, angular_deflection=0.5) -> Projection:
    """Render the object in ``step_file`` onto an Nx x Ny image.

    Parameters
    ----------
    step_file : str or path
        STEP (.step / .stp) file.
    x, y, z : float
        Position of the object's origin in the camera frame, in model units.
    rx, ry, rz : float
        Rotations about the object's local x, y, z axes (intrinsic X-Y'-Z'').
    imgPx : float
        Pixel size in the image plane (sensor pixel pitch), in model units.
    Nx, Ny : int
        Image width and height in pixels.
    focal_length : float
        Focal length of the pinhole camera, in model units.
    orthographic : bool
        Use an orthographic projection instead of perspective. focal_length
        is then ignored and may be None.
    degrees : bool
        Angles are in degrees (default) or radians.
    near : float, optional
        Near clipping distance for the perspective camera (default 1e-3 * f).
        Geometry closer than this, or behind the camera, is clipped away.
        Ignored for an orthographic projection.
    linear_deflection, angular_deflection : float
        Tessellation accuracy. The default linear deflection is 0.1% of the
        model's bounding-box diagonal. The angular deflection is in radians.
    """
    vertices, triangles = load_step_mesh(str(step_file), linear_deflection, angular_deflection)
    return project_mesh(vertices, triangles, x, y, z, rx, ry, rz, imgPx, Nx, Ny, focal_length,
                        orthographic=orthographic, degrees=degrees, near=near)


# --------------------------------------------------------------------------- #
# STEP loading and tessellation
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=16)
def load_step_mesh(step_file: str, linear_deflection=None, angular_deflection=0.5):
    """Read a STEP file and tessellate it into triangles.

    Returns ``(vertices, triangles)``: a float64 (V, 3) array in the model's
    local frame and an int64 (T, 3) array of vertex indices. The result is
    cached, so calling this every frame for the same file costs nothing.
    """
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    if reader.ReadFile(step_file) != IFSelect_RetDone:
        raise IOError(f"Could not read STEP file: {step_file}")
    reader.TransferRoots()
    shape = reader.OneShape()

    if linear_deflection is None:
        box = Bnd_Box()
        _ocp(BRepBndLib, "Add")(shape, box)
        if box.IsVoid():
            raise ValueError(f"STEP file contains no geometry: {step_file}")
        # CornerMin/CornerMax instead of Get(): newer OCCT returns a Limits
        # struct from Get() that the Python bindings cannot convert.
        pmin, pmax = box.CornerMin(), box.CornerMax()
        diag = pmin.Distance(pmax)
        linear_deflection = max(diag * 1e-3, 1e-6)

    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)

    to_face = _ocp(TopoDS, "Face")
    triangulation = _ocp(BRep_Tool, "Triangulation")

    verts, tris, offset = [], [], 0
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = to_face(explorer.Current())
        loc = TopLoc_Location()
        poly = triangulation(face, loc)
        if poly is not None:
            trsf = loc.Transformation()
            for i in range(1, poly.NbNodes() + 1):
                p = poly.Node(i).Transformed(trsf)
                verts.append((p.X(), p.Y(), p.Z()))
            reverse = face.Orientation() == TopAbs_REVERSED
            for i in range(1, poly.NbTriangles() + 1):
                t = poly.Triangle(i)
                a, b, c = t.Value(1), t.Value(2), t.Value(3)
                if reverse:
                    b, c = c, b
                tris.append((a + offset - 1, b + offset - 1, c + offset - 1))
            offset += poly.NbNodes()
        explorer.Next()

    if not tris:
        raise ValueError(f"No surface geometry found in STEP file: {step_file}")
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def _ocp(owner, name):
    """Look up an OCP static function under either of its binding names.

    OCP binds C++ static methods with an ``_s`` suffix (``TopoDS.Face_s``),
    but where OCCT turned a class into a namespace (``TopoDS`` in newer
    versions) it binds plain functions (``TopoDS.Face``).
    """
    fn = getattr(owner, name + "_s", None) or getattr(owner, name, None)
    if fn is None:
        raise AttributeError(f"{getattr(owner, '__name__', owner)} has neither {name}_s nor {name}")
    return fn


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def rotation_matrix(rx, ry, rz, degrees=True):
    """Intrinsic rotation about the local x, then y', then z'' axes."""
    if degrees:
        rx, ry, rz = np.radians([rx, ry, rz])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def project_mesh(vertices, triangles, x, y, z, rx, ry, rz, imgPx, Nx, Ny, focal_length, *,
                 orthographic=False, degrees=True, near=None) -> Projection:
    """Like project_step, but takes an already tessellated mesh."""
    if imgPx <= 0:
        raise ValueError("imgPx must be positive")
    perspective = not orthographic
    if perspective and (focal_length is None or focal_length <= 0):
        raise ValueError("focal_length must be positive")
    Nx, Ny = int(Nx), int(Ny)

    R = rotation_matrix(rx, ry, rz, degrees)
    cam = np.asarray(vertices, float) @ R.T + np.array([x, y, z], float)
    tri = cam[np.asarray(triangles)]                    # (T, 3, 3) camera-frame triangles

    if perspective:
        tri = _clip_near(tri, near if near is not None else 1e-3 * focal_length)

    # Lambertian shading, light shining along the optical axis (so flat faces
    # shade uniformly). abs() makes it independent of triangle winding, so
    # open shells shade correctly too.
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n_len = np.linalg.norm(n, axis=1)
    shade = 0.25 + 0.75 * np.abs(n[:, 2]) / np.where(n_len > 0, n_len, 1.0)

    cx, cy = (Nx - 1) / 2.0, (Ny - 1) / 2.0
    Z = tri[..., 2]
    scale = (focal_length / (Z * imgPx)) if perspective else (1.0 / imgPx)
    uv = np.empty(tri.shape[:2] + (2,))
    uv[..., 0] = cx + tri[..., 0] * scale
    uv[..., 1] = cy + tri[..., 1] * scale

    image, depth = _rasterize(uv, Z, shade, Nx, Ny, perspective)
    mask = np.isfinite(depth)
    bbox = None
    if mask.any():
        rows, cols = np.nonzero(mask)
        bbox = (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max()))
    return Projection(image=image, depth=depth, mask=mask, bbox=bbox)


def _clip_near(tri, near):
    """Clip camera-frame triangles (T, 3, 3) against the plane Z = near."""
    inside = tri[..., 2] >= near
    count = inside.sum(axis=1)
    keep = [tri[count == 3]]

    def lerp(a, b):  # point on segment a->b where Z == near
        t = (near - a[:, 2]) / (b[:, 2] - a[:, 2])
        return a + t[:, None] * (b - a)

    def rolled(sel, first):  # rotate vertex order so index `first` comes first (keeps winding)
        idx = (np.arange(3)[None, :] + first[:, None]) % 3
        return np.take_along_axis(tri[sel], idx[:, :, None], axis=1)

    # One vertex in front: keep a smaller triangle.
    sel = count == 1
    if sel.any():
        t = rolled(sel, np.argmax(inside[sel], axis=1))
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        keep.append(np.stack([a, lerp(a, b), lerp(a, c)], axis=1))

    # Two vertices in front: the clipped quad becomes two triangles.
    sel = count == 2
    if sel.any():
        out = np.argmin(inside[sel], axis=1)
        t = rolled(sel, (out + 1) % 3)               # order: in, in, out
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        bc, ca = lerp(b, c), lerp(a, c)
        keep.append(np.stack([a, b, bc], axis=1))
        keep.append(np.stack([a, bc, ca], axis=1))

    return np.concatenate(keep, axis=0)


def _rasterize(uv, Z, shade, Nx, Ny, perspective):
    """Z-buffer rasterization of screen-space triangles.

    Perspective depth is interpolated as 1/Z, which is linear in screen space.
    """
    depth = np.full((Ny, Nx), np.inf)
    image = np.zeros((Ny, Nx), dtype=np.uint8)

    lo = np.ceil(uv.min(axis=1) - 1e-9).astype(np.int64)
    hi = np.floor(uv.max(axis=1) + 1e-9).astype(np.int64)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [Nx - 1, Ny - 1])
    visible = np.nonzero(np.all(lo <= hi, axis=1))[0]

    key = 1.0 / Z if perspective else Z
    gray = np.clip(np.round(shade * 255), 1, 255).astype(np.uint8)

    for i in visible:
        (x0, y0), (x1, y1), (x2, y2) = uv[i]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        u0, v0 = lo[i]
        u1, v1 = hi[i]
        px = np.arange(u0, u1 + 1, dtype=np.float64)[None, :]
        py = np.arange(v0, v1 + 1, dtype=np.float64)[:, None]
        w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area
        w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        k0, k1, k2 = key[i]
        d = w0 * k0 + w1 * k1 + w2 * k2
        if perspective:
            d = 1.0 / d
        zbuf = depth[v0:v1 + 1, u0:u1 + 1]
        closer = inside & (d < zbuf)
        zbuf[closer] = d[closer]
        image[v0:v1 + 1, u0:u1 + 1][closer] = gray[i]

    return image, depth


if __name__ == "__main__":
    import argparse

    from PIL import Image

    ap = argparse.ArgumentParser(description="Project a STEP model onto an image plane.")
    ap.add_argument("step_file")
    ap.add_argument("x", type=float)
    ap.add_argument("y", type=float)
    ap.add_argument("z", type=float)
    ap.add_argument("rx", type=float)
    ap.add_argument("ry", type=float)
    ap.add_argument("rz", type=float)
    ap.add_argument("imgPx", type=float)
    ap.add_argument("Nx", type=int)
    ap.add_argument("Ny", type=int)
    ap.add_argument("focal_length", type=float)
    ap.add_argument("--orthographic", action="store_true")
    ap.add_argument("-o", "--output", default="projection.png")
    a = ap.parse_args()

    res = project_step(a.step_file, a.x, a.y, a.z, a.rx, a.ry, a.rz, a.imgPx, a.Nx, a.Ny,
                       a.focal_length, orthographic=a.orthographic)
    Image.fromarray(res.image).save(a.output)
    print(f"saved {a.output}, object bbox (u_min, v_min, u_max, v_max) = {res.bbox}")
