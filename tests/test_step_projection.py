import numpy as np
import pytest

import step_projection as sp


def cube(size=100.0):
    """Closed cube mesh centred on its local origin."""
    h = size / 2
    v = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], float)
    # index = 4*ix + 2*iy + iz
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    t = []
    for a, b, c, d in f:
        t += [(a, b, c), (a, c, d)]
    return v, np.array(t)


def test_orthographic_square_size_and_centre():
    v, t = cube(100)
    r = sp.project_mesh(v, t, 0, 0, 500, 0, 0, 0, imgPx=1.0, Nx=201, Ny=201, focal_length=None, orthographic=True)
    assert r.bbox == (50, 50, 150, 150)
    assert r.mask.sum() == 101 * 101
    assert np.allclose(r.depth[r.mask], 450)          # front face at z = 500 - 50


def test_orthographic_translation_and_pixel_size():
    v, t = cube(100)
    r = sp.project_mesh(v, t, 40, -20, 500, 0, 0, 0, imgPx=2.0, Nx=201, Ny=201, focal_length=None, orthographic=True)
    # half-width 50 mm / 2 mm per px = 25 px, centre shifted by (20, -10) px
    assert r.bbox == (100 + 20 - 25, 100 - 10 - 25, 100 + 20 + 25, 100 - 10 + 25)


def test_rotation_about_local_z_gives_diamond():
    v, t = cube(100)
    r = sp.project_mesh(v, t, 0, 0, 500, 0, 0, 45, imgPx=1.0, Nx=301, Ny=301, focal_length=None, orthographic=True)
    half_diag = 50 * np.sqrt(2)
    assert r.bbox == (150 - int(half_diag), 150 - int(half_diag), 150 + int(half_diag), 150 + int(half_diag))
    assert not r.mask[150 - 60, 150 - 60]             # corner region of the old square is empty
    assert r.mask[150, 150 - 65]


def test_rotation_order_is_intrinsic_xyz():
    R = sp.rotation_matrix(90, 0, 90)
    # Rotate 90 about x, then 90 about the new z: local x maps to camera +z
    assert np.allclose(R @ [1, 0, 0], [0, 0, 1], atol=1e-12)


def test_perspective_scale():
    v, t = cube(100)
    f, px, Z = 10.0, 0.01, 1050.0
    r = sp.project_mesh(v, t, 0, 0, Z, 0, 0, 0, imgPx=px, Nx=401, Ny=401, focal_length=f)
    # front face at Z = 1000 -> 50 mm * 10 / (1000 * 0.01) = 50 px half width
    assert r.bbox == (150, 150, 250, 250)
    assert np.allclose(r.depth[r.mask], 1000)


def test_perspective_depth_is_correct_on_slanted_face():
    v, t = cube(100)
    r = sp.project_mesh(v, t, 0, 0, 1000, 0, 60, 0, imgPx=0.01, Nx=401, Ny=401, focal_length=10.0)
    # Ray through each visible pixel must hit a point that lies on the cube surface.
    rows, cols = np.nonzero(r.mask)
    d = r.depth[rows, cols]
    X = (cols - 200) * 0.01 * d / 10.0
    Y = (rows - 200) * 0.01 * d / 10.0
    p = np.stack([X, Y, d - 1000], axis=1) @ sp.rotation_matrix(0, 60, 0)   # back to local frame
    assert np.allclose(np.abs(p).max(axis=1), 50, atol=0.5)


def test_occlusion_nearer_object_wins():
    v, t = cube(100)
    v2 = np.vstack([v, v * 0.2 + [0, 0, -100]])        # small cube in front
    t2 = np.vstack([t, t + len(v)])
    r = sp.project_mesh(v2, t2, 0, 0, 500, 0, 0, 0, imgPx=1.0, Nx=201, Ny=201, focal_length=None, orthographic=True)
    assert np.isclose(r.depth[100, 100], 390)


def test_object_behind_perspective_camera_is_invisible():
    v, t = cube(100)
    r = sp.project_mesh(v, t, 0, 0, -500, 0, 0, 0, imgPx=0.01, Nx=101, Ny=101, focal_length=10.0)
    assert r.bbox is None and r.image.max() == 0


def test_camera_inside_object_is_clipped_not_crashing():
    v, t = cube(100)
    r = sp.project_mesh(v, t, 0, 0, 0, 0, 0, 0, imgPx=0.01, Nx=101, Ny=101, focal_length=10.0)
    # the camera sits inside the cube and sees the far face (Z = 50) filling the view
    assert r.mask.all()
    assert np.allclose(r.depth, 50)


def test_project_step_uses_loaded_mesh(monkeypatch):
    monkeypatch.setattr(sp, "load_step_mesh", lambda *a, **k: cube(100))
    # perspective by default: front face at Z = 1000, 50 * 10 / (1000 * 0.01) = 50 px
    r = sp.project_step("part.step", 0, 0, 1050, 0, 0, 0, 0.01, 201, 201, 10.0)
    assert r.bbox == (50, 50, 150, 150)
    assert np.allclose(r.depth[r.mask], 1000)
    assert r.image.shape == (201, 201) and r.image.dtype == np.uint8


def test_bad_pixel_size():
    v, t = cube()
    with pytest.raises(ValueError):
        sp.project_mesh(v, t, 0, 0, 500, 0, 0, 0, imgPx=0, Nx=10, Ny=10, focal_length=10.0)


def test_project_step_orthographic_option(monkeypatch):
    monkeypatch.setattr(sp, "load_step_mesh", lambda *a, **k: cube(100))
    r = sp.project_step("part.step", 0, 0, 500, 0, 0, 0, 1.0, 201, 201, None, orthographic=True)
    assert r.bbox == (50, 50, 150, 150)


def test_perspective_requires_focal_length():
    v, t = cube()
    for f in (None, 0, -5):
        with pytest.raises(ValueError):
            sp.project_mesh(v, t, 0, 0, 500, 0, 0, 0, 0.01, 10, 10, f)


def test_ocp_lookup_handles_both_binding_styles():
    import types
    old_style = types.SimpleNamespace(Face_s=lambda s: ("old", s))   # class with static method
    new_style = types.ModuleType("TopoDS")                           # namespace bound as submodule
    new_style.Face = lambda s: ("new", s)
    assert sp._ocp(old_style, "Face")(1) == ("old", 1)
    assert sp._ocp(new_style, "Face")(1) == ("new", 1)
    with pytest.raises(AttributeError):
        sp._ocp(new_style, "Edge")
