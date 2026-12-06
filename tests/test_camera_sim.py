import numpy as np
import pytest

import camera_sim as cs
import step_projection as sp
from test_step_projection import cube


def box_mesh(sx, sy, sz):
    v, t = cube(1.0)
    return v * [sx, sy, sz], t


def gaussian_psf(sigma, half):
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def same_conv(img, k):
    """Reference 2D convolution with fftconvolve(mode='same') alignment."""
    kh, kw = k.shape
    H, W = img.shape
    shape = (H + kh - 1, W + kw - 1)
    full = np.fft.irfft2(np.fft.rfft2(img, shape) * np.fft.rfft2(k, shape), shape)
    return full[(kh - 1) // 2:(kh - 1) // 2 + H, (kw - 1) // 2:(kw - 1) // 2 + W]


def brute_force_frame(cam, pose_at, t_start):
    """What main.py did: full fine image per row, blur, bin, keep that row."""
    out = np.empty((cam.Ny, cam.Nx))
    for r, t in enumerate(cam.row_times(t_start)):
        R, tr = pose_at(t)
        fine = sp.render_posed(cam.vertices, cam.triangles, R, tr, cam.fine_pitch, cam.NX, cam.NY,
                               cam.focal_length).image.astype(float)
        out[r] = cam._bin(same_conv(fine, cam.psf))[r]
    return out


F, PITCH, NX, NY, D = 30.0, 0.012, 40, 30, 3


def make_cam(mesh, **kw):
    kw.setdefault("t_readout", 1 / 30)
    return cs.RollingShutterCamera(*mesh, NX, NY, PITCH, F, gaussian_psf(1.5, 5), D, **kw)


def moving(v_mm_s, start=(0.0, 0.0, 20000.0), rot=(0, 0, 0)):
    start, v = np.asarray(start, float), np.asarray(v_mm_s, float)
    return lambda t: cs.world_to_camera(start + v * t, rot, (0, 0, 0), (0, 0, 0))


def test_world_to_camera_matches_point_transform():
    obj_pos, obj_rot = (100, -50, 3000), (10, 20, 30)
    cam_pos, cam_rot = (5, 6, -7), (-3, 15, 40)
    R, t = cs.world_to_camera(obj_pos, obj_rot, cam_pos, cam_rot)
    p_local = np.array([12.0, -4.0, 9.0])
    p_world = sp.rotation_matrix(*obj_rot) @ p_local + obj_pos
    p_cam = sp.rotation_matrix(*cam_rot).T @ (p_world - cam_pos)
    assert np.allclose(R @ p_local + t, p_cam)


def test_render_matches_full_image_blur_and_bin():
    cam = make_cam(box_mesh(150, 100, 100))
    pose = moving((0, 0, 0))(0)
    fine = sp.render_posed(cam.vertices, cam.triangles, *pose, cam.fine_pitch, cam.NX, cam.NY,
                           F).image.astype(float)
    ref = cam._bin(same_conv(fine, cam.psf))
    assert np.allclose(cam.render(pose), ref, atol=1e-9)


@pytest.mark.parametrize("blur_per_row", [False, True])
@pytest.mark.parametrize("rows_per_step", [1, 4])
def test_static_scene_rolling_equals_global(blur_per_row, rows_per_step):
    cam = make_cam(box_mesh(150, 100, 100), blur_per_row=blur_per_row, rows_per_step=rows_per_step)
    pose_at = moving((0, 0, 0))
    assert np.allclose(cam.capture(pose_at), cam.render(pose_at(0)), atol=1e-9)


def test_blur_per_row_matches_brute_force_moving():
    cam = make_cam(box_mesh(150, 100, 100), blur_per_row=True)
    pose_at = moving((2000, 1000, -30000), start=(-100, 0, 20000))
    assert np.allclose(cam.capture(pose_at, 0.01), brute_force_frame(cam, pose_at, 0.01), atol=1e-9)


def test_fast_mode_error_below_one_row_time():
    # Blurring once per frame mixes in neighbouring rows from their own times.
    # The error should be smaller than shifting the exact frame by one row time.
    mesh = box_mesh(150, 100, 100)
    pose_at = moving((2000, 1000, -30000), start=(-100, 0, 20000))
    exact_cam = make_cam(mesh, blur_per_row=True)
    exact = exact_cam.capture(pose_at)
    shifted = exact_cam.capture(pose_at, exact_cam.t_row)
    fast = make_cam(mesh).capture(pose_at)
    assert np.abs(fast - exact).max() < 0.75 * np.abs(shifted - exact).max()
    assert np.sqrt(np.mean((fast - exact) ** 2)) < 0.5 * np.sqrt(np.mean((shifted - exact) ** 2))


def test_rolling_shutter_shear_matches_row_time():
    # thin vertical bar moving right in the camera frame
    v = 2000.0                                          # mm/s at 20 m: ~0.28 px per row
    cam = make_cam(box_mesh(30, 400, 10), t_readout=1 / 30)
    frame = cam.capture(moving((v, 0, 0)))
    cols = np.arange(NX)
    rows = np.arange(8, 22)                             # rows fully on the bar
    centroid = np.array([(frame[r] * cols).sum() / frame[r].sum() for r in rows])
    slope = np.polyfit(rows, centroid, 1)[0]            # pixels per row
    expected = v * cam.t_row * F / (20000.0 * PITCH)    # image motion during one row time
    assert slope == pytest.approx(expected, rel=0.05)


def test_global_shutter_has_no_shear():
    cam = make_cam(box_mesh(30, 400, 10), t_readout=0.0)
    assert cam.rows_per_step == NY
    frame = cam.capture(moving((20000, 0, 0)))
    cols = np.arange(NX)
    centroid = [(frame[r] * cols).sum() / frame[r].sum() for r in range(8, 22)]
    assert np.ptp(centroid) < 1e-9


def test_exposure_models():
    o, w = cs.box_exposure(0.004, 8)
    assert np.isclose(w.sum(), 1) and o.min() > 0 and o.max() < 0.004
    o, w = cs.bolometer_exposure(0.01, n=32, span=12)
    assert np.isclose(w.sum(), 1)
    assert np.isclose((o * w).sum(), 0.01, rtol=1e-3)   # mean delay of exp kernel = tau


def test_exposure_is_weighted_sum_of_instants():
    mesh = box_mesh(150, 100, 100)
    pose_at = moving((6000, 0, 0))
    o, w = np.array([0.0, 0.002]), np.array([0.3, 0.7])
    mixed = make_cam(mesh, exposure=(o, w)).capture(pose_at, 0.01)
    a = make_cam(mesh).capture(pose_at, 0.01)
    b = make_cam(mesh).capture(pose_at, 0.008)
    assert np.allclose(mixed, 0.3 * a + 0.7 * b, atol=1e-9)


def test_crop_psf():
    psf = np.zeros((64, 64))
    psf[20:41, 22:43] = gaussian_psf(2.0, 10)              # peak at (30, 32), off the array centre
    c = cs.crop_psf(psf, 0.99)
    assert c.shape[0] == c.shape[1] and c.shape[0] % 2 == 1
    assert np.unravel_index(np.argmax(c), c.shape) == (c.shape[0] // 2,) * 2
    assert c.sum() >= 0.99 * psf.sum() and c.shape[0] < 21


def test_fast_len():
    assert [cs._fast_len(n) for n in (1, 7, 97, 1000, 1025)] == [1, 8, 100, 1000, 1080]


def test_bad_oversample():
    with pytest.raises(ValueError):
        cs.RollingShutterCamera(*cube(), 10, 10, 0.012, 30, np.ones((1, 1)), 2.5, t_readout=0.03)
