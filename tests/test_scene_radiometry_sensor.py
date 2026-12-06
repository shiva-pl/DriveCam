import numpy as np
import pytest

import camera_sim as cs
import radiometry as rad
from scene import Scene, path
from sensor import BolometerSensor
from test_camera_sim import F, NX, NY, PITCH, D, box_mesh, gaussian_psf
from test_step_projection import cube

V = 27778.0   # 100 km/h in mm/s


# --------------------------------------------------------------------------- #
# Scene / trajectories
# --------------------------------------------------------------------------- #
def test_straight_path_along_z_is_identity_camera():
    s = Scene((0, 0, 60e3), (0, 0, lambda t: V * t))
    assert np.allclose(s.camera_rotation(0.3), np.eye(3))
    R, t = s.pose_at(0.5)
    assert np.allclose(R, np.eye(3)) and np.allclose(t, [0, 0, 60e3 - V * 0.5])


def test_camera_points_along_direction_of_travel():
    d = np.array([0.6, 0.0, 0.8])
    s = Scene((0, 0, 0), lambda t: d * V * t)
    R_c = s.camera_rotation(1.0)
    assert np.allclose(R_c[:, 2], d)                     # optical axis = tangent
    assert np.isclose(R_c[:, 0] @ [0, 1, 0], 0)          # camera x stays horizontal
    assert R_c[:, 1] @ [0, 1, 0] > 0.99                  # camera y points down
    assert np.allclose(R_c.T @ R_c, np.eye(3))
    # an object ahead on the path appears on the optical axis
    s2 = Scene(lambda t: d * (V * t + 20e3), lambda t: d * V * t)
    _, t = s2.pose_at(0.7)
    assert np.allclose(t, [0, 0, 20e3])


def test_curved_path_yaws_with_the_road():
    Rr = 200e3                                           # 200 m radius curve, turning right (+x)
    cam = path(lambda t: Rr * (1 - np.cos(V * t / Rr)), 0.0, lambda t: Rr * np.sin(V * t / Rr))
    s = Scene((0, 0, 0), cam)
    for t in (0.0, 1.0, 3.0):
        yaw = np.degrees(np.arctan2(s.camera_direction(t)[0], s.camera_direction(t)[2]))
        assert yaw == pytest.approx(np.degrees(V * t / Rr), abs=1e-4)


def test_mount_pitch_and_rest_direction():
    s = Scene((0, 0, 0), (0, 0, lambda t: V * t), mount_rot_deg=(-2, 0, 0))
    axis = s.camera_rotation(0)[:, 2]
    assert axis[1] == pytest.approx(np.sin(np.radians(2)))   # pitched 2 deg down (+y)
    parked = Scene((0, 0, 0), (1.0, 2.0, 3.0), rest_direction=(1, 0, 0))
    assert np.allclose(parked.camera_direction(0.0), [1, 0, 0])


def test_vertical_motion_has_undefined_roll():
    with pytest.raises(ValueError):
        Scene((0, 0, 0), (0, lambda t: V * t, 0)).camera_rotation(0)


def test_time_varying_object_rotation():
    s = Scene((0, 0, 1000), (0, 0, lambda t: V * t), object_rot_deg=lambda t: (0, 0, 90 * t))
    R, _ = s.pose_at(1.0)
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-6)


def test_scene_drives_the_camera():
    # Object at a fixed lateral offset; the camera approaches along z.
    # The object's image moves outward as it gets closer.
    cam = cs.RollingShutterCamera(*box_mesh(60, 60, 60), NX, NY, PITCH, F, gaussian_psf(1.5, 5), D,
                                  t_readout=0.0)
    s = Scene((60, 0, 20e3), (0, 0, lambda t: V * t))
    cols = np.arange(NX)
    def centroid(fr):
        return (fr.sum(axis=0) * cols).sum() / fr.sum()
    a, b = cam.capture(s, 0.0), cam.capture(s, 0.2)
    expected = lambda z: (NX - 1) / 2 + 60 * F / (z * PITCH)
    assert centroid(a) == pytest.approx(expected(20e3), abs=0.3)
    assert centroid(b) == pytest.approx(expected(20e3 - 0.2 * V), abs=0.3)


# --------------------------------------------------------------------------- #
# Radiometry
# --------------------------------------------------------------------------- #
def test_band_radiance_matches_stefan_boltzmann_over_wide_band():
    sigma = 5.670374419e-8
    assert rad.band_radiance(300, 1, 1000, n=200000) == pytest.approx(sigma * 300 ** 4 / np.pi, rel=1e-4)


def test_gray_body_and_inverse():
    Lb = rad.band_radiance(310, 8, 14)
    assert rad.gray_body_radiance(310, 1.0, 8, 14, T_surround=250) == pytest.approx(Lb)
    assert rad.gray_body_radiance(310, 0.0, 8, 14, T_surround=250) == pytest.approx(rad.band_radiance(250, 8, 14))
    assert rad.apparent_temperature(Lb, 8, 14) == pytest.approx(310, abs=1e-3)
    assert rad.band_average_radiance(310, 8, 14) == pytest.approx(Lb / 6)
    assert np.shape(rad.band_radiance(np.array([[280, 300], [310, 320]]), 8, 14)) == (2, 2)


# --------------------------------------------------------------------------- #
# Sensor
# --------------------------------------------------------------------------- #
def test_sensor_noise_statistics():
    s = BolometerSensor((200, 300), 8, 14, netd=0.05, fpn_offset=0.03, fpn_column=0.02,
                        fpn_gain=0.0, adc_bits=20, seed=0)
    L = np.full((200, 300), rad.band_radiance(300, 8, 14))
    a, b = s.noisy_radiance(L), s.noisy_radiance(L)
    # temporal noise: difference of two frames removes the fixed pattern
    assert np.std(a - b) / np.sqrt(2) / s.dLdT == pytest.approx(0.05, rel=0.03)
    # fixed pattern: the mean over many frames keeps it
    mean = np.mean([s.noisy_radiance(L) for _ in range(50)], axis=0)
    col = (mean - L).mean(axis=0) / s.dLdT
    assert np.std(col) == pytest.approx(0.02, rel=0.25)
    assert np.std((mean - L) / s.dLdT) == pytest.approx(np.hypot(0.03, 0.02), rel=0.1)


def test_gain_error_vanishes_at_reference_temperature():
    s = BolometerSensor((50, 50), 8, 14, netd=0, fpn_offset=0, fpn_column=0, fpn_gain=0.05, T_ref=300, seed=1)
    L_ref = np.full((50, 50), rad.band_radiance(300, 8, 14))
    L_hot = np.full((50, 50), rad.band_radiance(350, 8, 14))
    assert np.allclose(s.noisy_radiance(L_ref), L_ref)
    assert np.std(s.noisy_radiance(L_hot) - L_hot) > 0


def test_noise_free_sensor_round_trips_temperature():
    s = BolometerSensor((4, 5), 8, 14, netd=0, fpn_offset=0, fpn_column=0, fpn_gain=0, adc_bits=14, seed=2)
    T = np.linspace(260, 390, 20).reshape(4, 5)
    dn = s(rad.band_radiance(T, 8, 14))
    assert dn.dtype == np.uint16
    assert np.allclose(s.dn_to_temperature(dn), T, atol=1.0 / s.dn_per_kelvin)
    assert s(np.full((4, 5), 1e6)).max() == 2 ** 14 - 1      # saturates instead of wrapping


def test_frame_stack_shares_fixed_pattern():
    s = BolometerSensor((10, 12), 8, 14, netd=0, seed=3)
    L = np.full((3, 10, 12), rad.band_radiance(300, 8, 14))
    out = s.noisy_radiance(L)
    assert np.allclose(out[0], out[2]) and out.shape == (3, 10, 12)


# --------------------------------------------------------------------------- #
# Camera in radiance units
# --------------------------------------------------------------------------- #
def test_camera_radiance_mode():
    L_obj, L_bg = rad.band_radiance(310, 8, 14), rad.band_radiance(280, 8, 14)
    psf = gaussian_psf(1.5, 5)
    cam = cs.RollingShutterCamera(*box_mesh(150, 150, 100), NX, NY, PITCH, F, psf, D,
                                  t_readout=1 / 30, object_radiance=L_obj, background_radiance=L_bg)
    s = Scene((0, 0, 20e3), (0, 0, 0.0))
    fr = cam.capture(s)
    assert fr[NY // 2, NX // 2] == pytest.approx(L_obj)            # inside the object
    assert fr[0, 0] == pytest.approx(L_bg)                         # far from it
    assert L_bg < fr[NY // 2, :].min() + 1e-9 and fr.max() <= L_obj + 1e-9
    # the empty scene is flat background, also at the image edges
    empty = Scene((0, 0, -20e3), (0, 0, 0.0))
    assert np.allclose(cam.capture(empty), L_bg)


# --------------------------------------------------------------------------- #
# Atmosphere
# --------------------------------------------------------------------------- #
def test_atmosphere_limits():
    atm = rad.Atmosphere(0.2, 290.0, 8, 14)
    L = rad.band_radiance(310, 8, 14)
    assert atm.transmission(0) == 1.0
    assert atm.transmission(1e6) == pytest.approx(np.exp(-0.2))        # 1 km in mm
    assert atm.apparent(L, 0.0) == pytest.approx(L)
    assert atm.apparent(L, 1e12) == pytest.approx(atm.L_air)           # opaque: air only
    assert atm.apparent(atm.L_air, 5e5) == pytest.approx(atm.L_air)    # target at air temperature vanishes
    assert atm.path_radiance(5e5) == pytest.approx(atm.apparent(L, 5e5) - atm.transmission(5e5) * L)


def test_camera_applies_atmosphere_along_line_of_sight():
    L_obj, L_bg = rad.band_radiance(310, 8, 14), rad.band_radiance(280, 8, 14)
    atm = rad.Atmosphere(50.0, 290.0, 8, 14)                           # thick fog: tau ~ 0.37 at 20 m
    cam = cs.RollingShutterCamera(*box_mesh(150, 150, 100), NX, NY, PITCH, F, gaussian_psf(1.5, 5), D,
                                  t_readout=0.0, object_radiance=L_obj, background_radiance=L_bg,
                                  atmosphere=atm)
    fr = cam.capture(Scene((0, 0, 20e3), (0, 0, 0.0)))
    front = 20e3 - 50                                                  # front face range on axis
    assert fr[NY // 2, NX // 2] == pytest.approx(atm.apparent(L_obj, front), rel=1e-6)
    assert fr[0, 0] == pytest.approx(L_bg)                             # background is not attenuated


def test_ray_scale_is_slant_range_over_depth():
    cam = cs.RollingShutterCamera(*cube(), NX, NY, PITCH, F, gaussian_psf(1.5, 5), D, t_readout=0.0,
                                  object_radiance=1.0)
    s = cam._ray_scale(0, cam.NY)
    r, c = 3, 7                                    # fine pixel (row 3, window column 7)
    x = (c - cam.m_left - (cam.NX - 1) / 2) * cam.fine_pitch
    y = (r - (cam.NY - 1) / 2) * cam.fine_pitch
    assert s[r, c] == pytest.approx(np.linalg.norm([x, y, F]) / F)


def test_atmosphere_requires_radiance_mode():
    with pytest.raises(ValueError):
        cs.RollingShutterCamera(*cube(), NX, NY, PITCH, F, np.ones((1, 1)), 1, t_readout=0.0,
                                atmosphere=rad.Atmosphere(0.1, 290, 8, 14))
