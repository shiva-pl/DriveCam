#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 19:12:35 2026

@author: hangel

Driving-camera simulation: a gray-body STEP object and a camera, each moving
along its own trajectory. The camera looks along its direction of travel. The
images include diffraction blur, pixel sampling, a rolling shutter and sensor
noise.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
from ThermoFunctions import polyfftPSF2

from camera_sim import RollingShutterCamera, crop_psf
from radiometry import Atmosphere, band_radiance, gray_body_radiance
from scene import Scene, path
from sensor import BolometerSensor
from step_projection import load_step_mesh

#%% Trajectories (world frame: x right, y down, z forward; mm, s)
step_fname = os.path.expanduser("~/3DCad/object.step")

v_cam = 100 * 1e6 / 3600        # 100 km/h in mm/s
v_obj = 80 * 1e6 / 3600         # object (car ahead) at 80 km/h
gap0 = 60e3                     # 60 m ahead at t = 0
R_road = 1000e3                 # road bends right with a 1 km radius


def s_cam(t):                   # distance travelled along the road
    return v_cam * t


def s_obj(t):
    return gap0 + v_obj * t


def xc(t):
    return R_road * (1 - np.cos(s_cam(t) / R_road))


def yc(t):
    return 0.0


def zc(t):
    return R_road * np.sin(s_cam(t) / R_road)


def xo(t):
    return R_road * (1 - np.cos(s_obj(t) / R_road))


def yo(t):
    return 0.0


def zo(t):
    return R_road * np.sin(s_obj(t) / R_road)


def obj_rot(t):                 # the car's heading follows the road (yaw about world y)
    return (0.0, np.degrees(s_obj(t) / R_road), 0.0)


# The camera's optical axis is the tangent of (xc, yc, zc). mount_rot_deg adds
# a fixed offset, e.g. (-2, 0, 0) pitches it 2 degrees down.
scene = Scene(path(xo, yo, zo), path(xc, yc, zc), obj_rot, mount_rot_deg=(0, 0, 0))

#%% Radiometry: gray body, in-band radiance (8-14 um LWIR)
lam_min, lam_max = 8.0, 14.0    # um
T_obj, emissivity = 305.0, 0.9  # object temperature (K) and emissivity
T_bg = 280.0                    # background seen around the object (K)
T_surround = 285.0              # surroundings reflected by the object (K)

# Atmosphere: Beer-Lambert with a band-averaged extinction coefficient, plus
# path radiance from air at T_air. The object is attenuated per pixel along
# its line of sight. The uniform background is attenuated once, at bg_range.
atmosphere = Atmosphere(extinction_per_km=0.2, T_air=288.0, lam_min=lam_min, lam_max=lam_max)
bg_range = 300e3                # mm, distance to the background

L_obj = gray_body_radiance(T_obj, emissivity, lam_min, lam_max, T_surround)
L_bg = atmosphere.apparent(band_radiance(T_bg, lam_min, lam_max), bg_range)
print(f"in-band radiance: object {L_obj:.2f} (at the object), "
      f"background {L_bg:.2f} (at the camera) W/m^2/sr; "
      f"transmission at {gap0 / 1e3:.0f} m: {atmosphere.transmission(gap0):.3f}")

#%% Optics and sensor
wavl = 0.010            # PSF wavelength, mm (one wavelength stands in for the band)
F = 1.0                 # F-number
focal_length = 30       # mm

Nx, Ny = 320, 240
pxFPA = 0.012           # mm
fps = 30                # Hz
t_readout = 1 / fps     # first-to-last row readout time; 0 = global shutter
n_frames = 5

# Fine grid: an integer number of sub-pixels per FPA pixel, no coarser than
# lambda/4, so the binned image lines up exactly with the FPA pixels.
dfactor = int(np.ceil(pxFPA / (wavl / 4)))
pxPsf = pxFPA / dfactor

PSF = polyfftPSF2(wavl, pxPsf, F, Z=[])[0]
PSF = crop_psf(PSF, 0.99)       # drop the faint outer halo: much faster blur
PSF = PSF / PSF.sum()           # unit sum: a uniform scene keeps its radiance

sensor = BolometerSensor((Ny, Nx), lam_min, lam_max,
                         netd=0.05,         # K, temporal noise
                         fpn_offset=0.02,   # K, residual pixel offsets after NUC
                         fpn_column=0.01,   # K, column stripes
                         fpn_gain=0.002,    # relative gain error, grows away from T_ref
                         T_ref=300.0, adc_bits=14, T_span=(250.0, 400.0), seed=0)

#%% Load the model once (cached), then build the camera
vertices, triangles = load_step_mesh(step_fname, 1.0)   # linear deflection 1 mm
print(f"{len(triangles)} triangles, oversample {dfactor}, PSF {PSF.shape}")

cam = RollingShutterCamera(vertices, triangles, Nx, Ny, pxFPA, focal_length, PSF, dfactor,
                           t_readout=t_readout,
                           rows_per_step=1,       # >1: faster, rows share a render time
                           blur_per_row=False,    # True: exact per-row blur, ~10x slower
                           # exposure=bolometer_exposure(tau=0.010),  # thermal lag; ~16x slower
                           object_radiance=L_obj, background_radiance=L_bg,
                           atmosphere=atmosphere)        # None: no attenuation

#%% Rolling-shutter sequence: scene radiance -> sensor counts
t0 = time.time()
radiance = cam.capture_sequence(scene, n_frames, fps)   # (n_frames, Ny, Nx), W/m^2/sr
counts = sensor(radiance)                               # uint16 digital numbers
T_apparent = sensor.dn_to_temperature(counts)           # K, for display
print(f"{n_frames} frames in {time.time() - t0:.1f} s")

fig0, ax0 = plt.subplots(nrows=1, ncols=2)
for ax, k in zip(ax0, (0, n_frames - 1)):
    im = ax.imshow(T_apparent[k], cmap="inferno")
    ax.set_title(f"frame {k}, apparent T (K)")
    fig0.colorbar(im, ax=ax, fraction=0.035)
plt.show()
