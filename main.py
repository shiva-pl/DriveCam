#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 19:12:35 2026

@author: hangel

Driving-camera simulation: a STEP object seen by a camera that moves with
the car, with diffraction blur, pixel sampling and a rolling shutter.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
from ThermoFunctions import polyfftPSF2

from camera_sim import RollingShutterCamera, crop_psf, world_to_camera
from step_projection import load_step_mesh

#%% Scene (world frame, mm and degrees; rotations intrinsic X-Y'-Z'')
step_fname = os.path.expanduser("~/3DCad/object.step")

obj_pos = np.array([0.0, 0.0, 60e3])        # 60 m ahead
obj_rot = (0, 0, 0)
# obj_rot = (90, 0, 90)

cam_pos0 = np.array([0.0, 0.0, 0.0])        # camera position at t = 0
cam_rot = (0, 0, 0)                         # camera x right, y down, z forward

v_cam = 100 * 1e6 / 3600                    # 100 km/h in mm/s
direction = np.array([0.1, 0.0, 0.0])
direction[2] = np.sqrt(1 - direction[0] ** 2 - direction[1] ** 2)   # unit vector
cam_vel = v_cam * direction                 # world frame


def pose_at(t):
    """Object pose in the camera frame at time t (the camera moves, the object is still)."""
    return world_to_camera(obj_pos, obj_rot, cam_pos0 + cam_vel * t, cam_rot)


#%% Optics and sensor
wavl = 0.010            # wavelength, mm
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
# The blur cost grows with the PSF array size. Cropping keeps PSF_ENERGY of
# the PSF's energy and drops the faint outer halo. Set it to None to use the
# full PSF.
PSF_ENERGY = 0.99
if PSF_ENERGY is not None:
    PSF = crop_psf(PSF, PSF_ENERGY)

#%% Load the model once (cached), then build the camera
vertices, triangles = load_step_mesh(step_fname, 1.0)   # linear deflection 1 mm
print(f"{len(triangles)} triangles, oversample {dfactor}, PSF {PSF.shape}")

cam = RollingShutterCamera(vertices, triangles, Nx, Ny, pxFPA, focal_length, PSF, dfactor,
                           t_readout=t_readout,
                           rows_per_step=1,       # >1: faster, rows share a render time
                           blur_per_row=False)    # True: exact per-row blur, ~10x slower

#%% Static image at t = 0
img_static = cam.render(pose_at(0.0))
plt.figure()
plt.imshow(img_static)
plt.title("t = 0, static")

#%% Rolling-shutter sequence
t0 = time.time()
frames = cam.capture_sequence(pose_at, n_frames, fps)   # (n_frames, Ny, Nx)
print(f"{n_frames} frames in {time.time() - t0:.1f} s")

fig0, ax0 = plt.subplots(nrows=1, ncols=2)
ax0[0].imshow(frames[0])
ax0[0].set_title("frame 0")
ax0[1].imshow(frames[-1])
ax0[1].set_title(f"frame {n_frames - 1}")
plt.show()
