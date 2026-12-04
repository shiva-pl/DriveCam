#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 19:12:35 2026

@author: hangel
"""

from step_projection import project_step
import matplotlib.pyplot as plt
import numpy as np
from ThermoFunctions import polyfftPSF2
from scipy.signal import fftconvolve
from skimage.transform import downscale_local_mean as ds_lm
import time
from scipy.spatial.transform import Rotation as Rot

SEQ = "XYZ"  # intrinsic: about own x, then new y, then new z

def world_to_fpa_pose(obj_pos, obj_rot_deg, cam_pos, cam_rot_deg):
    """
    Positions and angles are in the external (world) frame.
    obj_rot_deg: (rx, ry, rz) of the object, intrinsic XYZ, degrees.
    cam_rot_deg: (rx, ry, rz) of the camera frame (x right, y down, z forward),
                 same convention, degrees.
    Returns (x, y, z), (rx, ry, rz) to feed your projection function.
    """
    R_o = Rot.from_euler(SEQ, obj_rot_deg, degrees=True)
    R_c = Rot.from_euler(SEQ, cam_rot_deg, degrees=True)

    xyz = R_c.inv().apply(np.asarray(obj_pos, float) - np.asarray(cam_pos, float))
    R_rel = R_c.inv() * R_o
    rxyz = R_rel.as_euler(SEQ, degrees=True)
    return tuple(xyz), tuple(rxyz)


def downscaleImg(In,FPA,dfactor):
    downscale = ds_lm(In,(dfactor,dfactor))
    xd = downscale.shape[1] - FPA[1]
    yd = downscale.shape[0] - FPA[0]
    
    
    if xd > 0: #crop to FPA
        fx = (downscale.shape[1] - FPA[1])//2
        downscale = downscale[:,fx:fx + FPA[1]]  
        
    elif xd < 0: #pad to FPA
        fx = -(downscale.shape[1] - FPA[1])//2
        pleft = fx
        pright = FPA[1] - downscale.shape[1] - fx
        downscale = np.pad(downscale,((0,0),(pleft,pright)), 'constant', constant_values=(0, 0))    
        
    if yd > 0: # crop to FPA
        fy = (downscale.shape[0] - FPA[0])//2
        downscale = downscale[fy:fy + FPA[0],:]
        
    elif yd < 0: # pad to FPA
        fy = -(downscale.shape[0] - FPA[0])//2
        pupper = fy
        plower = FPA[0] - downscale.shape[0] - fy
        downscale = np.pad(downscale,((pupper,plower),(0,0)), 'constant', constant_values=(0, 0))    
        
    
    
    return downscale

#%%
ox = 0
oy = 0
oz =  60 #m
oz *=1e3 #mm


orx = 0
ory = 0
orz = 0


"""
orx = 90
ory = 0
orz = 90
"""

wavl = 0.010 # wavelength mm
pxPsf = wavl/4 #mm
Nxx = 5000
Nyy = 5000
focal_length = 30 #mm
F = 1.0 # F-number





fps = 60 #Hz

t_max = 5/fps #s


Nx = 640
Ny = 480
pxFPA = 0.012
FPA = [Ny,Nx]
ifov = pxFPA/focal_length

t_frame = 1/fps
t_row = t_frame/Ny

Nt = int(t_max/t_row)

dt =  t_max/Nt

stack = np.zeros((Ny,Nx,Nt))
current = np.zeros((Ny,Nx))

step_fname = "/home/hangel/3DCad/object.step"


#obj_pos = (0,0,1e5)
#obj_rot = (80,15,90)

#cam_pos = (0,0,-oz)
#cam_rot = (1,-1,0)

obj_pos = (0,0,oz)
obj_rot = (0,0,0)

cam_pos = (0,0,0)
cam_rot = (0,0,0)


(ox, oy, oz), (orx, ory, orz) = world_to_fpa_pose(obj_pos, obj_rot, cam_pos, cam_rot)



#res = project_step(step_fname, ox, oy, oz, orx, ory, orz, pxPsf, Nx, Ny,
#                       focal_length, linear_deflection=1, orthographic=False)
res = project_step(step_fname, ox, oy, oz, orx, ory, orz, pxPsf, Nxx, Nyy,
                       focal_length, linear_deflection=1, orthographic=False)


ideal = res.image

plt.imshow(ideal)

PSF = polyfftPSF2(wavl,pxPsf,F,Z=[])[0]
blurred = fftconvolve(ideal,PSF,mode='same')
dfactor = round(pxFPA/pxPsf)
img_final = downscaleImg(blurred,FPA,dfactor)
plt.imshow(img_final)
#%%Forward time


t = 0
v = 800 #km/h
v *= 1e6/3600 #mm/s

meter_per_frame = 1e-3* v/fps


cx = 0.1
cy = 0
cz = 1 - cy**2 - cx**2

vx = v*cx
vy = v*cy
vz = v*cz
ti0 = time.time()
f = -1
for i in range(Nt):
    dx = -vx*dt
    dy = -vy*dt
    dz = -vz*dt
    
    ox += dx
    oy += dy
    oz += dz
    obj_pos = (ox,oy,oz)
    
    (ox, oy, oz), (orx, ory, orz) = world_to_fpa_pose(obj_pos, (0,0,0), (0,0,0), (0,0,0))
    
    res = project_step(step_fname, ox, oy, oz, orx, ory, orz, pxPsf, Nxx, Nyy,
                           focal_length, orthographic=False)
    ideal = res.image
    
    
  
    blurred = fftconvolve(ideal,PSF,mode='same')
    dfactor = round(pxFPA/pxPsf)
    img_final = downscaleImg(blurred,FPA,dfactor)
    r = np.mod(i,480)
    if np.mod(i,480) == 0:
        f += 1
    stack[r,:,f] = img_final[r,:]

fig0,ax0 = plt.subplots(nrows = 1, ncols=2)
ax0[0].imshow(stack[:,:,0])
ax0[1].imshow(stack[:,:,4])



   
#%% Reversed time
        


t = 0
v = 800 #km/h
v *= 1e6/3600 #mm/s

vx = 0
vy = 0
vz = v
ti0 = time.time()

for i in range(Nt):
    dx = -vx*dt
    dy = -vx*dt
    dz = -vz*dt
    
    ox += dx
    oy += dy
    oz += dz
    
    res = project_step(step_fname, ox, oy, oz, orx, ory, orz, pxPsf, Nx, Ny,
                           focal_length, orthographic=False)
    ideal = res.image
    
    
  
    blurred = fftconvolve(ideal,PSF,mode='same')
    dfactor = round(pxFPA/pxPsf)
    img_final = downscaleImg(blurred,FPA,dfactor)
    
    if np.mod(i,1000) == 0:
        ti1 = time.time()
        print((ti1-ti0)/1000)
        ti0 = ti1
    
    
    
    
    