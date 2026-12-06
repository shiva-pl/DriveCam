"""Camera image simulation: optical blur, pixel sampling and rolling shutter.

Pipeline for one frame:
  1. Render the scene on a fine grid, ``oversample`` x finer than the sensor
     pixels, so the PSF can be sampled well (pitch = pixel_pitch / oversample).
  2. Convolve with the PSF, sampled on that same fine grid.
  3. Average each oversample x oversample block into one sensor pixel.

Rolling shutter: sensor row r is read out at ``t_start + r * t_row``, where
``t_row = t_readout / Ny``. Each row therefore sees the scene at its own time.
With the default instantaneous exposure, the row shows the scene exactly at
its readout time. ``exposure`` can instead spread it over an integration
window, for a CMOS sensor, or over a thermal response, for a microbolometer.
"""

from __future__ import annotations

import numpy as np

from step_projection import render_posed, rotation_matrix


# --------------------------------------------------------------------------- #
# Poses
# --------------------------------------------------------------------------- #
def world_to_camera(obj_pos, obj_rot_deg, cam_pos, cam_rot_deg):
    """Pose of the object in the camera frame, as ``(R, t)`` for render_posed.

    Positions and angles are in the world frame. Both rotations are intrinsic
    X-Y'-Z'' in degrees (the convention of step_projection). The camera frame
    is x right, y down, z forward. Returns R and t with
    p_cam = R @ p_local + t, so no conversion back to Euler angles is needed.
    """
    R_o = rotation_matrix(*obj_rot_deg)
    R_c = rotation_matrix(*cam_rot_deg)
    R = R_c.T @ R_o
    t = R_c.T @ (np.asarray(obj_pos, float) - np.asarray(cam_pos, float))
    return R, t


# --------------------------------------------------------------------------- #
# Exposure models: (offsets, weights). Each row's signal is
#   sum_j weights[j] * scene(t_readout_of_row - offsets[j])
# --------------------------------------------------------------------------- #
def instantaneous_exposure():
    """The row samples the scene exactly at its readout time (no motion blur)."""
    return np.zeros(1), np.ones(1)


def box_exposure(t_int, n=8):
    """CMOS-style integration: uniform over [t_readout - t_int, t_readout]."""
    offsets = (np.arange(n) + 0.5) / n * t_int
    return offsets, np.full(n, 1.0 / n)


def bolometer_exposure(tau, n=16, span=5.0):
    """Microbolometer: irradiance low-pass filtered by exp(-t/tau) / tau.

    The kernel is cut at ``span * tau`` and split into n bins. Each bin is
    sampled at its centroid, weighted by the kernel's integral over the bin.
    """
    edges = np.linspace(0.0, span * tau, n + 1)
    a, b = edges[:-1], edges[1:]
    ea, eb = np.exp(-a / tau), np.exp(-b / tau)
    weights = ea - eb
    offsets = tau + (a * ea - b * eb) / weights
    return offsets, weights / weights.sum()


# --------------------------------------------------------------------------- #
# PSF helpers
# --------------------------------------------------------------------------- #
def crop_psf(psf, energy=0.99):
    """Smallest square around the PSF peak holding ``energy`` of its sum.

    Blur cost grows with the PSF size, so trimming a large FFT-generated
    PSF array to where its energy is speeds up the simulation. The result has
    odd size with the peak at the centre, so the blur adds no shift.
    """
    psf = np.asarray(psf, float)
    total = psf.sum()
    pr, pc = np.unravel_index(np.argmax(psf), psf.shape)
    max_r = min(pr, pc, psf.shape[0] - 1 - pr, psf.shape[1] - 1 - pc)
    for r in range(max_r + 1):
        box = psf[pr - r:pr + r + 1, pc - r:pc + r + 1]
        if box.sum() >= energy * total:
            return box
    return psf[pr - max_r:pr + max_r + 1, pc - max_r:pc + max_r + 1]


def _fast_len(n):
    """Smallest 2^a 3^b 5^c >= n (a quick length for the FFT)."""
    best = 1 << int(np.ceil(np.log2(n)))
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            m = p35
            while m < n:
                m *= 2
            best = min(best, m)
            p35 *= 3
        p5 *= 5
    return best


# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
class RollingShutterCamera:
    """Renders blurred, pixel-sampled frames of a mesh with a rolling shutter.

    Parameters
    ----------
    vertices, triangles : arrays
        Mesh in the object's local frame (from step_projection.load_step_mesh).
    Nx, Ny : int
        Sensor size in pixels.
    pixel_pitch, focal_length : float
        Sensor pixel pitch and lens focal length, in model units (mm).
    psf : 2D array
        PSF sampled at pixel_pitch / oversample. It is applied as given (no
        normalization), centred like scipy's fftconvolve(mode='same').
    oversample : int
        Fine-grid pixels per sensor pixel along each axis.
    t_readout : float
        Time from reading the first row to reading the last row, in seconds.
        0 gives a global shutter.
    rows_per_step : int
        Number of sensor rows that share one render time. 1 is exact. Larger
        values trade timing accuracy (up to rows_per_step / 2 row times) for
        speed.
    exposure : (offsets, weights), optional
        Exposure model, see instantaneous_exposure / box_exposure /
        bolometer_exposure. Default: instantaneous.
    blur_per_row : bool
        False (default): each step renders only its own rows, and the frame
        is blurred once at the end. Light that the PSF spreads into a row from
        neighbouring rows then comes from those rows' readout times, which
        differ by a few row times at most. True: each step renders its rows
        plus the PSF's reach and blurs that strip, so the blur for a row uses
        the scene exactly at that row's time. That is exact, but the work
        grows by about the PSF height in fine-grid rows divided by
        oversample * rows_per_step.
    near : float, optional
        Near clipping distance passed to the renderer.
    object_radiance, background_radiance : float, optional
        If object_radiance is given, the object is drawn as a uniform
        radiance (a Lambertian gray body looks the same from every angle) on a
        uniform background, and frames come out in those units. If omitted,
        frames show the renderer's shaded gray image (0-255), for looking at
        geometry. background_radiance is taken as already seen at the camera:
        it is not attenuated.
    atmosphere : radiometry.Atmosphere, optional
        Attenuates the object's radiance and adds path radiance, per fine
        pixel, using the range along that pixel's line of sight. Needs
        object_radiance.
    """

    def __init__(self, vertices, triangles, Nx, Ny, pixel_pitch, focal_length, psf, oversample, *,
                 t_readout, rows_per_step=1, exposure=None, blur_per_row=False, near=None,
                 object_radiance=None, background_radiance=0.0, atmosphere=None):
        self.vertices = np.asarray(vertices, float)
        self.triangles = np.asarray(triangles)
        self.Nx, self.Ny = int(Nx), int(Ny)
        self.d = int(oversample)
        if self.d < 1 or self.d != oversample:
            raise ValueError("oversample must be a positive integer")
        self.pixel_pitch = float(pixel_pitch)
        self.fine_pitch = self.pixel_pitch / self.d
        self.focal_length = float(focal_length)
        self.near = near
        self.t_readout = float(t_readout)
        self.t_row = self.t_readout / self.Ny
        self.rows_per_step = self.Ny if self.t_row == 0 else max(1, int(rows_per_step))
        self.exposure = instantaneous_exposure() if exposure is None else tuple(map(np.asarray, exposure))
        self.blur_per_row = bool(blur_per_row)
        self.object_radiance = None if object_radiance is None else float(object_radiance)
        self.background_radiance = float(background_radiance)
        if atmosphere is not None and object_radiance is None:
            raise ValueError("atmosphere needs object_radiance")
        self.atmosphere = atmosphere

        self.psf = np.asarray(psf, float)
        kh, kw = self.psf.shape
        # Fine-grid margins the PSF reaches beyond the image, matching
        # fftconvolve(mode='same'): output[y] uses input[y + s - kh + 1 .. y + s]
        self.m_top, self.m_bottom = kh - 1 - (kh - 1) // 2, (kh - 1) // 2
        self.m_left, self.m_right = kw - 1 - (kw - 1) // 2, (kw - 1) // 2
        self.NX, self.NY = self.Nx * self.d, self.Ny * self.d
        self._psf_fft = {}

    # -- building blocks ---------------------------------------------------- #
    def _render(self, pose, r0, r1):
        """Fine-grid rows [r0, r1) at one pose, with the PSF's column margins."""
        R, t = pose
        res = render_posed(self.vertices, self.triangles, R, t, self.fine_pitch, self.NX, self.NY,
                           self.focal_length, near=self.near,
                           window=(r0, r1, -self.m_left, self.NX + self.m_right))
        if self.object_radiance is None:
            return res.image.astype(float)
        L_obj = self.object_radiance
        if self.atmosphere is not None:
            rng = np.where(res.mask, res.depth, 0.0) * self._ray_scale(r0, r1)
            L_obj = self.atmosphere.apparent(L_obj, rng)
        return np.where(res.mask, L_obj, self.background_radiance)

    def _ray_scale(self, r0, r1):
        """Range / depth along each fine pixel's line of sight (window rows r0:r1)."""
        k = self.fine_pitch / self.focal_length
        u = (np.arange(-self.m_left, self.NX + self.m_right) - (self.NX - 1) / 2) * k
        v = (np.arange(r0, r1) - (self.NY - 1) / 2) * k
        return np.sqrt(1.0 + u[None, :] ** 2 + v[:, None] ** 2)

    def _exposed(self, pose_at, t, r0, r1):
        """Fine-grid rows [r0, r1) as integrated by rows read out at time t."""
        offsets, weights = self.exposure
        acc = None
        for o, w in zip(offsets, weights):
            img = w * self._render(pose_at(t - o), r0, r1)
            acc = img if acc is None else acc + img
        return acc

    def _blur(self, img):
        """Blur with the PSF, keeping only fully covered outputs ('valid')."""
        kh, kw = self.psf.shape
        H, W = img.shape
        shape = (_fast_len(H + kh - 1), _fast_len(W + kw - 1))
        if shape not in self._psf_fft:
            self._psf_fft[shape] = np.fft.rfft2(self.psf, shape)
        full = np.fft.irfft2(np.fft.rfft2(img, shape) * self._psf_fft[shape], shape)
        return full[kh - 1:H, kw - 1:W]

    def _bin(self, img):
        """Average oversample x oversample fine pixels into sensor pixels."""
        n = img.shape[0] // self.d
        return img.reshape(n, self.d, self.Nx, self.d).mean(axis=(1, 3))

    def _blocks(self):
        k = self.rows_per_step
        return [(a, min(a + k, self.Ny)) for a in range(0, self.Ny, k)]

    # -- public API --------------------------------------------------------- #
    def row_times(self, t_start=0.0):
        """Readout time of every sensor row of a frame starting at t_start."""
        return t_start + np.arange(self.Ny) * self.t_row

    def render(self, pose):
        """Frame of a static scene: one render, blur and binning."""
        return self._bin(self._blur(self._render(pose, -self.m_top, self.NY + self.m_bottom)))

    def capture(self, pose_at, t_start=0.0):
        """One rolling-shutter frame whose first row is read out at t_start.

        ``pose_at(t)`` returns the object's (R, t) pose in the camera frame at
        time t (see world_to_camera).
        """
        d = self.d
        if self.blur_per_row:
            out = np.empty((self.Ny, self.Nx))
            for a, b in self._blocks():
                t = t_start + 0.5 * (a + b - 1) * self.t_row
                strip = self._exposed(pose_at, t, a * d - self.m_top, b * d + self.m_bottom)
                out[a:b] = self._bin(self._blur(strip))
            return out

        fine = np.empty((self.NY + self.m_top + self.m_bottom, self.NX + self.m_left + self.m_right))
        for a, b in self._blocks():
            t = t_start + 0.5 * (a + b - 1) * self.t_row
            # the margins beyond the top and bottom edges go with the first and last rows
            r0 = a * d - (self.m_top if a == 0 else 0)
            r1 = b * d + (self.m_bottom if b == self.Ny else 0)
            fine[r0 + self.m_top:r1 + self.m_top] = self._exposed(pose_at, t, r0, r1)
        return self._bin(self._blur(fine))

    def capture_sequence(self, pose_at, n_frames, fps, t_start=0.0):
        """``n_frames`` consecutive frames, returned as an (n_frames, Ny, Nx) array."""
        return np.stack([self.capture(pose_at, t_start + i / fps) for i in range(n_frames)])
