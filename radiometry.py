"""Band radiance of gray bodies (no spectral simulation).

All radiances are in-band, integrated over [lam_min, lam_max]:
W / (m^2 sr). The band-averaged spectral radiance is that value divided by
(lam_max - lam_min), in W / (m^2 sr um). Wavelengths are in micrometres,
temperatures in kelvin.
"""

from __future__ import annotations

import numpy as np

H = 6.62607015e-34      # J s
C = 2.99792458e8        # m / s
KB = 1.380649e-23       # J / K

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def planck(lam_um, T):
    """Blackbody spectral radiance, W / (m^2 sr m), at wavelength lam_um (um)."""
    lam = np.asarray(lam_um, float) * 1e-6
    return 2 * H * C ** 2 / lam ** 5 / np.expm1(H * C / (lam * KB * np.asarray(T, float)))


def band_radiance(T, lam_min, lam_max, n=512):
    """Blackbody radiance integrated over [lam_min, lam_max] um, W / (m^2 sr).

    T may be an array, and the result has the same shape.
    """
    lam = np.linspace(lam_min, lam_max, n)
    T = np.asarray(T, float)
    return _trapezoid(planck(lam, T[..., None]), lam * 1e-6, axis=-1)


def band_average_radiance(T, lam_min, lam_max, n=512):
    """Band-averaged spectral radiance, W / (m^2 sr um)."""
    return band_radiance(T, lam_min, lam_max, n) / (lam_max - lam_min)


def gray_body_radiance(T, emissivity, lam_min, lam_max, T_surround=None):
    """In-band radiance leaving a gray, opaque, diffuse surface.

    Emitted part: emissivity * L_bb(T). If T_surround is given, the surface
    also reflects (1 - emissivity) * L_bb(T_surround) from its surroundings.
    """
    L = emissivity * band_radiance(T, lam_min, lam_max)
    if T_surround is not None:
        L = L + (1 - emissivity) * band_radiance(T_surround, lam_min, lam_max)
    return L


def band_radiance_derivative(T, lam_min, lam_max, dT=0.01):
    """dL/dT of the in-band blackbody radiance, W / (m^2 sr K)."""
    return (band_radiance(T + dT, lam_min, lam_max) - band_radiance(T - dT, lam_min, lam_max)) / (2 * dT)


def apparent_temperature(L, lam_min, lam_max, T_range=(150.0, 800.0), n=4096):
    """Blackbody temperature whose in-band radiance equals L (inverse of band_radiance)."""
    T = np.linspace(*T_range, n)
    return np.interp(L, band_radiance(T, lam_min, lam_max), T, left=np.nan, right=np.nan)
