"""Sensor noise model for an uncooled microbolometer, in scene-radiance units.

The camera produces the in-band scene radiance reaching each pixel, W / (m^2 sr)
(after blur and pixel averaging). The sensor turns it into digital numbers:

    L_out = L + g * (L - L_ref) + offset + column_offset + temporal noise
    DN    = round((L_out - L_lo) / (L_hi - L_lo) * (2^bits - 1)), clipped

* Temporal noise: white Gaussian, new every frame, with standard deviation
  NETD * dL/dT(T_ref).
* Fixed-pattern noise (FPN): what remains after non-uniformity correction.
  It is drawn once per sensor and is the same in every frame:
  - per-pixel offsets (``fpn_offset``, kelvin equivalent),
  - per-column offsets (``fpn_column``, kelvin equivalent), the typical
    stripes of a bolometer readout,
  - a relative per-pixel gain error (``fpn_gain``), zero at the NUC
    reference temperature and growing away from it.
* ADC: ``adc_bits`` bits spanning blackbody temperatures ``T_span``.

NETD-type specifications are referred to the scene, so no optics
transmission, F-number or detector responsivity is needed.
"""

from __future__ import annotations

import numpy as np

from radiometry import apparent_temperature, band_radiance, band_radiance_derivative


class BolometerSensor:
    def __init__(self, shape, lam_min, lam_max, *, netd=0.05, T_ref=300.0, fpn_offset=0.02,
                 fpn_column=0.01, fpn_gain=0.002, adc_bits=14, T_span=(250.0, 400.0), seed=None):
        self.shape = tuple(shape)
        self.lam_min, self.lam_max = lam_min, lam_max
        self.netd, self.T_ref = netd, T_ref
        self.adc_max = 2 ** int(adc_bits) - 1
        self.dLdT = float(band_radiance_derivative(T_ref, lam_min, lam_max))
        self.L_ref = float(band_radiance(T_ref, lam_min, lam_max))
        self.L_lo, self.L_hi = (float(band_radiance(T, lam_min, lam_max)) for T in T_span)
        self.sigma = netd * self.dLdT

        self.rng = np.random.default_rng(seed)
        Ny, Nx = self.shape
        self.offset = (self.rng.normal(0.0, fpn_offset * self.dLdT, (Ny, Nx))
                       + self.rng.normal(0.0, fpn_column * self.dLdT, (1, Nx)))
        self.gain_error = self.rng.normal(0.0, fpn_gain, (Ny, Nx))

    def noisy_radiance(self, L):
        """Radiance with fixed-pattern and temporal noise, before the ADC.

        L has shape (Ny, Nx) or (n_frames, Ny, Nx). Every call draws new
        temporal noise. The fixed pattern stays the same.
        """
        L = np.asarray(L, float)
        temporal = self.rng.normal(0.0, self.sigma, L.shape)
        return L + self.gain_error * (L - self.L_ref) + self.offset + temporal

    def quantize(self, L):
        dn = np.round((L - self.L_lo) / (self.L_hi - self.L_lo) * self.adc_max)
        return np.clip(dn, 0, self.adc_max).astype(np.uint16)

    def __call__(self, L):
        """Digital numbers for scene radiance L."""
        return self.quantize(self.noisy_radiance(L))

    def dn_to_radiance(self, dn):
        return self.L_lo + np.asarray(dn, float) / self.adc_max * (self.L_hi - self.L_lo)

    def dn_to_temperature(self, dn):
        """Apparent blackbody temperature (K) of each digital number, for display."""
        return apparent_temperature(self.dn_to_radiance(dn), self.lam_min, self.lam_max)

    @property
    def dn_per_kelvin(self):
        """ADC counts per kelvin of scene temperature at T_ref."""
        return self.dLdT / (self.L_hi - self.L_lo) * self.adc_max
