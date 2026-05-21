"""Complex polar-harmonic Gabor filter bank.

A single filter at scale sigma and angular mode m is
    psi(x, y) = G(r; sigma) * exp(i * m * theta)        for m >= 1
    psi(x, y) = G(r; sigma) - mean(G)                    for m == 0  (zero-mean lowpass)

with r = sqrt(x^2 + y^2), theta = atan2(y, x), centered on a (K x K) window.

Why this exact form:
  - exp(i m theta) is the rotation-equivariant angular basis used throughout
    the original ORL framework -- a global rotation of the input by alpha
    multiplies each m-th channel by exp(-i m alpha), so |psi * I| is
    rotation-invariant per pixel.
  - G(r; sigma) gives a finite, smooth window so the filter is local --
    convolving slides the polar transform over every pixel.  This is the
    single change that lifts the architecture out of "one polar grid at the
    image center".
  - For m=0 we subtract the Gaussian mean so the filter is zero-DC; otherwise
    it would just respond to average brightness.
"""

from __future__ import annotations

import numpy as np


def make_gabor_polar_filter(K: int, sigma: float, mode: int) -> np.ndarray:
    s = (K - 1) / 2.0
    yy, xx = np.mgrid[0:K, 0:K].astype(np.float64) - s
    r = np.sqrt(xx * xx + yy * yy)
    theta = np.arctan2(yy, xx)
    g = np.exp(-(r * r) / (2.0 * sigma * sigma))
    if mode == 0:
        psi = g - g.mean()
    else:
        psi = g * np.exp(1j * mode * theta)
        psi -= psi.mean()
    norm = np.sqrt(np.sum(np.abs(psi) ** 2)) + 1e-12
    psi = (psi / norm).astype(np.complex64)
    return psi


def make_filterbank(K: int, sigmas, modes) -> tuple[np.ndarray, list]:
    filters = []
    meta = []
    for sigma in sigmas:
        for mode in modes:
            filters.append(make_gabor_polar_filter(K, sigma, mode))
            meta.append((float(sigma), int(mode)))
    return np.stack(filters), meta
