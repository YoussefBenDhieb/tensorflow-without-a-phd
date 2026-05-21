"""Convert CIFAR-100 images to per-mode complex activations a_{0,m}.

Pipeline:
  image (H, W, 3) uint8
  -> polar resample (R, T, 3) float32 in [0, 1]
  -> angular FFT along theta -> complex (R, M, 3)  (keep first M modes)
  -> flatten (R, C) per mode -> (M, R*C) complex per image
"""

from __future__ import annotations

import numpy as np

from orl_features import build_bilinear_sampling_matrix, polar_resample


def build_complex_modes(
    images_uint8: np.ndarray,
    radii: np.ndarray,
    n_angles: int,
    n_modes: int,
) -> np.ndarray:
    """Return per-mode complex activations of shape (N, M, R*C) complex64."""
    if images_uint8.dtype != np.uint8:
        raise TypeError("expected uint8 images")
    N, H, W, C = images_uint8.shape
    R = len(radii)
    T = n_angles
    images = images_uint8.astype(np.float32) / 255.0
    S = build_bilinear_sampling_matrix(H, W, radii, T)
    I_polar = polar_resample(images, S, R, T)        # (N, C, R, T) float32
    F = np.fft.rfft(I_polar, axis=-1, norm="forward")  # (N, C, R, T//2+1) complex
    F = F[..., :n_modes]                              # (N, C, R, M)
    # reshape to (N, M, R*C)
    F = np.transpose(F, (0, 3, 2, 1))                 # (N, M, R, C)
    F = F.reshape(N, n_modes, R * C).astype(np.complex64)
    return F


def fit_per_mode_scale(a: np.ndarray) -> np.ndarray:
    """Compute per-mode RMS magnitude over a training set.

    a: (N, M, D) complex.  Returns scale: (M,) float32 such that dividing each
    mode m by scale[m] gives roughly unit RMS magnitude.  Critical because the
    raw harmonic magnitudes drop ~exponentially with mode index, and a single
    modReLU threshold cannot accommodate that span.
    """
    # mean magnitude per mode (sample- and channel-averaged)
    mag = np.abs(a)
    scale = mag.mean(axis=(0, 2)).astype(np.float32)
    scale = np.maximum(scale, 1e-6)
    return scale


def apply_per_mode_scale(a: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (a / scale[None, :, None]).astype(np.complex64)
