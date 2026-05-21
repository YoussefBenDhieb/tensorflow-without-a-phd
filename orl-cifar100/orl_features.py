"""Polar harmonic / orbital-resonance feature extraction for ORL-InvariantResonanceReadout.

Pipeline:
  1) Polar resampling.  Bilinearly sample each (H, W) channel on a polar grid of
     R radii x T angles centered at the image center.
  2) Orbital resonance features.  Take the angular FFT along theta for each ring,
     producing complex coefficients F[c, r, k].
  3) Rotational invariance.  Take magnitudes |F[c, r, k]|.  An image rotation by
     phi multiplies F by exp(-i k phi), so |F| is invariant.

The result is a flat feature vector of length C * R * K per image.  Construction
uses a single precomputed bilinear-sampling matrix so the whole train/test set
can be transformed with one BLAS-backed matmul per channel.
"""

from __future__ import annotations

import numpy as np


def build_bilinear_sampling_matrix(
    H: int,
    W: int,
    radii: np.ndarray,
    n_angles: int,
    center: tuple[float, float] | None = None,
) -> np.ndarray:
    """Return a dense (R*T, H*W) matrix S such that S @ vec(image) gives the
    polar-sampled image flattened as (R*T,)."""
    if center is None:
        center = ((W - 1) / 2.0, (H - 1) / 2.0)
    cx, cy = center
    R = len(radii)
    T = n_angles
    thetas = 2.0 * np.pi * np.arange(T) / T
    # Sample coordinates: shape (R, T)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    xs = cx + radii[:, None] * cos_t[None, :]
    ys = cy + radii[:, None] * sin_t[None, :]
    # Flatten polar grid order: (r, theta) -> row index r*T + t
    xs_flat = xs.reshape(-1)
    ys_flat = ys.reshape(-1)
    # Clip so the +1 neighbour stays in bounds.
    eps = 1e-6
    xs_flat = np.clip(xs_flat, 0.0, W - 1 - eps)
    ys_flat = np.clip(ys_flat, 0.0, H - 1 - eps)
    ix = np.floor(xs_flat).astype(np.int64)
    iy = np.floor(ys_flat).astype(np.int64)
    fx = xs_flat - ix
    fy = ys_flat - iy
    n_rows = R * T
    S = np.zeros((n_rows, H * W), dtype=np.float32)
    rows = np.arange(n_rows)
    S[rows, iy * W + ix] = ((1.0 - fx) * (1.0 - fy)).astype(np.float32)
    S[rows, iy * W + (ix + 1)] = (fx * (1.0 - fy)).astype(np.float32)
    S[rows, (iy + 1) * W + ix] = ((1.0 - fx) * fy).astype(np.float32)
    S[rows, (iy + 1) * W + (ix + 1)] = (fx * fy).astype(np.float32)
    return S  # shape (R*T, H*W)


def polar_resample(images: np.ndarray, S: np.ndarray, R: int, T: int) -> np.ndarray:
    """Apply bilinear sampling matrix S to a batch.

    images: (N, H, W, C) float32 in any range.
    Returns I_polar: (N, C, R, T) float32.
    """
    N, H, W, C = images.shape
    # Move channels to leading axis, flatten spatial dims: (C, N, H*W)
    img_flat = images.transpose(3, 0, 1, 2).reshape(C, N, H * W)
    out = np.empty((C, N, R * T), dtype=np.float32)
    for c in range(C):
        # (N, H*W) @ (H*W, R*T) = (N, R*T)
        out[c] = img_flat[c] @ S.T
    # -> (N, C, R, T)
    return out.transpose(1, 0, 2).reshape(N, C, R, T)


def harmonic_magnitudes(I_polar: np.ndarray, K: int, include_dc: bool = True) -> np.ndarray:
    """Compute |angular FFT| per (channel, ring).

    I_polar: (N, C, R, T) float32.
    K:       number of angular harmonics to keep (excluding DC if include_dc=False,
             else 0..K-1 inclusive, so total kept = K).
    Returns: magnitudes (N, C, R, K) float32.
    """
    F = np.fft.rfft(I_polar, axis=-1, norm="forward")  # (N, C, R, T//2+1) complex
    if include_dc:
        F_kept = F[..., :K]
    else:
        F_kept = F[..., 1 : K + 1]
    return np.abs(F_kept).astype(np.float32)


def build_orl_features(
    images_uint8: np.ndarray,
    radii: np.ndarray,
    n_angles: int,
    n_harmonics: int,
    include_dc: bool = True,
) -> np.ndarray:
    """Full ORL-InvariantResonanceReadout feature transform.

    images_uint8: (N, 32, 32, 3) uint8.
    Returns:      (N, C * R * K) float32 invariant feature vectors.
    """
    if images_uint8.dtype != np.uint8:
        raise TypeError("expected uint8 images")
    N, H, W, C = images_uint8.shape
    R = len(radii)
    T = n_angles
    K = n_harmonics
    images = images_uint8.astype(np.float32) / 255.0
    S = build_bilinear_sampling_matrix(H, W, radii, T)
    I_polar = polar_resample(images, S, R, T)
    mags = harmonic_magnitudes(I_polar, K, include_dc=include_dc)
    return mags.reshape(N, C * R * K)


def default_radii(r_min: float = 0.5, r_max: float = 15.0, n: int = 14) -> np.ndarray:
    """Evenly spaced radii (inclusive) for a 32x32 image."""
    return np.linspace(r_min, r_max, n).astype(np.float32)
