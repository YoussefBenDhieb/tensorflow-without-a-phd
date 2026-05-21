"""Convolutional polar-harmonic scattering.

scatter_order1(images, filters, pool) :
    Convolve each input channel with each complex filter, take magnitude,
    spatial average pool.  Output is rotation-invariant *per pixel* (the
    magnitude commutes with the per-mode phase that a rotation induces) and
    translation-equivariant up to the pooling stride.

scatter_order2(images, filters_a, filters_b, pool) :
    Compute order-1 maps with filters_a (no pool), then convolve each magnitude
    map with each complex filter in filters_b, take magnitude, and pool.  This
    is the Mallat-style scattering cascade, restricted to "causal" filter pairs
    so the second-order filter has wider spatial support than the first.

All conv is done in pytorch (BLAS / oneDNN) for speed; complex multiplication
is implemented as two real convolutions (real and imaginary filter weights).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _filter_as_real(filters: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    re = torch.from_numpy(filters.real.astype(np.float32)).unsqueeze(1)
    im = torch.from_numpy(filters.imag.astype(np.float32)).unsqueeze(1)
    return re, im


def _conv_magnitude(x: torch.Tensor, re_w: torch.Tensor, im_w: torch.Tensor,
                    pad: int) -> torch.Tensor:
    """x: (B, 1, H, W) real -> magnitudes (B, F, H, W)."""
    r = F.conv2d(x, re_w, padding=pad)
    i = F.conv2d(x, im_w, padding=pad)
    return torch.sqrt(r * r + i * i + 1e-10)


def scatter_order1(
    images_uint8: np.ndarray,
    filters: np.ndarray,
    pool_size: int = 4,
    batch: int = 256,
) -> np.ndarray:
    """images_uint8: (N, H, W, C) uint8.  filters: (F, K, K) complex.

    Returns: (N, F*C, H//pool, W//pool) float32 magnitudes.
    """
    N, H, W, C = images_uint8.shape
    Fn, K, _ = filters.shape
    pad = K // 2
    re, im = _filter_as_real(filters)
    out_h, out_w = H // pool_size, W // pool_size
    out = np.empty((N, Fn * C, out_h, out_w), dtype=np.float32)
    for i in range(0, N, batch):
        chunk = images_uint8[i : i + batch].astype(np.float32) / 255.0
        t = torch.from_numpy(chunk).permute(0, 3, 1, 2).contiguous()  # (b, C, H, W)
        mags = []
        for c in range(C):
            mags.append(_conv_magnitude(t[:, c : c + 1], re, im, pad))  # (b, F, H, W)
        mag = torch.cat(mags, dim=1)  # (b, F*C, H, W)
        if pool_size > 1:
            mag = F.avg_pool2d(mag, pool_size)
        out[i : i + batch] = mag.cpu().numpy()
    return out


def scatter_order2(
    images_uint8: np.ndarray,
    filters_a: np.ndarray,        # (Fa, Ka, Ka) complex   -- first-order bank
    filters_b: np.ndarray,        # (Fb, Kb, Kb) complex   -- second-order bank
    pool_intermediate: int = 2,   # downsample order-1 magnitudes before cascade
    pool_final: int = 2,          # extra pool applied to order-1 AND order-2 outputs
    batch: int = 64,
    keep_first: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Mallat-style scattering cascade with intermediate downsampling.

    Effective downsample factor is pool_intermediate * pool_final.

    Returns (order1, order2):
      order1:  (N, Fa*C,    H/(pool_intermediate*pool_final), W/...)
      order2:  (N, Fa*C*Fb, H/(pool_intermediate*pool_final), W/...)
    """
    N, H, W, C = images_uint8.shape
    Fa, Ka, _ = filters_a.shape
    Fb, Kb, _ = filters_b.shape
    pad_a = Ka // 2
    pad_b = Kb // 2
    re_a, im_a = _filter_as_real(filters_a)
    re_b, im_b = _filter_as_real(filters_b)
    pool_total = pool_intermediate * pool_final
    out_h, out_w = H // pool_total, W // pool_total

    order1 = np.empty((N, Fa * C, out_h, out_w), dtype=np.float32) if keep_first else None
    order2 = np.empty((N, Fa * C * Fb, out_h, out_w), dtype=np.float32)

    for i in range(0, N, batch):
        chunk = images_uint8[i : i + batch].astype(np.float32) / 255.0
        t = torch.from_numpy(chunk).permute(0, 3, 1, 2).contiguous()  # (b, C, H, W)
        # First order at full resolution, then intermediate-pool.
        m1_all = []
        for c in range(C):
            m1 = _conv_magnitude(t[:, c : c + 1], re_a, im_a, pad_a)  # (b, Fa, H, W)
            m1_all.append(m1)
        m1_cat = torch.cat(m1_all, dim=1)  # (b, Fa*C, H, W)
        if pool_intermediate > 1:
            m1_cat = F.avg_pool2d(m1_cat, pool_intermediate)        # (b, Fa*C, H/p1, W/p1)
        if keep_first:
            order1_out = F.avg_pool2d(m1_cat, pool_final) if pool_final > 1 else m1_cat
            order1[i : i + batch] = order1_out.cpu().numpy()
        # Second order on the downsampled order-1 maps.
        m2_chunks = []
        for j in range(m1_cat.shape[1]):
            m2 = _conv_magnitude(m1_cat[:, j : j + 1], re_b, im_b, pad_b)
            m2_chunks.append(m2)
        m2_cat = torch.cat(m2_chunks, dim=1)  # (b, Fa*C*Fb, H/p1, W/p1)
        if pool_final > 1:
            m2_cat = F.avg_pool2d(m2_cat, pool_final)
        order2[i : i + batch] = m2_cat.cpu().numpy()
    return order1, order2
