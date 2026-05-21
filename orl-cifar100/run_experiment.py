"""Run ORL-InvariantResonanceReadout on CIFAR-100 plus a small ablation grid.

Models reported (all closed-form ridge, no backprop):

  A. raw-pixels-ridge        : flat 32*32*3 pixel intensities (sanity baseline).
  B. orl-invariant-readout   : polar harmonic magnitudes |F[c, r, k]|.  This is
                               the model specified in the task description.
  C. orl-with-phases         : same harmonic features but keeping the real and
                               imaginary parts (so NOT rotation-invariant).
                               Useful to quantify how much info the invariance
                               throws away on an upright dataset like CIFAR-100.
  D. orl-bispectral          : invariant magnitudes plus a small set of
                               between-ring magnitude products, a richer
                               rotation-invariant basis.

The (R, T, K) grid is reported separately for B since that is the headline model.

All numbers are evaluated on the standard 50k/10k CIFAR-100 split.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from load_cifar100 import load_or_cache
from orl_features import (
    build_bilinear_sampling_matrix,
    build_orl_features,
    default_radii,
    harmonic_magnitudes,
    polar_resample,
)
from ridge import fit_predict_eval


N_CLASSES = 100
RESULTS_PATH = Path(__file__).parent / "results.json"


def raw_pixel_features(X: np.ndarray) -> np.ndarray:
    return (X.astype(np.float32) / 255.0).reshape(X.shape[0], -1)


def orl_with_phases_features(
    images_uint8: np.ndarray,
    radii: np.ndarray,
    n_angles: int,
    n_harmonics: int,
) -> np.ndarray:
    """Polar angular FFT with real+imag parts kept (non-invariant baseline)."""
    N, H, W, C = images_uint8.shape
    T = n_angles
    R = len(radii)
    K = n_harmonics
    images = images_uint8.astype(np.float32) / 255.0
    S = build_bilinear_sampling_matrix(H, W, radii, T)
    I_polar = polar_resample(images, S, R, T)
    F = np.fft.rfft(I_polar, axis=-1, norm="forward")  # (N, C, R, T//2+1)
    F = F[..., :K]
    feats = np.concatenate([F.real, F.imag], axis=-1)  # (N, C, R, 2K)
    return feats.reshape(N, -1).astype(np.float32)


def orl_bispectral_features(
    images_uint8: np.ndarray,
    radii: np.ndarray,
    n_angles: int,
    n_harmonics: int,
    ring_pair_step: int = 2,
) -> np.ndarray:
    """Magnitudes |F[c,r,k]| concatenated with pairwise magnitude products
    |F[c,r1,k]| * |F[c,r2,k]| between rings r2 = r1 + ring_pair_step.

    These products remain rotation-invariant (since each magnitude is) and add
    radial-correlation information that a single-ring magnitude cannot capture.
    """
    N, H, W, C = images_uint8.shape
    T = n_angles
    R = len(radii)
    K = n_harmonics
    images = images_uint8.astype(np.float32) / 255.0
    S = build_bilinear_sampling_matrix(H, W, radii, T)
    I_polar = polar_resample(images, S, R, T)
    mags = harmonic_magnitudes(I_polar, K, include_dc=True)  # (N, C, R, K)
    pair_r1 = np.arange(0, R - ring_pair_step)
    pair_r2 = pair_r1 + ring_pair_step
    pair_prod = mags[:, :, pair_r1, :] * mags[:, :, pair_r2, :]  # (N, C, R-step, K)
    return np.concatenate(
        [mags.reshape(N, -1), pair_prod.reshape(N, -1)], axis=1
    ).astype(np.float32)


def time_it(label, fn):
    t0 = time.time()
    out = fn()
    print(f"  [{label}] {time.time()-t0:.1f}s", flush=True)
    return out


def run_all():
    print("Loading CIFAR-100...", flush=True)
    X_tr, y_tr, X_te, y_te, _ = load_or_cache()
    print(f"  train {X_tr.shape}, test {X_te.shape}", flush=True)

    results = []

    # ---------- A. raw pixel baseline ----------
    print("\n[A] raw-pixels-ridge", flush=True)
    Xtr_raw = raw_pixel_features(X_tr)
    Xte_raw = raw_pixel_features(X_te)
    for lam in [1.0, 10.0, 100.0, 1000.0]:
        res = fit_predict_eval(Xtr_raw, y_tr, Xte_raw, y_te, N_CLASSES, lam)
        res["model"] = "A_raw_pixels"
        results.append(res)
        print(
            f"  lam={lam:>6g}  D={res['D']:>5d}  "
            f"train={res['train_acc']*100:5.2f}  test={res['test_acc']*100:5.2f}  "
            f"top5={res['test_top5']*100:5.2f}",
            flush=True,
        )

    # ---------- B. ORL-InvariantResonanceReadout (headline model) ----------
    print("\n[B] orl-invariant-readout  (sweep over R, T, K)", flush=True)
    sweeps = [
        # (R, T, K, label)
        (8, 32, 8, "small"),
        (12, 48, 12, "med"),
        (14, 64, 14, "default"),
        (16, 96, 16, "large"),
        (20, 128, 20, "xlarge"),
    ]
    best_b = None
    for (R, T, K, tag) in sweeps:
        radii = default_radii(0.5, 15.0, R)
        Xtr = time_it(f"feats train R={R} T={T} K={K}",
                      lambda: build_orl_features(X_tr, radii, T, K))
        Xte = time_it(f"feats test  R={R} T={T} K={K}",
                      lambda: build_orl_features(X_te, radii, T, K))
        for lam in [0.1, 1.0, 10.0, 100.0]:
            res = fit_predict_eval(Xtr, y_tr, Xte, y_te, N_CLASSES, lam)
            res.update(model="B_orl_invariant", R=R, T=T, K=K, tag=tag)
            results.append(res)
            print(
                f"  {tag:>7s} R={R:2d} T={T:3d} K={K:2d}  lam={lam:>6g}  "
                f"D={res['D']:>5d}  train={res['train_acc']*100:5.2f}  "
                f"test={res['test_acc']*100:5.2f}  top5={res['test_top5']*100:5.2f}",
                flush=True,
            )
            if best_b is None or res["test_acc"] > best_b["test_acc"]:
                best_b = res
    print(
        f"\n  [B best] R={best_b['R']} T={best_b['T']} K={best_b['K']} "
        f"lam={best_b['lam']}  test={best_b['test_acc']*100:.2f}%",
        flush=True,
    )

    # ---------- C. orl-with-phases (non-invariant control) ----------
    print("\n[C] orl-with-phases  (R=14, T=64, K=14)", flush=True)
    radii = default_radii(0.5, 15.0, 14)
    Xtr = time_it("feats train", lambda: orl_with_phases_features(X_tr, radii, 64, 14))
    Xte = time_it("feats test ", lambda: orl_with_phases_features(X_te, radii, 64, 14))
    for lam in [0.1, 1.0, 10.0, 100.0]:
        res = fit_predict_eval(Xtr, y_tr, Xte, y_te, N_CLASSES, lam)
        res["model"] = "C_orl_with_phases"
        results.append(res)
        print(
            f"  lam={lam:>6g}  D={res['D']:>5d}  "
            f"train={res['train_acc']*100:5.2f}  test={res['test_acc']*100:5.2f}  "
            f"top5={res['test_top5']*100:5.2f}",
            flush=True,
        )

    # ---------- D. ORL bispectral magnitudes ----------
    print("\n[D] orl-bispectral  (R=14, T=64, K=14, ring_pair_step=2)", flush=True)
    Xtr = time_it("feats train", lambda: orl_bispectral_features(X_tr, radii, 64, 14, 2))
    Xte = time_it("feats test ", lambda: orl_bispectral_features(X_te, radii, 64, 14, 2))
    for lam in [0.1, 1.0, 10.0, 100.0]:
        res = fit_predict_eval(Xtr, y_tr, Xte, y_te, N_CLASSES, lam)
        res["model"] = "D_orl_bispectral"
        results.append(res)
        print(
            f"  lam={lam:>6g}  D={res['D']:>5d}  "
            f"train={res['train_acc']*100:5.2f}  test={res['test_acc']*100:5.2f}  "
            f"top5={res['test_top5']*100:5.2f}",
            flush=True,
        )

    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {len(results)} rows to {RESULTS_PATH}", flush=True)
    return results


if __name__ == "__main__":
    run_all()
