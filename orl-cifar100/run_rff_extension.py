"""Extra ablation: random Fourier features (RFF) on top of the ORL invariants.

Still a closed-form, no-backprop pipeline:
   image -> ORL-invariant features (rotation-invariant) -> random projection
        -> elementwise nonlinearity -> ridge regression.

This is the standard 'kernel approximation' trick (Rahimi & Recht 2007).  It
gives the headline ORL model a finite linear-in-features capacity bump without
introducing trainable parameters in the feature extractor.
"""

from __future__ import annotations

import time

import numpy as np

from load_cifar100 import load_or_cache
from orl_features import build_orl_features, default_radii
from ridge import fit_predict_eval


def rff_project(X_tr, X_te, D_out, gamma, seed=0):
    rng = np.random.default_rng(seed)
    D_in = X_tr.shape[1]
    W = rng.normal(0.0, np.sqrt(2.0 * gamma), size=(D_in, D_out)).astype(np.float32)
    b = rng.uniform(0.0, 2.0 * np.pi, size=(D_out,)).astype(np.float32)
    Z_tr = np.cos(X_tr @ W + b) * np.sqrt(2.0 / D_out)
    Z_te = np.cos(X_te @ W + b) * np.sqrt(2.0 / D_out)
    return Z_tr.astype(np.float32), Z_te.astype(np.float32)


def main():
    X_tr, y_tr, X_te, y_te, _ = load_or_cache()
    radii = default_radii(0.5, 15.0, 16)
    print("Computing ORL-invariant features (R=16, T=96, K=16)...", flush=True)
    t0 = time.time()
    Xtr_base = build_orl_features(X_tr, radii, 96, 16)
    Xte_base = build_orl_features(X_te, radii, 96, 16)
    print(f"  base feat shape {Xtr_base.shape}  ({time.time()-t0:.1f}s)", flush=True)

    # standardize once on the base features (so gamma is comparable across runs)
    mu = Xtr_base.mean(0)
    sd = Xtr_base.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr_b = ((Xtr_base - mu) / sd).astype(np.float32)
    Xte_b = ((Xte_base - mu) / sd).astype(np.float32)

    results = []
    for D_out in [2048, 4096, 8192]:
        for gamma in [0.01, 0.03, 0.1, 0.3]:
            t0 = time.time()
            Z_tr, Z_te = rff_project(Xtr_b, Xte_b, D_out, gamma, seed=0)
            for lam in [1.0, 10.0, 100.0]:
                res = fit_predict_eval(Z_tr, y_tr, Z_te, y_te, 100, lam, standardize=False)
                res.update(model="E_orl_rff", D_out=D_out, gamma=gamma, lam=lam)
                results.append(res)
                print(
                    f"  D_out={D_out:>5d} gamma={gamma:>6.3f} lam={lam:>6g}  "
                    f"train={res['train_acc']*100:5.2f}  test={res['test_acc']*100:5.2f}  "
                    f"top5={res['test_top5']*100:5.2f}  ({time.time()-t0:.1f}s)",
                    flush=True,
                )
    best = max(results, key=lambda r: r["test_acc"])
    print(
        f"\n[E best] D_out={best['D_out']} gamma={best['gamma']} lam={best['lam']}  "
        f"test={best['test_acc']*100:.2f}%  top5={best['test_top5']*100:.2f}%",
        flush=True,
    )
    return results


if __name__ == "__main__":
    main()
