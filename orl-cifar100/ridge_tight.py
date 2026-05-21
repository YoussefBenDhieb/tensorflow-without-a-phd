"""Memory-tight ridge regression for big-D problems.

The standard fit (build X_aug, X_aug.T @ X_aug, then solve) materialises three
copies of the (N, D) feature matrix during a single call, which is fatal at
D = 16 k and N = 50 k.  This module:

  - standardises in place (no extra copy),
  - never builds an X_aug column-augmented matrix; bias is handled by
    centering Y once and adding the class-prior intercept at predict time,
  - computes X^T X once, then solves each lambda by Cholesky reuse.
"""

from __future__ import annotations

import numpy as np


def _standardize_inplace(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardise X in place; return (mu, sd) so the same transform can be
    applied to a held-out matrix.  X must be float32 and contiguous."""
    mu = X.mean(axis=0)
    X -= mu
    sd = np.sqrt((X * X).mean(axis=0))
    sd[sd < 1e-8] = 1.0
    X /= sd
    return mu.astype(np.float32), sd.astype(np.float32)


def fit_ridge_sweep(
    X_tr: np.ndarray,        # (N, D) float32; standardised IN PLACE.
    y_tr: np.ndarray,
    X_te: np.ndarray,        # (M, D) float32; STANDARDISED IN PLACE with X_tr stats.
    y_te: np.ndarray,
    n_classes: int,
    lam_grid,
):
    """Standardise X_tr and X_te in place (using X_tr statistics), build
    X^T X once, solve a Cholesky for each lam.  Returns one result per lam."""
    N, D = X_tr.shape
    mu, sd = _standardize_inplace(X_tr)
    # apply the same transform to X_te in place
    X_te -= mu
    X_te /= sd
    Y = np.zeros((N, n_classes), dtype=np.float32)
    Y[np.arange(N), y_tr] = 1.0
    y_mean = Y.mean(axis=0).astype(np.float32)
    Y -= y_mean[None, :]
    # Compute Gram and projection.
    XtX = X_tr.T @ X_tr           # (D, D) float32
    XtY = X_tr.T @ Y              # (D, K)
    # Score caches: project X once.
    # Predictions:  X @ W + y_mean  where W = (XtX + lam I)^{-1} XtY
    eye_D = np.eye(D, dtype=np.float32)
    results = []
    for lam in lam_grid:
        # Solve via Cholesky.  Use scipy if available for cho_solve.
        A = XtX + lam * eye_D
        try:
            from scipy.linalg import cho_factor, cho_solve
            c, low = cho_factor(A, overwrite_a=True, lower=True, check_finite=False)
            W = cho_solve((c, low), XtY, overwrite_b=False, check_finite=False)
        except Exception:
            W = np.linalg.solve(A, XtY)
        scores_te = X_te @ W + y_mean[None, :]
        scores_tr = X_tr @ W + y_mean[None, :]
        pred_tr = scores_tr.argmax(axis=1)
        pred_te = scores_te.argmax(axis=1)
        results.append({
            "lam": float(lam),
            "D": int(D),
            "train_acc": float((pred_tr == y_tr).mean()),
            "test_acc": float((pred_te == y_te).mean()),
            "test_top5": float(
                (np.argsort(-scores_te, axis=1)[:, :5] == y_te[:, None]).any(axis=1).mean()
            ),
        })
    return results
