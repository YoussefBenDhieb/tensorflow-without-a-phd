"""Closed-form multinomial ridge regression with one-hot targets.

Solves:  W = argmin_W  || X W - Y ||_F^2  +  lambda || W ||_F^2
         W = (X^T X + lambda I)^{-1} X^T Y

Predictions are the argmax of (X_test - mean) @ scale @ W (whitening optional).
"""

from __future__ import annotations

import numpy as np


def one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((y.shape[0], n_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def standardize_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd).astype(np.float32)


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """X: (N, D) float32.  Y: (N, K) float32.  lam: ridge strength.

    Adds an explicit bias column to X for an intercept that is not penalized
    (achieved by appending a column of ones and using the same lam on it, which
    has negligible effect at the scales used here).
    """
    N, D = X.shape
    X_aug = np.concatenate([X, np.ones((N, 1), dtype=X.dtype)], axis=1)
    XtX = X_aug.T @ X_aug
    XtY = X_aug.T @ Y
    reg = lam * np.eye(D + 1, dtype=X.dtype)
    reg[-1, -1] = 0.0  # don't penalize bias
    W = np.linalg.solve(XtX + reg, XtY)
    return W  # (D+1, K)


def predict_ridge(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    N = X.shape[0]
    X_aug = np.concatenate([X, np.ones((N, 1), dtype=X.dtype)], axis=1)
    return X_aug @ W


def fit_predict_eval(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    lam: float,
    standardize: bool = True,
) -> dict:
    if standardize:
        mu, sd = standardize_fit(X_tr)
        X_tr_s = standardize_apply(X_tr, mu, sd)
        X_te_s = standardize_apply(X_te, mu, sd)
    else:
        X_tr_s, X_te_s = X_tr, X_te
    Y = one_hot(y_tr, n_classes)
    W = fit_ridge(X_tr_s, Y, lam)
    scores_tr = predict_ridge(X_tr_s, W)
    scores_te = predict_ridge(X_te_s, W)
    pred_tr = scores_tr.argmax(axis=1)
    pred_te = scores_te.argmax(axis=1)
    return {
        "train_acc": float((pred_tr == y_tr).mean()),
        "test_acc": float((pred_te == y_te).mean()),
        "test_top5": float(
            (np.argsort(-scores_te, axis=1)[:, :5] == y_te[:, None]).any(axis=1).mean()
        ),
        "D": int(X_tr.shape[1]),
        "lam": float(lam),
    }
