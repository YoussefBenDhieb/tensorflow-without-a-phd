"""Real-valued ORL mixing layer trained by the local rank-1 repair rule.

Architecture: a single hidden layer
    h = phi(W x + b)
    y_hat = V h + c

V (and c) are solved in closed form by ridge regression once W is trained.
W is trained with the ORL local-repair rule, with the output mismatch
broadcast through a fixed random feedback matrix B:

    E   = y_one_hot - y_hat
    Q   = B  @  E                          (B fixed-random, no transpose)
    dW  = eta * Q * x^T  / (||x||^2 + lam) (rank-1 outer product per sample)

This is the real-valued analog of the per-mode ORL update used in Part 2.
It is what lets the ORL rule contribute on top of the (rotation-invariant,
already-real) polar scattering features.
"""

from __future__ import annotations

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


class ORLMixer:
    def __init__(self, d_in: int, d_hidden: int, d_out: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        sd = 1.0 / np.sqrt(d_in)
        self.W = rng.normal(0.0, sd, (d_hidden, d_in)).astype(np.float32)
        self.b = np.zeros((d_hidden,), dtype=np.float32)
        # Fixed random feedback B: (d_hidden, d_out)
        sb = 1.0 / np.sqrt(d_out)
        self.B = rng.normal(0.0, sb, (d_hidden, d_out)).astype(np.float32)
        # V solved by ridge later
        self.V = np.zeros((d_hidden + 1, d_out), dtype=np.float32)

    def hidden(self, X: np.ndarray) -> np.ndarray:
        return relu(X @ self.W.T + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        H = self.hidden(X)
        H_aug = np.concatenate([H, np.ones((H.shape[0], 1), dtype=np.float32)], axis=1)
        return H_aug @ self.V

    def fit_V_ridge(self, X: np.ndarray, Y: np.ndarray, lam: float):
        H = self.hidden(X)
        H_aug = np.concatenate([H, np.ones((H.shape[0], 1), dtype=np.float32)], axis=1)
        D = H_aug.shape[1]
        reg = lam * np.eye(D, dtype=np.float32)
        reg[-1, -1] = 0.0
        self.V = np.linalg.solve(H_aug.T @ H_aug + reg, H_aug.T @ Y).astype(np.float32)

    def orl_step(self, X: np.ndarray, Y: np.ndarray, eta: float, lam: float) -> float:
        """One Orbital Resonance Learning update of W (V is held fixed -- it
        gets re-solved by ridge between epochs)."""
        B = X.shape[0]
        # forward
        Z = X @ self.W.T + self.b      # (B, d_h) pre-activation
        H = np.maximum(Z, 0.0)         # (B, d_h)
        H_aug = np.concatenate([H, np.ones((B, 1), dtype=np.float32)], axis=1)
        Y_hat = H_aug @ self.V         # (B, d_out)
        E = (Y - Y_hat).astype(np.float32)
        loss = float(np.mean(E * E))
        # Phase-conjugate feedback broadcast: Q = E @ B^T
        Q = E @ self.B.T               # (B, d_h)
        # Gate by activation pattern: only update hidden units that fired.
        active = (Z > 0.0).astype(np.float32)
        Q = Q * active
        # Normalised rank-1 outer product, averaged over batch.
        x_n2 = np.sum(X * X, axis=1, keepdims=True) + lam   # (B, 1)
        Q_normed = Q / x_n2
        dW = (Q_normed.T @ X) / B       # (d_h, d_in)
        self.W = self.W + (eta * dW).astype(np.float32)
        # Bias: average correction wave directly
        self.b = self.b + (eta * Q.mean(axis=0)).astype(np.float32)
        return loss
