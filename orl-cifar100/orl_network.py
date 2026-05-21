"""Multi-layer Orbital Resonance Learning network.

Architecture (per-mode complex operators):

  a_{0,m}                          input mode-m activation (complex)
  z_{ell+1,m} = H_{ell,m} a_{ell,m}
  a_{ell+1,m} = phi(z_{ell+1,m})   phase-preserving modReLU (no mode mixing)
  O_m = a_{L,m}                    output mode-m code

Each mode m is processed by its own complex matrix H_{ell,m} : C^{d_in} -> C^{d_out}.
There is no mixing between modes -- the rotation equivariance of the input is
preserved exactly through every layer.

Training rule (Orbital Resonance Learning, no backprop):

  1. Forward pass.
  2. Wave mismatch:        E_m = S_{y,m} - O_m
  3. Phase-conjugate feedback (fixed random matrices B_{ell,m}):
                           Q_{ell,m} = B_{ell,m} E_m            for ell < L-1
                           Q_{L-1,m} = E_m                       (terminal layer)
  4. Local rank-1 repair (per layer, per mode, normalized):
                           Delta H_{ell,m} = eta * Q_{ell,m} a_{ell,m}^H
                                             / (||a_{ell,m}||^2 + lambda)

No chain rule, no autograd, no gradient tape.  Each layer's update needs only
its own input activation and its own correction wave -- updates across layers
are independent and could run in parallel.

Optional "resonance gate" multiplies each per-mode update by the coherence
between Q and a, suppressing updates where the correction wave and activation
are out of phase.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def modrelu(z: np.ndarray, tau: float = 0.05) -> np.ndarray:
    """Phase-preserving soft-thresholding nonlinearity.

    out = z * max(|z| - tau, 0) / |z|

    Magnitudes below tau are zeroed; phases are kept exactly, so the layer
    remains rotation-equivariant (rotating input by alpha multiplies every
    mode-m channel by exp(-i m alpha), and modrelu commutes with that phase).
    """
    mag = np.abs(z)
    keep = np.maximum(mag - tau, 0.0)
    safe = np.where(mag > 1e-12, mag, 1.0)
    return (z * (keep / safe).astype(z.real.dtype)).astype(z.dtype)


@dataclass
class OrbitalLayer:
    """Per-mode complex operator H: H[m] : C^{d_in} -> C^{d_out}."""
    H: np.ndarray   # shape (M, d_out, d_in), complex64

    @classmethod
    def init(cls, M: int, d_in: int, d_out: int, rng: np.random.Generator,
             scale: float | None = None):
        if scale is None:
            scale = 1.0 / np.sqrt(d_in)
        # Complex normal: re ~ N(0, scale^2/2), im ~ N(0, scale^2/2)
        s = scale / np.sqrt(2.0)
        re = rng.normal(0.0, s, (M, d_out, d_in))
        im = rng.normal(0.0, s, (M, d_out, d_in))
        return cls(H=(re + 1j * im).astype(np.complex64))

    def forward(self, a: np.ndarray) -> np.ndarray:
        # a: (B, M, d_in) -> z: (B, M, d_out)
        return np.einsum("moi,bmi->bmo", self.H, a, optimize=True)


class ORLNetwork:
    """Multi-layer orbital network trained by Orbital Resonance Learning."""

    def __init__(
        self,
        modes: int,
        dims: list[int],
        n_classes: int,
        seed: int = 0,
        tau: float = 0.05,
        target_scale: float = 1.0,
        use_modrelu: bool = True,
    ):
        if len(dims) < 2:
            raise ValueError("need at least input + output dim")
        self.modes = modes
        self.dims = dims
        self.tau = tau
        self.use_modrelu = use_modrelu
        rng = np.random.default_rng(seed)
        self.layers: list[OrbitalLayer] = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            self.layers.append(OrbitalLayer.init(modes, d_in, d_out, rng))
        # Fixed random phase-conjugate feedback B[ell]: (M, dims[ell+1], dims[-1])
        # Q[ell] = B[ell] @ E (with E shape (B, M, d_final)).
        self.B: list[np.ndarray] = []
        d_final = dims[-1]
        for ell in range(len(self.layers) - 1):
            d_hidden = dims[ell + 1]
            s = 1.0 / np.sqrt(d_final)
            re = rng.normal(0.0, s / np.sqrt(2.0), (modes, d_hidden, d_final))
            im = rng.normal(0.0, s / np.sqrt(2.0), (modes, d_hidden, d_final))
            self.B.append((re + 1j * im).astype(np.complex64))
        # Target wave-codes: per class, per mode, complex unit vector in C^{d_final}.
        re = rng.normal(0.0, 1.0 / np.sqrt(2.0), (n_classes, modes, d_final))
        im = rng.normal(0.0, 1.0 / np.sqrt(2.0), (n_classes, modes, d_final))
        codes = (re + 1j * im).astype(np.complex64)
        # normalize each (class, mode) code to unit norm, then rescale globally
        norms = np.linalg.norm(codes, axis=-1, keepdims=True) + 1e-8
        codes = codes / norms
        self.target_codes = (codes * target_scale).astype(np.complex64)

    # ----- forward -----
    def forward(self, a0: np.ndarray):
        """a0: (B, M, d_0) complex.  Returns (activations, z_pre)."""
        activations = [a0]
        z_pre = []
        a = a0
        n_layers = len(self.layers)
        for ell, layer in enumerate(self.layers):
            z = layer.forward(a)
            z_pre.append(z)
            if ell < n_layers - 1 and self.use_modrelu:
                a = modrelu(z, self.tau)
            else:
                a = z  # output: no nonlinearity
            activations.append(a)
        return activations, z_pre

    # ----- prediction -----
    def predict_scores(self, a0: np.ndarray, batch: int = 1024) -> np.ndarray:
        N = a0.shape[0]
        K = self.target_codes.shape[0]
        out = np.empty((N, K), dtype=np.float32)
        for i in range(0, N, batch):
            chunk = a0[i:i + batch]
            acts, _ = self.forward(chunk)
            O = acts[-1]  # (b, M, d_final)
            # score[b, k] = sum_m Re < O[b,m,:], S[k,m,:] >
            sc = np.einsum("bmd,kmd->bk", O, np.conj(self.target_codes))
            out[i:i + batch] = sc.real.astype(np.float32)
        return out

    def accuracy(self, a0: np.ndarray, y: np.ndarray, batch: int = 1024) -> tuple[float, float]:
        scores = self.predict_scores(a0, batch=batch)
        pred = scores.argmax(axis=1)
        top1 = float((pred == y).mean())
        top5_mask = (np.argsort(-scores, axis=1)[:, :5] == y[:, None]).any(axis=1)
        return top1, float(top5_mask.mean())

    # ----- ORL training step -----
    def orl_step(
        self,
        a0: np.ndarray,
        y: np.ndarray,
        eta: float,
        lam: float = 1.0,
        resonance_gate: bool = False,
    ) -> float:
        """One Orbital Resonance Learning update from a batch."""
        B = a0.shape[0]
        activations, _ = self.forward(a0)
        O = activations[-1]                          # (B, M, d_final)
        S_y = self.target_codes[y]                   # (B, M, d_final)
        E = (S_y - O).astype(np.complex64)
        loss = float(np.mean(np.abs(E) ** 2))
        n_layers = len(self.layers)
        for ell in range(n_layers):
            # correction wave Q at the OUTPUT of layer ell (= input to layer ell+1)
            if ell == n_layers - 1:
                Q = E                                # terminal: correction = mismatch
            else:
                # B[ell]: (M, dims[ell+1], d_final)
                Q = np.einsum("mhd,bmd->bmh", self.B[ell], E, optimize=True)
            a_in = activations[ell]                  # (B, M, dims[ell])
            # per-sample, per-mode normalization
            a_n2 = np.sum((a_in.conj() * a_in).real, axis=-1, keepdims=True) + lam
            Q_normed = Q / a_n2.astype(Q.real.dtype)
            if resonance_gate:
                # coherence rho per (sample, mode)
                num = np.abs(np.sum(Q.conj() * a_in, axis=-1))
                den = (np.linalg.norm(Q, axis=-1) * np.linalg.norm(a_in, axis=-1)) + 1e-8
                rho = (num / den).astype(np.float32)        # (B, M)
                Q_normed = Q_normed * rho[..., None]
            # rank-1 outer product summed over batch:  dH[m, o, i] = sum_b Q[b,m,o] * conj(a_in[b,m,i])
            dH = np.einsum("bmo,bmi->moi", Q_normed, a_in.conj(), optimize=True) / B
            self.layers[ell].H = (self.layers[ell].H + (eta * dH).astype(np.complex64))
        return loss
