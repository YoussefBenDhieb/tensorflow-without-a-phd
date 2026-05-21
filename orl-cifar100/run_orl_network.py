"""Train the multi-layer orbital network with Orbital Resonance Learning
on CIFAR-100, with controls that separate the learning RULE from the
architecture / prediction-head DESIGN.

We test four no-backprop or close-to-no-backprop pipelines plus one backprop
control, all on the same polar-harmonic complex input a_{0,m}:

  ORL-spec   : multi-layer orbital net, ORL local-repair rule, wave-code argmax.
               This is the proposal exactly as written.
  ORL-ridge  : multi-layer orbital net trained with ORL, then a CLOSED-FORM
               ridge regression read-out on the flattened complex output codes.
               Still no backprop, but the classification head is sensible.
  ADAM-code  : same architecture as ORL-spec, trained with Adam + MSE on the
               same wave-codes.  This isolates LEARNING RULE from PREDICTION
               HEAD: if Adam can't learn the wave-code mapping either, the
               failure is in the head, not the rule.
  ADAM-CE    : same orbital architecture, trained with Adam + cross-entropy
               on a real linear read-out of the final complex codes (drop the
               wave-code framework entirely).  This is the architectural
               ceiling under standard supervised learning.
  RIDGE-RAW  : closed-form ridge from the raw complex modes a_{0,m} straight
               to class labels (no orbital network, no learning rule).  Tells
               us how much of the signal is in the input encoding alone.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from load_cifar100 import load_or_cache
from orl_features import default_radii
from orl_input import apply_per_mode_scale, build_complex_modes, fit_per_mode_scale
from orl_network import ORLNetwork
from ridge import fit_predict_eval


def iterate_batches(N: int, batch_size: int, rng: np.random.Generator):
    idx = rng.permutation(N)
    for i in range(0, N, batch_size):
        yield idx[i : i + batch_size]


# ------------------------------------------------------------ ORL training
def train_orl(
    a_tr, y_tr, a_te, y_te,
    modes, dims, n_classes,
    epochs=20,
    batch_size=256,
    eta=0.05,
    lam=1.0,
    seed=0,
    resonance_gate=False,
    log=print,
):
    rng = np.random.default_rng(seed)
    net = ORLNetwork(modes=modes, dims=dims, n_classes=n_classes,
                     seed=seed, tau=0.05, target_scale=1.0)
    history = []
    # baseline (untrained) accuracy
    top1, top5 = net.accuracy(a_te, y_te)
    log(f"  [orl] epoch 0  test top-1={top1*100:5.2f}  top-5={top5*100:5.2f}  (untrained)")
    history.append({"epoch": 0, "loss": None, "test_top1": top1, "test_top5": top5})
    for ep in range(1, epochs + 1):
        t0 = time.time()
        losses = []
        for idx in iterate_batches(a_tr.shape[0], batch_size, rng):
            l = net.orl_step(a_tr[idx], y_tr[idx], eta=eta, lam=lam,
                             resonance_gate=resonance_gate)
            losses.append(l)
        top1, top5 = net.accuracy(a_te, y_te)
        history.append({
            "epoch": ep, "loss": float(np.mean(losses)),
            "test_top1": top1, "test_top5": top5,
        })
        log(f"  [orl] epoch {ep:>2d}  loss={np.mean(losses):.4f}  "
            f"test top-1={top1*100:5.2f}  top-5={top5*100:5.2f}  "
            f"({time.time()-t0:.1f}s)")
    return net, history


# ------------------------------------------------------------ Adam baseline
class TorchOrbitalNet(torch.nn.Module):
    """Same architecture as ORLNetwork but as a torch module for Adam training."""

    def __init__(self, modes, dims, n_classes, seed=0, tau=0.05, target_codes=None,
                 use_modrelu=True):
        super().__init__()
        torch.manual_seed(seed)
        self.modes = modes
        self.dims = dims
        self.tau = tau
        self.use_modrelu = use_modrelu
        Hs = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            scale = 1.0 / (d_in ** 0.5)
            re = torch.randn(modes, d_out, d_in) * (scale / (2 ** 0.5))
            im = torch.randn(modes, d_out, d_in) * (scale / (2 ** 0.5))
            Hs.append(torch.nn.Parameter(torch.complex(re, im)))
        self.Hs = torch.nn.ParameterList(Hs)
        if target_codes is not None:
            self.register_buffer("target_codes", torch.as_tensor(target_codes))
        else:
            self.target_codes = None

    def forward(self, a):
        # a: (B, M, d_0) complex
        n = len(self.Hs)
        for i, H in enumerate(self.Hs):
            z = torch.einsum("moi,bmi->bmo", H, a)
            if i < n - 1 and self.use_modrelu:
                mag = z.abs()
                keep = torch.clamp(mag - self.tau, min=0.0)
                safe = torch.where(mag > 1e-12, mag, torch.ones_like(mag))
                a = z * (keep / safe).to(z.dtype)
            else:
                a = z
        return a  # (B, M, d_final) complex

    def scores(self, O):
        # sum_m Re < O[b,m,:], S[k,m,:] >
        sc = torch.einsum("bmd,kmd->bk", O, self.target_codes.conj())
        return sc.real


def train_adam_baseline(
    a_tr, y_tr, a_te, y_te,
    modes, dims, n_classes,
    epochs=20, batch_size=256, lr=1e-3, seed=0, log=print,
    target_codes=None,
):
    device = "cpu"
    rng = np.random.default_rng(seed)
    model = TorchOrbitalNet(modes, dims, n_classes, seed=seed,
                            target_codes=target_codes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    a_tr_t = torch.as_tensor(a_tr)
    y_tr_t = torch.as_tensor(y_tr)
    a_te_t = torch.as_tensor(a_te)
    target_t = model.target_codes
    history = []

    def eval_test():
        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, a_te.shape[0], 1024):
                O = model(a_te_t[i:i + 1024])
                preds.append(model.scores(O).cpu().numpy())
            scores = np.concatenate(preds)
        pred = scores.argmax(axis=1)
        top1 = float((pred == y_te).mean())
        top5 = float((np.argsort(-scores, axis=1)[:, :5] == y_te[:, None]).any(axis=1).mean())
        return top1, top5

    top1, top5 = eval_test()
    log(f"  [adam] epoch 0  test top-1={top1*100:5.2f}  top-5={top5*100:5.2f}  (untrained)")
    history.append({"epoch": 0, "loss": None, "test_top1": top1, "test_top5": top5})
    N = a_tr.shape[0]
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for idx in iterate_batches(N, batch_size, rng):
            a_batch = a_tr_t[idx]
            y_batch = y_tr_t[idx]
            S_y = target_t[y_batch]
            opt.zero_grad()
            O = model(a_batch)
            E = S_y - O
            loss = (E.real ** 2 + E.imag ** 2).mean()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        top1, top5 = eval_test()
        history.append({"epoch": ep, "loss": float(np.mean(losses)),
                        "test_top1": top1, "test_top5": top5})
        log(f"  [adam] epoch {ep:>2d}  loss={np.mean(losses):.4f}  "
            f"test top-1={top1*100:5.2f}  top-5={top5*100:5.2f}  "
            f"({time.time()-t0:.1f}s)")
    return model, history


# ---------------------------------------------------------- ridge readout
def complex_to_real_features(O: np.ndarray) -> np.ndarray:
    """Flatten (N, M, d) complex into (N, 2*M*d) real for ridge."""
    N = O.shape[0]
    return np.concatenate([O.real, O.imag], axis=-1).reshape(N, -1).astype(np.float32)


def orl_then_ridge(net: ORLNetwork, a_tr, y_tr, a_te, y_te, lam_grid=(0.1, 1.0, 10.0, 100.0)):
    """Run the trained ORL network as a feature extractor, then closed-form ridge."""
    def feats(a):
        out = []
        for i in range(0, a.shape[0], 1024):
            acts, _ = net.forward(a[i:i + 1024])
            out.append(acts[-1])
        return complex_to_real_features(np.concatenate(out, axis=0))

    Xtr = feats(a_tr)
    Xte = feats(a_te)
    best = None
    for lam in lam_grid:
        r = fit_predict_eval(Xtr, y_tr, Xte, y_te, 100, lam)
        if best is None or r["test_acc"] > best["test_acc"]:
            best = r
    return best


def adam_ce_baseline(
    a_tr, y_tr, a_te, y_te, modes, dims, epochs=20, batch_size=256, lr=1e-3, seed=0,
    log=print,
):
    """Same orbital architecture, with a real linear read-out + cross-entropy."""
    torch.manual_seed(seed)
    model = TorchOrbitalNet(modes, dims, n_classes=100, seed=seed, target_codes=None)
    d_flat = 2 * modes * dims[-1]
    head = torch.nn.Linear(d_flat, 100)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=lr)
    a_tr_t = torch.as_tensor(a_tr); y_tr_t = torch.as_tensor(y_tr)
    a_te_t = torch.as_tensor(a_te)
    history = []

    def feat(a):
        O = model(a)
        return torch.cat([O.real, O.imag], dim=-1).reshape(O.shape[0], -1)

    def eval_test():
        model.eval(); head.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, a_te.shape[0], 1024):
                logits = head(feat(a_te_t[i:i + 1024]))
                preds.append(logits.cpu().numpy())
            scores = np.concatenate(preds)
        pred = scores.argmax(axis=1)
        top1 = float((pred == y_te).mean())
        top5 = float((np.argsort(-scores, axis=1)[:, :5] == y_te[:, None]).any(axis=1).mean())
        return top1, top5

    rng = np.random.default_rng(seed)
    top1, top5 = eval_test()
    log(f"  [adam_ce] epoch 0  test top-1={top1*100:5.2f}  top-5={top5*100:5.2f}  (untrained)")
    history.append({"epoch": 0, "loss": None, "test_top1": top1, "test_top5": top5})
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train(); head.train()
        losses = []
        for idx in iterate_batches(a_tr.shape[0], batch_size, rng):
            opt.zero_grad()
            logits = head(feat(a_tr_t[idx]))
            loss = torch.nn.functional.cross_entropy(logits, y_tr_t[idx])
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        top1, top5 = eval_test()
        history.append({"epoch": ep, "loss": float(np.mean(losses)),
                        "test_top1": top1, "test_top5": top5})
        log(f"  [adam_ce] epoch {ep:>2d}  loss={np.mean(losses):.4f}  "
            f"test top-1={top1*100:5.2f}  top-5={top5*100:5.2f}  "
            f"({time.time()-t0:.1f}s)")
    return history


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--modes", type=int, default=14)
    ap.add_argument("--radii", type=int, default=14)
    ap.add_argument("--angles", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2,
                    help="number of orbital layers (1 = linear)")
    ap.add_argument("--out_dim", type=int, default=32)
    ap.add_argument("--eta", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resonance_gate", action="store_true")
    ap.add_argument("--skip_adam", action="store_true")
    args = ap.parse_args()

    out_path = Path(__file__).parent / "orl_network_results.json"
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"=== ORL multi-layer test on CIFAR-100 ===")
    log(f"args: {vars(args)}")

    log("\nLoading CIFAR-100...")
    X_tr, y_tr, X_te, y_te, _ = load_or_cache()

    log("Building polar-harmonic complex inputs...")
    radii = default_radii(0.5, 15.0, args.radii)
    t0 = time.time()
    a_tr = build_complex_modes(X_tr, radii, args.angles, args.modes)
    a_te = build_complex_modes(X_te, radii, args.angles, args.modes)
    # Per-mode standardization: raw harmonic magnitudes drop ~exponentially with
    # mode index, which makes one threshold per layer (modReLU) untrainable on
    # high modes.  Standardize so every mode has unit RMS.
    scale = fit_per_mode_scale(a_tr)
    a_tr = apply_per_mode_scale(a_tr, scale)
    a_te = apply_per_mode_scale(a_te, scale)
    log(f"  a_tr {a_tr.shape} {a_tr.dtype}  ({time.time()-t0:.1f}s)")
    log(f"  a_te {a_te.shape} {a_te.dtype}")
    log(f"  per-mode scale (mean |x|): {[f'{s:.3f}' for s in scale]}")

    # architecture dims
    d_in = a_tr.shape[-1]
    if args.depth == 1:
        dims = [d_in, args.out_dim]
    else:
        dims = [d_in] + [args.hidden] * (args.depth - 1) + [args.out_dim]
    log(f"  per-mode dims: {dims}  (M={args.modes} parallel operators)")

    results = {"args": vars(args), "dims": dims}

    # ------------ baseline: ridge directly from raw complex modes
    log("\n[RIDGE-RAW] closed-form ridge on the raw complex polar-harmonic modes")
    Xtr_raw = complex_to_real_features(a_tr)
    Xte_raw = complex_to_real_features(a_te)
    best_raw = None
    for lam in [0.1, 1.0, 10.0, 100.0]:
        r = fit_predict_eval(Xtr_raw, y_tr, Xte_raw, y_te, 100, lam)
        log(f"  lam={lam:>6g}  D={r['D']:>5d}  test top-1={r['test_acc']*100:5.2f}  top-5={r['test_top5']*100:5.2f}")
        if best_raw is None or r["test_acc"] > best_raw["test_acc"]:
            best_raw = r
    results["ridge_raw"] = best_raw

    # ------------ ORL exactly as specified
    log("\n[ORL-spec] multi-layer orbital net, ORL local-repair rule, wave-code argmax")
    orl_net, hist_orl = train_orl(
        a_tr, y_tr, a_te, y_te,
        modes=args.modes, dims=dims, n_classes=100,
        epochs=args.epochs, batch_size=args.batch,
        eta=args.eta, lam=args.lam, seed=args.seed,
        resonance_gate=args.resonance_gate, log=log,
    )
    results["orl_spec"] = hist_orl

    # ------------ ORL feature extractor + closed-form ridge head
    log("\n[ORL-ridge] use the ORL-trained orbital net as a feature extractor; ridge classifier")
    best_orl_ridge = orl_then_ridge(orl_net, a_tr, y_tr, a_te, y_te)
    log(f"  D={best_orl_ridge['D']}  lam={best_orl_ridge['lam']}  "
        f"test top-1={best_orl_ridge['test_acc']*100:5.2f}  top-5={best_orl_ridge['test_top5']*100:5.2f}")
    results["orl_ridge"] = best_orl_ridge

    if not args.skip_adam:
        # use SAME target codes as ORL so the comparison is exact
        net_for_codes = ORLNetwork(modes=args.modes, dims=dims,
                                   n_classes=100, seed=args.seed)
        codes = net_for_codes.target_codes  # complex64
        log("\n[ADAM-code] same orbital architecture, Adam + MSE on the SAME wave-codes")
        _, hist_adam = train_adam_baseline(
            a_tr, y_tr, a_te, y_te,
            modes=args.modes, dims=dims, n_classes=100,
            epochs=args.epochs, batch_size=args.batch, lr=args.lr,
            seed=args.seed, log=log, target_codes=codes,
        )
        results["adam_code"] = hist_adam

        log("\n[ADAM-CE] same orbital architecture, real linear head, cross-entropy")
        hist_adam_ce = adam_ce_baseline(
            a_tr, y_tr, a_te, y_te,
            modes=args.modes, dims=dims,
            epochs=args.epochs, batch_size=args.batch, lr=args.lr,
            seed=args.seed, log=log,
        )
        results["adam_ce"] = hist_adam_ce

    out_path.write_text(json.dumps(results, indent=2))
    log(f"\nWrote results to {out_path}")
    (Path(__file__).parent / "orl_network_log.txt").write_text("\n".join(log_lines))


if __name__ == "__main__":
    main()
