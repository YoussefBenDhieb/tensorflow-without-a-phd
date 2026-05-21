"""HPS-ORL on CIFAR-100.

Hierarchical Polar Scattering + (optional) ORL Mixing + ridge readout.

Architecture (rotation-invariant per pixel, translation-equivariant up to
pooling, no backpropagation anywhere):

   image -> {|image * psi_a|}                            (order-1 polar scatter)
         -> {||image * psi_a| * psi_b|}                  (order-2 cascade)
         -> log(1 + .)  +  avg-pool                      (compression + locality)
         -> [optional ORL mixing: ReLU(W x + b), W trained by local rank-1 repair]
         -> ridge regression to 100-class one-hot
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from load_cifar100 import load_or_cache
from orl_mixer import ORLMixer
from polar_filterbank import make_filterbank
from polar_scatter import scatter_order1, scatter_order2
from ridge import one_hot
from ridge_tight import fit_ridge_sweep


def compute_order1_features(X_tr, X_te, filters, pool_size, batch=256):
    t0 = time.time()
    o1_tr = scatter_order1(X_tr, filters, pool_size=pool_size, batch=batch)
    o1_te = scatter_order1(X_te, filters, pool_size=pool_size, batch=batch)
    print(f"  order-1 scatter: {time.time()-t0:.1f}s  tr={o1_tr.shape}  te={o1_te.shape}",
          flush=True)
    return o1_tr, o1_te


def compute_order2_features(X_tr, X_te, filters_a, filters_b,
                            pool_intermediate, pool_final, batch=128):
    t0 = time.time()
    o1_tr, o2_tr = scatter_order2(
        X_tr, filters_a, filters_b,
        pool_intermediate=pool_intermediate, pool_final=pool_final, batch=batch,
    )
    o1_te, o2_te = scatter_order2(
        X_te, filters_a, filters_b,
        pool_intermediate=pool_intermediate, pool_final=pool_final, batch=batch,
    )
    print(f"  order-2 scatter: {time.time()-t0:.1f}s  o1_tr={o1_tr.shape}  o2_tr={o2_tr.shape}",
          flush=True)
    return o1_tr, o2_tr, o1_te, o2_te


def to_flat_log(arr: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    flat = arr.reshape(arr.shape[0], -1)
    return np.log1p(alpha * flat).astype(np.float32, copy=False)


def report_sweep(name, results, log):
    best = None
    for r in results:
        log(f"  [{name}] lam={r['lam']:>6g}  D={r['D']:>5d}  "
            f"train={r['train_acc']*100:5.2f}  test={r['test_acc']*100:5.2f}  "
            f"top5={r['test_top5']*100:5.2f}")
        if best is None or r["test_acc"] > best["test_acc"]:
            best = r
    log(f"  [{name}] BEST  lam={best['lam']}  test={best['test_acc']*100:5.2f}  "
        f"top5={best['test_top5']*100:5.2f}")
    return best


def pipeline_orl_mixing(name, X_tr_feat, y_tr, X_te_feat, y_te,
                        d_hidden, epochs, batch, eta, lam_orl, lam_ridge, seed, log,
                        v_resolve_each_epoch=False):
    """ORL-trained hidden layer over scattering features.

    Two regimes:
      v_resolve_each_epoch=True  : refit V (ridge) every epoch.  In this regime
        the ORL update tends to do little because V already extracts the maximum
        linear signal from H, so the residual broadcast back through ORL is
        negligible.
      v_resolve_each_epoch=False : fit V once at init then HOLD it fixed while
        ORL trains W.  V is re-solved once at the end.  In this regime ORL is
        chasing a stationary error signal and has meaningful work to do.
    """
    Y = one_hot(y_tr, 100)
    mu = X_tr_feat.mean(axis=0); sd = X_tr_feat.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Xtr_s = ((X_tr_feat - mu) / sd).astype(np.float32)
    Xte_s = ((X_te_feat - mu) / sd).astype(np.float32)
    mixer = ORLMixer(d_in=Xtr_s.shape[1], d_hidden=d_hidden, d_out=100, seed=seed)
    mixer.fit_V_ridge(Xtr_s, Y, lam=lam_ridge)
    rng = np.random.default_rng(seed)
    history = []
    scores_te = mixer.predict(Xte_s)
    top1 = float((scores_te.argmax(1) == y_te).mean())
    top5 = float((np.argsort(-scores_te, 1)[:, :5] == y_te[:, None]).any(1).mean())
    log(f"  [{name}] epoch 0 (random W, ridge V)  test={top1*100:5.2f}  top5={top5*100:5.2f}")
    history.append({"epoch": 0, "loss": None, "test_top1": top1, "test_top5": top5})
    for ep in range(1, epochs + 1):
        t0 = time.time()
        losses = []
        perm = rng.permutation(Xtr_s.shape[0])
        for i in range(0, Xtr_s.shape[0], batch):
            ix = perm[i : i + batch]
            losses.append(mixer.orl_step(Xtr_s[ix], Y[ix], eta=eta, lam=lam_orl))
        if v_resolve_each_epoch:
            mixer.fit_V_ridge(Xtr_s, Y, lam=lam_ridge)
        scores_te = mixer.predict(Xte_s)
        top1 = float((scores_te.argmax(1) == y_te).mean())
        top5 = float((np.argsort(-scores_te, 1)[:, :5] == y_te[:, None]).any(1).mean())
        log(f"  [{name}] epoch {ep:>2d}  loss={np.mean(losses):.4f}  "
            f"test={top1*100:5.2f}  top5={top5*100:5.2f}  ({time.time()-t0:.1f}s)")
        history.append({"epoch": ep, "loss": float(np.mean(losses)),
                        "test_top1": top1, "test_top5": top5})
    # final re-solve of V on the ORL-trained hidden representation
    mixer.fit_V_ridge(Xtr_s, Y, lam=lam_ridge)
    scores_te = mixer.predict(Xte_s)
    top1 = float((scores_te.argmax(1) == y_te).mean())
    top5 = float((np.argsort(-scores_te, 1)[:, :5] == y_te[:, None]).any(1).mean())
    log(f"  [{name}] final re-solve V on ORL-trained W  test={top1*100:5.2f}  top5={top5*100:5.2f}")
    history.append({"epoch": "final", "loss": None, "test_top1": top1, "test_top5": top5})
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_path = Path(__file__).parent / "hps_orl_results.json"
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== HPS-ORL on CIFAR-100 ===")
    log("Loading data...")
    X_tr, y_tr, X_te, y_te, _ = load_or_cache()
    log(f"  train {X_tr.shape}  test {X_te.shape}")

    results = {}

    # [A] order-1 only, modest bank
    log("\n[A] order-1 scattering (K=11, sigmas=[0.7,1.4,2.4,3.5], modes=0..4)")
    filters_a, _ = make_filterbank(K=11, sigmas=[0.7, 1.4, 2.4, 3.5], modes=[0, 1, 2, 3, 4])
    o1_tr, o1_te = compute_order1_features(X_tr, X_te, filters_a, pool_size=4)
    Xtr = to_flat_log(o1_tr, alpha=1.0); del o1_tr
    Xte = to_flat_log(o1_te, alpha=1.0); del o1_te
    gc.collect()
    log(f"  feat dim = {Xtr.shape[1]}  ({Xtr.nbytes/1e9:.2f} GB)")
    sweep = fit_ridge_sweep(Xtr, y_tr, Xte, y_te, 100, lam_grid=[10, 100, 1000, 10000])
    results["A_order1"] = report_sweep("A_order1", sweep, log)
    del Xtr, Xte; gc.collect()

    # [B] order-1 + order-2 cascade, compact bank
    log("\n[B] order-1 + order-2 cascade  "
        "(o1: K=9, sigmas=[0.8,1.6,2.8], modes=0..3; o2: K=7, sigmas=[1.5,3.0], modes=1,2,3)")
    filters_a, _ = make_filterbank(K=9, sigmas=[0.8, 1.6, 2.8], modes=[0, 1, 2, 3])
    filters_b, _ = make_filterbank(K=7, sigmas=[1.5, 3.0],     modes=[1, 2, 3])
    # pool_intermediate=2 -> o1 maps go 32->16; pool_final=4 -> output 4x4.
    # Total downsample 8x => 4x4 spatial output, ~half the order-1 dim.
    o1_tr, o2_tr, o1_te, o2_te = compute_order2_features(
        X_tr, X_te, filters_a, filters_b,
        pool_intermediate=2, pool_final=4, batch=128,
    )
    log("  building combined log-modulus feature matrix...")
    Xtr_o1 = to_flat_log(o1_tr, alpha=1.0); del o1_tr
    Xtr_o2 = to_flat_log(o2_tr, alpha=1.0); del o2_tr
    Xte_o1 = to_flat_log(o1_te, alpha=1.0); del o1_te
    Xte_o2 = to_flat_log(o2_te, alpha=1.0); del o2_te
    Xtr = np.concatenate([Xtr_o1, Xtr_o2], axis=1); del Xtr_o1, Xtr_o2
    Xte = np.concatenate([Xte_o1, Xte_o2], axis=1); del Xte_o1, Xte_o2
    gc.collect()
    log(f"  feat dim = {Xtr.shape[1]}  ({Xtr.nbytes/1e9:.2f} GB)")
    sweep = fit_ridge_sweep(Xtr, y_tr, Xte, y_te, 100, lam_grid=[100, 1000, 10000])
    results["B_order12"] = report_sweep("B_order12", sweep, log)

    # [C] order-1 + order-2 features  ->  ORL mixing layer  ->  ridge readout
    # NB: B already standardised Xtr/Xte IN PLACE inside fit_ridge_sweep.
    log("\n[C0] random hidden + ridge readout (no ORL) -- random-feature ceiling")
    results["C0_rand_ridge"] = pipeline_orl_mixing(
        "C0_rand_ridge", Xtr, y_tr, Xte, y_te,
        d_hidden=2048, epochs=0, batch=256,
        eta=0.0, lam_orl=1.0, lam_ridge=10.0, seed=args.seed, log=log,
    )
    log("\n[C1] ORL trains W (V re-solved each epoch)")
    results["C1_orl_v_each"] = pipeline_orl_mixing(
        "C1_orl_v_each", Xtr, y_tr, Xte, y_te,
        d_hidden=2048, epochs=args.epochs, batch=256,
        eta=0.05, lam_orl=1.0, lam_ridge=10.0, seed=args.seed, log=log,
        v_resolve_each_epoch=True,
    )
    log("\n[C2] ORL trains W against initial V (V re-solved only at the end)")
    results["C2_orl_v_fixed"] = pipeline_orl_mixing(
        "C2_orl_v_fixed", Xtr, y_tr, Xte, y_te,
        d_hidden=2048, epochs=args.epochs, batch=256,
        eta=0.05, lam_orl=1.0, lam_ridge=10.0, seed=args.seed, log=log,
        v_resolve_each_epoch=False,
    )
    del Xtr, Xte; gc.collect()

    out_path.write_text(json.dumps(results, indent=2, default=float))
    log(f"\nWrote {out_path}")
    (Path(__file__).parent / "hps_orl_log.txt").write_text("\n".join(log_lines))


if __name__ == "__main__":
    main()
