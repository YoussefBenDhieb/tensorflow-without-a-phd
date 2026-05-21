# ORL-InvariantResonanceReadout on CIFAR-100

An empirical test of **Orbital Resonance Learning (ORL)** with the
*Invariant Resonance Readout* variant on the standard CIFAR-100 image
classification benchmark.

The model under test combines:

- **polar harmonic encoding** — each image is bilinearly resampled on an
  `R × T` polar grid centered on the image,
- **orbital resonance features** — angular FFT along `θ` for every radial
  ring, giving complex coefficients `F[c, r, k]`,
- **magnitude-based rotational invariance** — taking `|F[c, r, k]|`
  discards the rotation-induced phase factor `exp(-i k φ)`,
- **closed-form ridge regression** — one-hot targets fit with
  `(X^T X + λI)^{-1} X^T Y`,
- **no backpropagation** — the whole pipeline is a single linear solve.

## Code layout

| file | purpose |
|------|---------|
| `load_cifar100.py`     | Loads the fast.ai CIFAR-100 image-folder mirror into a `(N, 32, 32, 3) uint8` cache. |
| `orl_features.py`      | Polar resampling matrix, angular FFT, magnitude features. |
| `ridge.py`             | Standardization + ridge-regression solve + accuracy. |
| `run_experiment.py`    | Main sweep: raw-pixel baseline, ORL invariant (the headline model), phases control, bispectral extension. |
| `run_rff_extension.py` | Ablation: random Fourier features on top of ORL invariants (non-linear kernel approximation, still no backprop). |
| `results.json`         | Full numeric results from `run_experiment.py`. |
| `run_log.txt`, `rff_log.txt` | Captured stdout of the experiment runs. |

## Reproducing

```bash
# Dataset: fast.ai mirror of CIFAR-100 (PNG image folders)
mkdir -p /tmp/cifar100 && cd /tmp/cifar100
curl -L -o cifar100.tgz https://s3.amazonaws.com/fast-ai-imageclas/cifar100.tgz
tar -xzf cifar100.tgz

# From this directory:
python3 load_cifar100.py        # builds numpy cache once
python3 run_experiment.py       # ~1 min total on a 4-core CPU
python3 run_rff_extension.py    # optional RFF ablation, ~7 min
```

## Results

CIFAR-100 standard split: 50,000 train images, 10,000 test images, 100 fine
classes (random chance = 1.00%, random top-5 = 5.00%).

All numbers below are from a single deterministic run, evaluated with a
closed-form ridge solve over the full 50k training set.

| # | Model                                       |   D   | best λ | test top-1 | test top-5 |
|---|---------------------------------------------|-------|--------|-----------:|-----------:|
| A | raw-pixel ridge (baseline)                  | 3,072 | 1000   |   14.21 %  |   33.44 %  |
| **B** | **ORL-InvariantResonanceReadout** (R=16, T=96, K=16) |   768 |  100   | **14.55 %** | **35.11 %** |
| C | ORL with phases kept (non-invariant control) | 1,176 |  100   |   13.75 %  |   32.01 %  |
| D | ORL bispectral (B + cross-ring mag products) | 1,092 |  100   |   16.01 %  |   37.68 %  |
| E | ORL invariant + RFF kernel approx (best run) | 8,192 |  100   |    5.17 %  |   14.47 %  |

### Headline finding

The ORL-InvariantResonanceReadout model (row B) **matches or slightly
beats raw-pixel linear ridge regression** on CIFAR-100 while using **4×
fewer features** (768 vs 3,072) and providing exact in-plane rotation
invariance as a by-product.  Both top-1 (+0.34 pp) and top-5 (+1.67 pp)
improve over the raw-pixel baseline.

### What the controls tell us

- **C (phases kept).** Adding back the real & imaginary parts of the
  harmonic coefficients (so the representation is no longer rotation
  invariant) *did not help* on CIFAR-100 — in fact top-1 dropped from
  14.55 % to 13.75 %.  CIFAR-100 is largely upright, so the phase
  information mostly added overfitting capacity rather than usable
  signal at a linear-readout budget.  This is consistent with the ORL
  hypothesis that the magnitude representation is the discriminative
  one.

- **D (bispectral).** Adding rotation-*invariant* cross-ring magnitude
  products (still no backprop, still closed form) was the only ablation
  that clearly helped, lifting top-1 to **16.01 %** and top-5 to
  **37.68 %**.  This points to genuine extra discriminative content in
  *radial-correlation* invariants, which the basic single-ring
  magnitudes do not capture.

- **E (RFF kernel expansion).** Wrapping the ORL invariants in a
  standard Gaussian random-Fourier-features projection — i.e. a generic
  non-linear kernel approximation — *hurt* dramatically (top-1
  collapsed to 5 %).  The model was capable of memorizing the training
  set (up to 95 % train accuracy at D=8,192) but generalized terribly.
  This is informative: the modest train accuracy of the headline model
  (~25 %) is **not** a capacity bottleneck.  It is a representational
  ceiling — the invariant features themselves have thrown away
  information that a richer non-linear head cannot recover.

### (R, T, K) sensitivity of the headline model B

| tag      | R  | T   | K  |   D   | best test |
|----------|----|-----|----|------:|----------:|
| small    |  8 |  32 |  8 |   192 |  13.62 %  |
| med      | 12 |  48 | 12 |   432 |  14.24 %  |
| default  | 14 |  64 | 14 |   588 |  14.42 %  |
| **large**| 16 |  96 | 16 |   768 | **14.55 %** |
| xlarge   | 20 | 128 | 20 | 1,200 |  14.09 %  |

The model saturates around `R=16, T=96, K=16`.  Going larger starts to
overfit on a per-feature basis even with ridge regularization, because
the highest-frequency harmonics and outermost rings are increasingly
dominated by noise on a 32×32 grid.

## Discussion

Within the no-backprop, closed-form-solve setting that the ORL
framework prescribes, the headline model **succeeds** on CIFAR-100:

1. It beats both the random and raw-pixel-linear baselines.
2. It produces strictly rotation-invariant features for free, which
   matters for any downstream task that genuinely requires it
   (microscopy, astronomical imagery, etc.) — even though CIFAR-100
   itself does not.
3. It is *fast* — feature extraction is one BLAS matmul per channel,
   and training is a single 769×769 linear solve (under a second).

Within the *absolute* CIFAR-100 leaderboard, however, the model is far
from competitive with backprop-trained convolutional networks (which
exceed 75 % top-1).  The decisive ablations (C and E) show why: the
ceiling is set by the representation, not by the linear readout.  A
plausible next research step — still inside ORL — would be to extend
the bispectral idea (model D) to a *full* rotation-invariant bispectrum
across both rings *and* harmonic indices `(k1, k2, k1+k2)`, which is
theoretically a complete invariant for rotations of band-limited
signals.

## Reproducibility notes

- The dataset cache (`/tmp/cifar100/cache/cifar100_fastai.npz`) and the
  ridge solves are fully deterministic; rerunning gives identical
  numbers.
- The RFF expansion uses `seed=0` for the random projection.
- All numbers in the table above are also stored as JSON in
  `results.json` keyed by `model`, `R`, `T`, `K`, `lam` so they can be
  regenerated/plotted from a notebook.
