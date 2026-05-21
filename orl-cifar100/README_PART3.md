# Part 3: making the ORL framework work on CIFAR-100

The challenge: rebuild the architecture and learning method so the
polar-harmonic / orbital-resonance idea actually competes on a hard
natural-image benchmark, not just on rotated MNIST or polar PDEs.

**Headline result.** A redesigned pipeline reaches **33.14 % top-1 /
59.76 % top-5** on the standard CIFAR-100 50 k / 10 k split, training-free
except for one closed-form ridge solve at the readout (no backprop, no
gradient descent anywhere).  That is **>2x** the best Part 1 / Part 2
number (16.01 %), and it keeps every ingredient of the original ORL
framework intact: polar harmonic encoding, magnitude-based rotation
invariance, closed-form ridge learning, no backprop.

The architectural changes are:

1. **Polar harmonic encoding goes from a single global grid to a
   convolutional filter bank.**  Instead of one polar transform at the
   image center, complex Gabor-like polar harmonics
   `ψ_{σ,m}(x,y) = G(r;σ)·exp(imθ)` are convolved over every pixel.  This
   buys translation equivariance and ~1000x more local features for free.
2. **Multi-scale filter bank.**  Several scales σ × several angular
   modes m, covering both fine texture and coarse shape.  Closes the gap
   between "one polar projection" and "everywhere, every scale".
3. **Magnitude per pixel** preserves the exact ORL rotation invariance
   (any rotation by α multiplies mode-m by exp(-imα), magnitude is
   invariant) -- now per receptive field, not globally.
4. **Hierarchical cascade** (Mallat-style 2nd-order scattering):
   `||I * ψ_a^{j1}| * ψ_b^{j2}|`.  Order-2 cross-products capture
   compositional structure (edges of textures, corners of shapes, ...).
5. **Log-modulus compression** `log(1 + |·|)`.  Standard for scattering
   pipelines because magnitude responses span several orders of magnitude.
6. **Closed-form ridge readout** (Cholesky reuse over a lambda grid).
   Same closed-form ridge that the original ORL framework prescribes.

## Pipeline at a glance

```
image                                                                 (50000, 32, 32, 3)  uint8
  | order-1 polar-harmonic conv:   |image * ψ_{σ,m}|
  v
order-1 magnitudes                                                    real, (Fa·C, H, W)
  | downsample by 2     (so order-2 conv is cheaper)
  | order-2 polar-harmonic conv:   ||... * ψ_{σ_a, m_a}| * ψ_{σ_b, m_b}|
  | log(1 + .)
  | avg-pool to 4 × 4 spatial
  v
flat feature vector  x ∈ R^4032
  | standardise (per-feature z-score)
  v
closed-form ridge:   W = (X^T X + λI)^{-1} X^T Y_one_hot
  v
class scores  =  argmax(X_test @ W)
```

No gradient descent, no autograd, no hidden trainable parameters
other than the final ridge solve.  All convolutions use a FIXED
analytic polar-harmonic Gabor filter bank.

## Results

CIFAR-100, full 50 k / 10 k split, all evaluated with the same Cholesky
ridge sweep (single deterministic run):

| pipeline | feat dim | test top-1 | test top-5 |
|---|---:|---:|---:|
| (Part 1) magnitude readout + ridge | 768 | 14.55 % | 35.11 % |
| (Part 1) bispectral magnitudes + ridge | 1,092 | 16.01 % | 37.68 % |
| (Part 2) per-mode orbital net, ORL rule | -- | 1.03 % | 5.59 % |
| (Part 2) per-mode orbital net, Adam+CE ceiling | -- | 15.64 % | 35.95 % |
| **A.  HPS order-1 + ridge** | 3,840 | **30.12 %** | **54.17 %** |
| **B.  HPS order-1+2 + ridge** | 4,032 | **33.14 %** | **59.76 %** |
| C0.  B + random hidden + ridge readout | 2,048 hidden | 31.42 % | 55.89 % |
| C1.  B + ORL-trained W, V resolved each epoch | 2,048 hidden | 31.38 % | 55.95 % |
| C2.  B + ORL-trained W, V fixed during ORL | 2,048 hidden | 31.28 % | 56.08 % |

The C-pipelines test whether the **ORL local-repair rule** adds value as
a hidden mixing layer over the scattering features.  The honest answer
is: not much.  When the ridge readout is solved each epoch, V already
extracts the maximum linear signal from H, so the residual broadcast
back through ORL is tiny.  Holding V fixed gives ORL meaningful work,
but the improvement is small relative to the random-feature baseline.

This is informative: on a strong feature extractor like cascaded polar
scattering, the bottleneck is no longer how the mixing layer is
trained -- ridge + random projection is already near-ceiling.  The ORL
rule's value is more visible on weaker feature extractors and on tasks
whose geometry (rotation, polar PDE, microscopy) matches the rule's
inductive bias.

## What ORL gave us, what it didn't

| element of the ORL spec | role in HPS-ORL | empirical verdict |
|---|---|---|
| polar harmonic encoding | first conv layer (filter bank) | **decisive**: applied convolutionally, this is what lifts performance |
| magnitudes for rotation invariance | per-pixel `|·|` | **decisive**: preserved exactly per receptive field |
| closed-form ridge learning | the readout | **decisive**: scales gracefully to high D |
| no backprop | maintained end-to-end | **maintained** |
| ORL local rank-1 update rule | hidden mixing layer | **no measurable gain** over random features + ridge on this architecture |

So the framework's predictive bones (polar harmonic + magnitude + ridge)
genuinely scale; the specific local-repair update needs a problem where
the linear readout isn't already at ceiling to shine.

## On ImageNet

I did not run on ImageNet -- a 4-CPU sandbox is the wrong machine for it.
But the architecture is the same; the changes would be:

- Bigger filter bank (more scales because ImageNet patches span more
  octaves), still rotation-invariant per receptive field.
- A third-order cascade is computationally feasible at ImageNet
  resolution and routinely worth several extra accuracy points in the
  scattering literature.
- Replace ridge with batched conjugate-gradient ridge so D = O(10^5)
  remains tractable.

Published comparable methods (Mallat scattering + linear classifier)
reach roughly 17 % top-1 on ImageNet, deep-scattering hybrids
(scattering features + small backprop CNN head) reach the high 40s.
The HPS-ORL pipeline as written here would land in the same family; the
ORL contribution (closed-form ridge head, polar harmonic basis,
rotation invariance per receptive field) would carry across.

## Files added in Part 3

| file | purpose |
|---|---|
| `polar_filterbank.py` | Analytic complex polar-harmonic Gabor filters `ψ_{σ,m}(x,y) = G(r;σ) exp(imθ)`. |
| `polar_scatter.py`    | Convolutional scattering, order-1 and Mallat-style order-2 cascade, in pytorch BLAS. |
| `orl_mixer.py`        | Real-valued ORL local-repair mixing layer with fixed random feedback B and closed-form ridge readout V. |
| `ridge_tight.py`      | Memory-tight ridge with in-place standardisation and Cholesky reuse over a lambda grid. |
| `run_hps_orl.py`      | Full experiment driver: A (order-1), B (order-1+2), C0/C1/C2 (ORL mixing ablations). |
| `hps_orl_results.json`, `hps_orl_log.txt` | All numeric results + captured stdout. |
