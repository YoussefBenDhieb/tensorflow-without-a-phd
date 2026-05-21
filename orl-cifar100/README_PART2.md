# Part 2: testing the multi-layer ORL **architecture and learning rule**

The first round of experiments (see top-level `README.md`) tested only the
*Invariant Resonance Readout* — polar harmonic magnitudes fed straight into
ridge regression.  This part tests the architecture and learning rule the
follow-up message specified:

- multi-layer orbital network with per-mode complex operators `H_{ℓ,m}` and a
  phase-preserving modReLU nonlinearity (no mode mixing, so rotation
  equivariance is preserved exactly through every layer);
- per-class **complex wave-code targets** `S_{y,m}`;
- the **Orbital Resonance Learning** rule: forward pass → wave mismatch
  `E = S_y − O` → broadcast a *phase-conjugate correction wave*
  `Q_{ℓ,m} = B_{ℓ,m} E_m` via a fixed random feedback operator → local
  rank-1 repair `ΔH_{ℓ,m} = η · Q · a^H / (‖a‖² + λ)`. No autograd, no chain
  rule, no transposed-weight transport.

## What I ran

| pipeline | learning rule | prediction head |
|---|---|---|
| **RIDGE-RAW**  | closed-form ridge | one-hot, real linear (on raw complex modes) |
| **ORL-spec**   | ORL local rank-1 repair (no backprop) | argmax `Re⟨O, S_k⟩` over random complex wave-codes |
| **ORL-ridge**  | ORL local rank-1 repair (no backprop) | closed-form ridge on the final complex output `O` |
| **ADAM-code**  | Adam + MSE on the wave-codes (backprop) | argmax `Re⟨O, S_k⟩` over the SAME random wave-codes used by ORL-spec |
| **ADAM-CE**    | Adam + cross-entropy on a real linear head (backprop) | linear logits over `(Re(O), Im(O))` |

All five pipelines share the same polar-harmonic complex input
`a_{0,m} ∈ ℂ^{42}`, the same architecture
(`42 → 64 → 32` per-mode, M=14 parallel operators), the same standardised
training set (50 k), and the same 10 k test set.  The wave-codes used by
ORL-spec and ADAM-code are *literally the same matrix* (we hand them in from
the shared seed) so the comparison is exact.

Sanity-check first: I verified the ORL rule itself on a synthetic task where
the targets come from a known linear `H_true · class_template`.  The rule
hits 100 % top-1 in one epoch and the recovered operator converges to
`H_true` (relative Frobenius error drops monotonically).  So the rule works
on a problem where the target is in its range — the question is what happens
on CIFAR-100.

## Results (full 50 k train / 10 k test, 30 epochs where applicable)

| pipeline    | best test top-1 | best test top-5 | notes |
|-------------|----------------:|----------------:|-------|
| RIDGE-RAW   |  13.48 %  |  31.77 %  | ridge on raw complex modes; D = 1 176 |
| **ORL-spec**| **1.03 %**| **5.59 %**| at chance, stays at chance every epoch |
| ORL-ridge   |  14.12 %  |  33.56 %  | ORL-trained features + closed-form ridge head |
| ADAM-code   |   4.23 %  |  13.26 %  | autograd on the **same** wave-codes; still mostly chance |
| ADAM-CE     |  15.64 %  |  35.95 %  | autograd, real CE head; architectural ceiling |
| (ref) ORL-InvariantResonanceReadout (Part 1) | 14.55 % | 35.11 % | magnitude readout + ridge |
| (ref) ORL bispectral (Part 1) | 16.01 % | 37.68 % | best Part-1 model |

Loss curves (full output in `orl_network_results.json` / `orl_network_log.txt`):

- ORL-spec loss drops cleanly from 0.67 → 0.048 over 30 epochs.  The rule is
  *optimising something* — it just isn't classification.
- ADAM-code loss drops from 0.14 → 0.032 by epoch 3 and then plateaus.
  Even given full backprop, the model cannot make the random wave-codes
  separable.

## What this means

**The headline negative result.**  The proposal *exactly as written* —
multi-layer orbital network + random per-class complex wave-codes + ORL
local-repair rule + argmax over `Re⟨O, S_k⟩` — does **not** beat random
chance on CIFAR-100.  Test top-1 stays at 1 % for all 30 epochs.

**It is not the learning rule's fault.**  The matched ADAM-code control,
which uses the same architecture, the same wave-codes, and full backprop,
plateaus at 4.2 % top-1.  In other words: even an "ideal" optimiser can't
get this prediction head past chance, because the gap between "correct
class score" and "second-best class score" never gets large enough to
discriminate when the targets are random unit-norm complex vectors with no
structural relationship to the data manifold.  This is a property of the
*design*, not of the *rule*.

**The rule itself works fine** in two independent senses:

1. On a controlled task where the target lies in the range of the
   architecture, ORL hits 100 % top-1 in one epoch and recovers the true
   operator.
2. On CIFAR-100, the orbital network trained by ORL produces *useful
   features* — when you replace the wave-code argmax head with a closed-form
   ridge classifier on the output codes (**ORL-ridge**, still no backprop
   anywhere), test top-1 jumps from 1.03 % to **14.12 %**, in the same
   ballpark as the raw-pixel and previous magnitude-readout baselines.

**The architecture's ceiling is the magnitude-readout level.**  ADAM-CE on
the same orbital network reaches 15.6 % top-1, slightly above ORL-ridge but
roughly tied with the Part-1 magnitude readout (14.55 %) and well below the
bispectral extension (16.01 %).  The per-mode-only orbital architecture
(no mode mixing) caps out near where rotation-invariant linear models cap
out on this dataset — i.e., it does not unlock any extra discriminative
power on upright CIFAR-100.

## So what would change my mind?

The proposal is set up to shine in regimes where (a) the data has a real
rotational symmetry to exploit, and (b) the targets carry geometric
structure compatible with the wave-code geometry.  CIFAR-100 satisfies
neither.  Tasks where the spec might actually pay off, in roughly increasing
order of how stacked the deck would be in its favour:

- **Rotated MNIST / Rotated CIFAR.**  Here the rotation invariance baked
  into the architecture is doing real work, and the magnitude-readout family
  should beat any standard linear pixel model by a wide margin.
- **Microscopy nuclei / histology patches.**  Cells are roughly
  rotation-isotropic, and the morphological information sits in radial-mode
  amplitudes — a regime the polar-harmonic encoding was built for.
- **2-D PDE residuals on a disk.**  This is the regime the proposal really
  argues for: the target is a *physical* field, the loss is a PDE residual
  (not a label mismatch), and the angular-FFT trivially diagonalises
  ∂²/∂θ² → −m².  Each `(ℓ, m)` operator can be repaired independently with
  no global gradient.

For CIFAR-100 specifically, the conclusion stands:

> The ORL local-repair *rule* is sound and produces usable features.  The
> ORL *spec* — argmax over random complex wave-codes as the prediction
> head — does not work for 100-class natural-image classification, and that
> failure mode is intrinsic to the head, not the rule.  Combining the rule
> with a closed-form ridge readout (no backprop anywhere) recovers the
> magnitude-readout baseline; getting above it would require either a
> richer architecture (bispectral / mode-mixing) or a task where the wave
> geometry actually matches the signal.

## Files added in Part 2

| file | purpose |
|---|---|
| `orl_network.py`              | `ORLNetwork` (per-mode complex `H`, modReLU, ORL update rule, fixed random phase-conjugate feedback `B`, optional resonance gate). |
| `orl_input.py`                | Polar → angular-FFT complex per-mode encoder, plus per-mode magnitude standardisation. |
| `run_orl_network.py`          | Five-pipeline experiment driver: RIDGE-RAW, ORL-spec, ORL-ridge, ADAM-code, ADAM-CE. |
| `orl_network_results.json`    | Per-epoch metrics for every pipeline. |
| `orl_network_log.txt`         | Captured stdout of the full run. |
