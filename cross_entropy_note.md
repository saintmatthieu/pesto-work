# Cross-entropy (and how PESTO uses it)

## Definition

For two probability distributions over the same set of bins $i$ — a **target** $p$ and a
**prediction** $q$:

$$H(p, q) = -\sum_i p_i \log q_i$$

## Why minimizing it pulls $q$ onto $p$

It decomposes as

$$H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\|\, q)$$

where

$$H(p) = -\sum_i p_i \log p_i \qquad\text{(the entropy of } p\text{, model-independent)}$$

$$D_{\mathrm{KL}}(p \,\|\, q) = \sum_i p_i \log \frac{p_i}{q_i} \ge 0,\quad =0 \iff q = p$$

Since $H(p)$ does not depend on the model, **minimizing cross-entropy is exactly minimizing
$D_{\mathrm{KL}}(p\|q)$** — i.e. pulling the prediction $q$ onto the target $p$.

Information-theoretic reading: $H(p,q)$ is the expected code length (in nats, since we used
$\log$ base $e$; bits if base 2) to encode draws from the true distribution $p$ using a code
built for $q$. It is minimal when your code matches reality, $q = p$.

## How PESTO uses it

Here $p$ and $q$ are **softmax pitch-probability curves** over the $\sim$384 output bins.

- **shift_entropy**: makes the original curve match the *transposed-then-slid-back* curve, so
  an $n$-semitone input shift maps to an exact $n$-bin translation of the whole curve.
- **invariance**: makes the curve for $x$ match the curve for an augmented $x$ (same pitch,
  perturbed input).

Two config flags on the loss:

- **`detach_targets`**: freeze the target side ($p$) — gradients flow only through the input
  side ($q$). The target acts as a fixed teacher, which prevents the degenerate solution where
  both views collapse onto the same constant.
- **`symmetric`**: average $H(p, q)$ and $H(q, p)$ so neither view is privileged.

No pitch labels appear anywhere: the only "truth" is the shift $n$ we applied ourselves, plus
the assumption that the augmentation does not change pitch.
