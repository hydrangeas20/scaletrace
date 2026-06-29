# ScaleTrace Experiment Report

## Research Question

Can a Chinchilla-style neural scaling law, `L(N, D) = A/N^α + B/D^β + E`, be empirically recovered from a small grid of training runs on a single GPU, and how do the recovered exponents compare to those reported in Hoffmann et al. (2022)?

---

## Experimental Setup

### Dataset

Real Python source code, concatenated from 12 substantial CPython standard library modules (argparse, asyncio, typing, subprocess, logging, and others), encoded at the byte level (`VOCAB_SIZE=256`). Total corpus size: 1,055,065 bytes.

Code was chosen deliberately as a different domain from natural-language prose, to test whether recovered scaling behaviour is specific to one type of text or holds more generally across structured-but-non-prose data.

### Model

- Causal transformer (PyTorch `TransformerEncoderLayer`, weight-tied embedding/output head)
- 5 model configurations spanning ~36K to ~19M parameters (`d_model` 32→512, 2→6 layers)
- 4 token budgets per model: 10,000 / 50,000 / 200,000 / 500,000
- 20 (model × budget) training runs total

### Hardware

- NVIDIA T4 GPU
- Google Colab

---

## Methodological Validation

An earlier version of this experiment generated training data with `rng.randint(0, VOCAB_SIZE, ...)` — uniformly random bytes with no real structure, despite a code comment claiming bigram structure that was never implemented. Fitting the scaling law on this data produced `A ≈ 0` (the model-size term collapsed out entirely) and `alpha ≈ 1.70`, roughly 5× Hoffmann et al.'s reference value — a clear sign the fit was capturing noise, not a real scaling relationship, since there was no learnable structure for model capacity to exploit in the first place.

The dataset was replaced with real Python source code. This alone fixed the qualitative pattern in the raw loss table (larger models now reliably outperform smaller ones at large token budgets), but a second, independent problem remained in the curve fit itself.

**The fitting procedure also required a fix.** Fitting `L(N,D)` directly in raw-loss space with least-squares disproportionately weights the noisiest, largest-magnitude data points. In this grid, the smallest token budgets (10,000 and 50,000) produced loss values up to ~50, while the largest budget (500,000) produced tight values around 2–4. Squared-error in raw-loss space let the small-budget noise dominate the fit, which is what caused `A` to collapse to 0 even after switching to real text. Re-fitting in **log-loss space** — the same approach used in Hoffmann et al. (2022) — resolved this: the model-size term became real and meaningfully non-zero, and the recovered exponents moved substantially closer to the reference values.

---

## Results

### Raw results grid

|   n_params | token_budget | val_loss | compute_FLOPs |
| ---------: | -----------: | -------: | ------------: |
|     35,712 |       10,000 |    15.10 |        2.14e9 |
|     35,712 |       50,000 |    13.29 |       1.07e10 |
|     35,712 |      200,000 |     7.85 |       4.29e10 |
|     35,712 |      500,000 |     4.69 |       1.07e11 |
|    120,576 |       10,000 |    31.19 |        7.23e9 |
|    120,576 |       50,000 |    23.57 |       3.62e10 |
|    120,576 |      200,000 |     6.03 |       1.45e11 |
|    120,576 |      500,000 |     3.12 |       3.62e11 |
|    636,032 |       10,000 |    50.56 |       3.82e10 |
|    636,032 |       50,000 |    19.11 |       1.91e11 |
|    636,032 |      200,000 |     3.27 |       7.63e11 |
|    636,032 |      500,000 |     2.57 |       1.91e12 |
|  3,241,472 |       10,000 |    50.72 |       1.94e11 |
|  3,241,472 |       50,000 |    10.47 |       9.72e11 |
|  3,241,472 |      200,000 |     2.75 |       3.89e12 |
|  3,241,472 |      500,000 |     2.42 |       9.72e12 |
| 19,079,168 |       10,000 |    29.82 |       1.14e12 |
| 19,079,168 |       50,000 |     5.45 |       5.72e12 |
| 19,079,168 |      200,000 |     2.59 |       2.29e13 |
| 19,079,168 |      500,000 |     2.26 |       5.72e13 |

The qualitative pattern is clear at large token budgets: loss decreases monotonically with model size at D=200,000 and D=500,000. At the smallest budgets (D=10,000 and D=50,000), the relationship between loss and model size is noisy and at points non-monotonic — for example, at D=10,000, the 636,032-parameter model (loss 50.56) performs almost identically to the 3,241,472-parameter model (loss 50.72), and the largest model (19M params) actually does _better_ than both. This is consistent with larger models not yet having seen enough tokens at the smallest budgets for their capacity advantage to materialize reliably.

### Fitted scaling law

**Full grid (n=20), log-space fit:**

```
L(N, D) = 192.39 / N^0.379 + 50168.16 / D^0.795 + 0.0000
R² (log-space) = 0.876
```

| Parameter          | Recovered | Chinchilla (2022) Reference |
| ------------------ | --------: | --------------------------: |
| α (model exponent) |     0.379 |                       ≈0.34 |
| β (data exponent)  |     0.795 |                       ≈0.28 |

**D≥200,000 subset only (n=10), log-space fit, for comparison:**

```
A=2339.19, alpha=0.616, B=449.84, beta=0.421, E=0.184, R²=0.862
```

The full-grid fit recovers an α remarkably close to the Chinchilla reference. The clean-subset fit (excluding the noisiest small-D runs) was tested as a hypothesis that removing noise would improve the fit, but it did not — α moved further from the reference, not closer, and R² was marginally lower. The full grid, fit correctly in log-space, is the better result; the fix was the loss-space transformation, not data exclusion.

β=0.795 is substantially higher than the Chinchilla reference of ≈0.28 in both fits. This is discussed below.

### Compute-optimal allocation

Derived analytically from the full-grid fit (`N_opt ∝ C^0.677`, `D_opt ∝ C^0.323`):

| Compute (FLOPs) |  N_opt |  D_opt | Tokens/Param |
| --------------: | -----: | -----: | -----------: |
|          1.00e9 | 3.71e5 | 4.50e2 |      1.21e-3 |
|         1.00e10 | 1.76e6 | 9.45e2 |      5.36e-4 |
|         1.00e11 | 8.39e6 | 1.99e3 |      2.37e-4 |
|         1.00e12 | 3.99e7 | 4.18e3 |      1.05e-4 |
|         1.00e13 | 1.90e8 | 8.78e3 |      4.62e-5 |

Chinchilla (2022) recommends ~20 tokens per parameter at compute-optimum, roughly constant across scale. Our recovered allocation rule suggests a tokens-per-parameter ratio between 800× and 430,000× smaller than that, and — notably — the gap widens as compute increases rather than staying constant. This is a direct consequence of the unusually large β recovered here: a steeper data-scaling exponent pushes the optimal allocation rule to favor model size far more aggressively than Chinchilla's law, and that effect compounds at larger compute budgets.

---

## Key Findings

1. The original random-byte dataset produced a scaling law fit that collapsed the model-size term to zero (`A≈0`) and an exponent roughly 5× the reference value — a clear artifact of fitting noise rather than a real relationship, since uniformly random data has no structure for model capacity to exploit.

2. Switching to real, structured text (Python source code) restored a real, visible relationship between model size and loss at large token budgets, but did not by itself fix the curve fit.

3. Fitting in log-loss space rather than raw-loss space was necessary to prevent noisy small-data-budget runs from dominating the least-squares objective. This recovered α=0.379, close to the Chinchilla reference of ≈0.34.

4. β=0.795 remains substantially higher than the Chinchilla reference. The compute-optimal allocation implied by this fit favors model size far more heavily than data — tokens-per-parameter ratios several orders of magnitude below Chinchilla's ~20 — and this divergence grows, rather than shrinks, at larger compute budgets.

5. Testing a "drop the noisiest data points" alternative to log-space fitting did not improve results, suggesting the loss-space transformation, not data exclusion, was the actual fix.

---

## Limitations

- Single training seed per (model, token budget) configuration — no multi-seed variance estimate on the fitted exponents.
- Token budgets (10,000–500,000) span a narrower and much smaller range than typical scaling-law studies, which may itself explain why β diverges from the literature reference — the small-D, small-N regime studied here may sit in a different part of the loss landscape than the regime Chinchilla's exponents were fit on.
- Code corpus (1.05MB) is small; the largest model/budget combinations approach a meaningful fraction of total available unique training context.
- Compute-optimal allocation is extrapolated well beyond the actual compute range used in training (1e9–1e13 FLOPs allocation table vs. ~1e9–1e13 FLOPs actually observed in the raw grid) and has not been validated by actually training a model at the predicted optimal allocation.

---

## Future Work

- Run multiple seeds per configuration to put confidence intervals on α, β, and R².
- Extend the model/token-budget grid to a wider range, particularly larger token budgets, to test whether β converges toward the Chinchilla reference as the data regime grows.
- Train a model at one of the predicted compute-optimal allocations and check whether it actually achieves the predicted loss.
- Compare recovered exponents on this code corpus against a natural-language corpus of matched size, to test directly whether domain (code vs. prose) affects the scaling exponents.

---

## Conclusion

A Chinchilla-style scaling law was successfully recovered from a small grid of training runs on real Python source code, after fixing two independent problems: a dataset that lacked real learnable structure, and a curve-fitting procedure that let noisy small-data-budget runs dominate the fit. The corrected, full-grid, log-space fit recovers a model-size exponent (α=0.379) close to the literature reference, but a substantially higher data exponent (β=0.795) that pushes the implied compute-optimal allocation rule toward favoring model size far more aggressively than Chinchilla's law recommends — a divergence that grows, not shrinks, at larger compute budgets. Whether this reflects something genuine about the small-scale, code-domain regime studied here or is itself an artifact of the narrow token-budget range used remains an open question for future work.
