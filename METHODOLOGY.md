# NIS draft and implemented scope

Reference: the user-supplied `Nested_Importance_Sampling.pdf`, titled
*Nested Importance Sampling for gravitational wave models*, Section II,
reviewed on 2026-09-22. The MorphZ paper describes the proposal construction;
it is not the reference for the NIS evidence estimator.

The implementation remains the fixed, normalized proposal, **beta=1** case.
It is not an implementation of the entire tempered family in the draft.

| Draft | Implementation |
| --- | --- |
| Eqs. 1, 5–7 | Original `Model.log_likelihood(theta)` and `Model.log_prior(theta)`; `log_psi = log_likelihood + log_prior - log_q`. No coordinate mapping, Jacobian, or extra importance correction. |
| Eqs. 2–4, beta=1 | Fixed normalized Morph KDE product `q`; `g=q`, `z_beta=1`. Other beta values raise `NotImplementedError`. |
| Initialization and Eq. 8 | Fresh live draws from `q`; discard the smallest pseudo-likelihood and draw a replacement targeting `q * I[psi > threshold]`. DE-only or weighted DE/stretch transitions are approximate. |
| Eqs. 10–11 | `H = sum(p * (log_psi - logZ))`, relative to `q`, and `logzerr = sqrt(H/nlive)`. Both dead and remaining live contributions enter the current estimate. |
| Eq. 16 | Normalize quadrature contributions once for posterior weights. |

## Original coordinates

All three notebooks and the Morph shell benchmark fit physical posterior rows
and pass the original model callbacks directly to `Model`. Saved samples and
posterior plots use those same coordinates. The former `atanh`/`tanh` maps and
transformed priors and likelihoods are removed. Dynesty's `prior_transform`
remains its required unit-cube sampling map for the specified original prior;
it is not used in the NIS density evaluation.

Gaussian KDEs have unbounded support. Outside-prior points receive zero
pseudo-likelihood and skip likelihood evaluation. Initial zero-density draws
are replaced by independent rejection draws; subsequent DE proposals are
rejected by the existing constraint. The KDE itself remains untruncated.
For k initial zero-density points among N draws, remove plateau volume k/N
before applying exponential shrinkage at positive levels. An all-zero initial
live set cannot estimate positive mass and still aborts. Rejection replacements
are bounded at 100,000 proposals each.

## Quadrature discrepancy requiring resolution in the draft

Following Eq. 9, the draft calls the quadrature trapezoidal but prints
`w_k = (p_{k-1} - p_k)/2` multiplying a single `psi(theta_k)`.
Those weights cover only half of each discarded volume interval. A trapezoidal
interval requires both endpoint values, or corresponding adjacent-volume weights
for each point. Implementing the printed expression literally would halve the
discarded evidence (a `-log(2)` offset when the remainder is negligible).

After the initial zero-density plateau, the rectangular rule is retained
with volumes scaled by the estimated remaining q mass:
`Delta X_i = exp(-(i-1)/N) - exp(-i/N)`, with `X_final/N` for each final live
point. It conserves total volume and integrates a constant pseudo-likelihood
exactly. This is a documented difference from the draft's stated trapezoidal
rule; exact quadrature agreement is not claimed. Tempering and its normalizer
also remain outside the implemented beta=1 scope.

## Live updates

`run(print_progress=True)` is the default. The update line reports total `logZ`,
`remaining_logZ = log(X * mean(psi_live))`, `H`, and
`dlogZ = log(1 + Z_live/Z_dead)`, plus iteration, likelihood calls, elapsed time,
and final termination reason. These provisional values use cached evaluations
and the same quadrature routine as the final result. Display updates do not
advance the random generator or call the model. `print_progress=False` silences
the display.
