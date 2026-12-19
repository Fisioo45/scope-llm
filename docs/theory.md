# SCOPE: coverage statement (draft for the Method section)

## Setting

Time is divided into decision intervals of length Δ (5 min). For interval *j*, let A_j(s) be the work (prefill-equivalent
tokens, context + R·generated) arriving in second *s* of the interval and N_j(s) the number of requests arriving then.
A pool of capacity C (work per second) serves the work as a fluid queue with backlog
B(s) = max(0, B(s−1) + A_j(s) − C), and a request arriving in second *s* waits W(s) = B(s)/C.
The SLO is W ≤ T_q for all but a fraction ε of the requests of an interval.

**Definition (SLO-required capacity).** For interval *j* started from an empty queue,

  Y*_j = Δ · min { C ≥ 0 : Σ_s N_j(s) · 1[W_C(s) > T_q] ≤ ε · Σ_s N_j(s) }.

Y*_j is computed from the recorded arrivals of past intervals by bisection (W_C is non-increasing in C).
It is the empirical, interval-level counterpart of the *equivalent capacity / effective bandwidth* of a bursty source
(Guérin, Ahmadi & Naghshineh, 1991; Kelly, 1996): the capacity a source needs for a delay QoS target, which exceeds its
mean rate by a burstiness margin. Forecasting the mean work y_j = Σ_s A_j(s) does not provide this margin.

## Calibration

A forecaster issues, at origin t for lead k, quantiles of y_{t+k}; let q̂ be the upper (0.9) quantile and
σ̂ = q̂_0.9 − q̂_0.1 its spread. SCOPE uses the normalized score

  S_j = (Y*_j − q̂_j) / σ̂_j,

computed separately per lead k on the most recent W intervals whose required capacity is already known, and sets

  Ĉ_j = q̂_j + Q̂_τ(S) · σ̂_j,   r_j = ⌈Ĉ_j / (Δ · μ)⌉ replicas of capacity μ each,

where Q̂_τ is the ⌈(n+1)τ⌉-th smallest of the n window scores.

**Proposition 1 (marginal coverage of the SLO-required capacity).** If the scores of the window and of the target interval are
exchangeable, then P(Y*_j ≤ Ĉ_j) ≥ τ, and therefore P(r_j · Δ · μ ≥ Y*_j) ≥ τ.

*Proof sketch.* Standard split-conformal argument (Vovk et al., 2005; Lei et al., 2018) applied to the scalar S_j;
σ̂_j > 0 is fixed given the forecast, so {Y*_j ≤ Ĉ_j} = {S_j ≤ Q̂_τ}. Rounding up to whole replicas only increases capacity.

**Corollary (request-level SLO).** On the event of Proposition 1, if the interval starts with an empty queue, at most a fraction ε
of its requests wait longer than T_q (W_C is non-increasing in C). Hence the expected fraction of intervals in which more than
ε of the requests miss the SLO is at most 1 − τ. Carry-over backlog from an under-provisioned previous interval can add
violations; the simulator accounts for it, and the empirical interval coverage is reported alongside the request-level rates.

**Remarks.**
1. Exchangeability is violated by trends and weekly shifts. The rolling window, the online variant (ACI, Gibbs & Candès, 2021;
   long-run average miscoverage → 1 − τ under arbitrary shift), and Mondrian groups (by forecast level or time of day;
   group-conditional coverage, Vovk et al., 2005) address this. Empirically, interval coverage at τ = 0.95 is 0.945–0.993
   across the traces.
2. Calibrating to the mean work (S'_j = (y_j − q̂_j)/σ̂_j) guarantees coverage of y_j, not of Y*_j; with burstiness
   Y*_j / y_j ≈ 1.25 on Azure code, that guarantee does not translate into the SLO. This is the failure mode of
   work-calibrated conformal autoscaling (and of BACC-style calibration on utilization) observed in the experiments.
3. The forecaster enters only through q̂ and σ̂: any probabilistic forecaster can be plugged in. The quality of the
   forecaster determines how tight Ĉ_j is (efficiency), not whether coverage holds (validity).

## References for this section
- R. Guérin, H. Ahmadi, M. Naghshineh. Equivalent capacity and its application to bandwidth allocation in high-speed networks. IEEE JSAC, 1991.
- F. P. Kelly. Notes on effective bandwidths. Stochastic Networks: Theory and Applications, 1996.
- V. Vovk, A. Gammerman, G. Shafer. Algorithmic Learning in a Random World. Springer, 2005.
- J. Lei, M. G'Sell, A. Rinaldo, R. Tibshirani, L. Wasserman. Distribution-free predictive inference for regression. JASA, 2018.
- I. Gibbs, E. Candès. Adaptive conformal inference under distribution shift. NeurIPS, 2021.
