# Tail-Dependent Defaults with the Gumbel Survival Copula

**Model 26 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Allocates a default-risky bond book when co-defaults are driven by the
Gumbel survival copula — an Archimedean copula with explicit upper tail
dependence, so that the probability of several obligors defaulting together
is bounded away from zero even for very rare events. Default indicators are
sampled with the Marshall–Olkin stable-mixture algorithm; the one-period
loss covariance comes from a fixed-seed copula simulation and the book is
allocated by long-only mean-variance on the carry net of expected loss.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Gumbel copula.** The Gumbel copula with parameter $\theta \ge 1$ is the
Archimedean copula with generator $\varphi(u) = (-\ln u)^\theta$,

$$
C_\theta(u_1,\dots,u_K) = \exp\Big(-\Big[\sum_{k}\big(-\ln u_k\big)^{\theta}\Big]^{1/\theta}\Big),
\qquad \tau_K = 1 - \frac{1}{\theta}, \qquad
\lambda_U = 2 - 2^{1/\theta},
$$

with Kendall's tau $\tau_K$ and upper tail dependence $\lambda_U > 0$ for
$\theta > 1$ (the Gaussian copula has $\lambda_U = 0$).

**Defaults.** Obligor $k$ defaults in a period when $U_k > 1 - p_k$ with
$(U_1,\dots,U_K) \sim C_\theta$ and $p_k$ the one-period default probability
of the Merton distance-to-default model, so that $\mathbb P(\text{default}_k) = p_k$
and co-defaults inherit the upper tail dependence. For two obligors the
joint default probability has the closed form

$$
\mathbb P(D_i = D_j = 1) = 2p - 1 + \exp\big(-2^{1/\theta}\,(-\ln(1-p))\big), \qquad p_i = p_j = p.
$$

**Sampling (Marshall–Olkin).** Let $V$ be positive stable with Laplace
transform $\mathbb E[e^{-sV}] = e^{-s^{1/\theta}}$ (Chambers–Mallows–Stuck
with $\alpha = 1/\theta$, skewness 1) and $E_k$ independent exponentials;
then $U_k = \exp\big(-(E_k/V)^{1/\theta}\big)$ has the Gumbel copula $C_\theta$.

**Allocation.** The per-period return of obligor $k$ is $s_k h - \delta D_k$,
with moments $\mu_k = (s_k - \delta p_k)h$ and a covariance $\Sigma$ obtained
from a fixed-seed copula simulation of $D$; the book is allocated by long-only
mean-variance. The benchmark simulation uses the same copula draws.

**How the risk-adjusted yield is computed.**  Let $r_{t,n}$ be the return of
the model strategy in period $t$ of scenario $n$ and $\bar r_{t,n}$ the return
of the equal-weighted benchmark on the *same* scenario.  With $h = 1/\text{ppy}$
and $T$ periods, the annualised yield of a scenario is
$y_n = \left(\prod_{t=1}^{T}(1+r_{t,n})\right)^{\text{ppy}/T} - 1$ and the
reported statistics are
$\bar y = \mathbb{E}[y_n]$, $\sigma = \mathbb{E}[\sqrt{\text{ppy}}\,\mathrm{sd}(r_{\cdot,n})]$,
$\mathrm{Sharpe} = \bar y/\sigma$, $\mathrm{CVaR}_{95} = \mathbb{E}[y_n \mid y_n \le q_{05}(y)]$
and $\mathrm{MaxDD} = \mathbb{E}[\min_t (P_t/\max_{s\le t} P_s - 1)]$ with $P_t$ the
compounded path.  The headline risk-adjusted yield is the Sharpe ratio, and the
*uplift* is $\mathrm{Sharpe}_{\text{model}} - \mathrm{Sharpe}_{\text{benchmark}}$.

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `n_paths` | `10000` | Number of Monte-Carlo scenarios. |
| `seed` | `7` | Random seed of the base case (results are reproducible). |
| `ppy` | `12` | Periods per year used for annualisation. |
| `T` | `60` | Number of simulated periods (horizon = `T / ppy` years). |
| `spreads` | `(11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)` | Annual credit spread of each obligor, in percent (11.0 = 11%). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `gumbel_theta` | `2.5` | Gumbel copula parameter (1 = independent; larger = more dependence and tail dependence). |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate    # optional
pip install -r requirements.txt
python run_simulation.py        # base case + robustness + sensitivity sweep
pytest -q                       # run the test-suite
```

Requires Python 3.9+ with NumPy and SciPy only.

## Benchmark output

Captured verbatim from `python run_simulation.py` (seed `7`, deterministic):

```text
Tail-Dependent Defaults with the Gumbel Survival Copula  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.72%   +10.00%    0.272    0.308    -15.41%    -19.65%
benchmark (equal wt)       +1.02%    +7.05%    0.145    0.169    -11.38%    -14.00%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.127   yield +1.70 bps   vol +2.95 bps
vs benchmark          : alpha +1.62% p.a.   beta 1.366
model diagnostics     : EL_annual=0.0473737, PD_weighted=0.00896283, co_default_probability_01=0.00746167, gumbel_tail_dependence=0.680492, realised_PD_weighted=0.0087729
hit rate (positive yr): 68.3%
BENCHMARK_JSON {"alpha": 0.01616, "ann_vol": 0.09996, "ann_yield": 0.027171, "benchmark_ann_vol": 0.07046, "benchmark_ann_yield": 0.01022, "benchmark_cvar95": -0.11377, "benchmark_sharpe": 0.145, "beta": 1.3662, "cvar95": -0.154124, "family": "credit", "hit_rate": 0.6834, "index": 26, "max_drawdown": -0.196489, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.2718, "sharpe_uplift": 0.1268, "slug": "credit-26-gumbel-survival-copula-defaults", "sortino": 0.3083, "title": "Tail-Dependent Defaults with the Gumbel Survival Copula", "x_EL_annual": 0.047374, "x_PD_weighted": 0.008963, "x_co_default_probability_01": 0.007462, "x_gumbel_tail_dependence": 0.680492, "x_realised_PD_weighted": 0.008773}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.49%    10.26%    0.243
    11       2.69%    10.04%    0.268
    23       2.53%    10.15%    0.249
    41       2.55%    10.10%    0.253
    97       2.80%     9.95%    0.281
mean +/- sd      : 2.61% +/- 0.13%   Sharpe 0.259 +/- 0.016

[sensitivity] gumbel_theta sweep (n_paths=4000)
  gumbel_theta   ann yield   ann vol   Sharpe
             1       2.83%     8.46%    0.335
           1.5       2.62%    10.01%    0.262
           2.5       2.49%    10.26%    0.243
             4       2.45%    10.04%    0.244
```

### Reading the benchmark

| Quantity | Meaning |
| --- | --- |
| `ann yield` | Annualised yield of the strategy, averaged over all scenarios. |
| `ann vol` | Annualised volatility of the period returns. |
| `Sharpe` | Yield per unit of volatility — the headline risk-adjusted yield. |
| `Sortino` | Yield per unit of *downside* volatility. |
| `CVaR95` | Expected annualised yield in the worst 5% of scenarios. |
| `MaxDD` | Expected maximum peak-to-trough drawdown of a scenario path. |
| `alpha` / `beta` | Annualised intercept and slope of the strategy's period returns regressed on the benchmark. |

**Headline result: the model strategy earns an annualised yield of
2.72% with a Sharpe ratio of 0.27, against
1.02% and 0.14 for the benchmark — a
risk-adjusted uplift of +0.13 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`gumbel_theta`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `11` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
| `requirements.txt` | Runtime and test dependencies (NumPy, SciPy, pytest). |
| `pyproject.toml` | Packaging metadata and pytest configuration. |
| `LICENSE` | MIT. |

## Using the model programmatically

```python
import model

result = model.evaluate(model.Params(n_paths=50_000))
print(result["stats"]["ann_yield"], result["stats"]["sharpe"])
print(result["extra"])            # model-specific diagnostics (PD, EL, capital, ...)
```

## Testing

```bash
pytest -q
```

The suite is deterministic (fixed seeds) and runs in a few seconds.

## Notes, limits and extensions

The Gumbel copula is symmetric in its tail dependence (only the upper
tail, which is why it is applied to the survival indicators); asymmetric
dependence between sectors would need a skewed Archimedean or a factor copula.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
