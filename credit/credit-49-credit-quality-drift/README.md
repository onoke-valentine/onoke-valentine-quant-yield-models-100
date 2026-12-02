# Credit-Quality Drift (Rating Momentum)

**Model 49 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices a ten-name high-yield book when credit quality drifts. Each
name's default intensity follows an exponential path with its own drift:
deteriorating names see their hazard rise every year, improving names
see it fall, the empirical regularity behind rating momentum. The model
prices every bond at its holding-horizon average default probability,
the market quotes every name at today's spot probability, so it
overcharges the names that are getting safer and undercharges the ones
that are getting riskier. The long-only mean-variance book is built on
the horizon-average probabilities; defaults are simulated on a Gaussian
copula whose thresholds move with each name's intensity path. The
benchmark is the equal-weighted book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Drifting intensity.** Name $k$'s spot intensity is the Merton intensity $\lambda_k(0) = -\ln(1-P^{Merton}_k)/\tau$ and
its path is $\lambda_k(t) = \lambda_k(0)\,e^{g_k t}$ with annual log-drift $g_k$. The per-period default
probability in period $t$ is $p_k(t) = 1 - e^{-\lambda_k(t) h}$ and the model prices the bond at the
holding-horizon average $\bar p_k = \frac{1}{T}\sum_t p_k(t)$.

**Market.** The market quotes $s_k = \delta\,P^{Merton}_k (1+\pi) m_k$ on today's probability.

**Returns and allocation.** $\mu_k = s_k h - \delta\,\bar p_k$; the covariance stacks the one-factor
default covariance on $\bar p_k$ with mark-to-market noise. Long-only mean-variance with a position
cap. Defaults are simulated on a one-factor Gaussian copula whose threshold for name $k$ in period
$t$ is $\Phi^{-1}(1 - p_k(t))$, so the realised loss path follows the drift; the benchmark is the
equal-weighted book on the same scenarios.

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
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Horizon of the spot Merton default probability, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `hazard_drift` | `(0.4, 0.3, -0.25, 0.35, -0.3, 0.25, 0.35, -0.25, -0.3, 0.2)` | Annual drift of each name's log default intensity (positive = deteriorating, negative = improving). |
| `drift_scale` | `1.0` | Multiplier of the drift vector (0 = static probabilities). |
| `market_pd_multiple` | `(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)` | Name-specific error the market adds to its spot default probability (above 1 = quoted too wide). |
| `risk_premium` | `0.5` | Risk premium the market adds to the expected loss of every name. |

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
Credit-Quality Drift (Rating Momentum)  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.42%    +5.17%    0.469    0.599     -4.59%     -9.19%
benchmark (equal wt)       -1.77%    +6.20%   -0.286   -0.322     -7.96%    -17.70%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.756   yield +4.20 bps   vol -1.03 bps
vs benchmark          : alpha +3.26% p.a.   beta 0.440
model diagnostics     : EL_annual=0.0162887, PD_ratio_weighted=0.558981, PD_weighted_average=0.00301155, PD_weighted_spot=0.00535283, spread_carry=0.0417665
hit rate (positive yr): 81.5%
BENCHMARK_JSON {"alpha": 0.032608, "ann_vol": 0.051667, "ann_yield": 0.024242, "benchmark_ann_vol": 0.061967, "benchmark_ann_yield": -0.017745, "benchmark_cvar95": -0.0796, "benchmark_sharpe": -0.2864, "beta": 0.4396, "cvar95": -0.045904, "family": "credit", "hit_rate": 0.8148, "index": 49, "max_drawdown": -0.09195, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.4692, "sharpe_uplift": 0.7556, "slug": "credit-49-credit-quality-drift", "sortino": 0.5992, "title": "Credit-Quality Drift (Rating Momentum)", "x_EL_annual": 0.016289, "x_PD_ratio_weighted": 0.558981, "x_PD_weighted_average": 0.003012, "x_PD_weighted_spot": 0.005353, "x_spread_carry": 0.041767}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.47%     5.14%    0.480
    11       2.38%     5.19%    0.459
    23       2.42%     5.16%    0.469
    41       2.46%     5.13%    0.480
    97       2.44%     5.14%    0.475
mean +/- sd      : 2.43% +/- 0.03%   Sharpe 0.472 +/- 0.009

[sensitivity] drift_scale sweep (n_paths=4000)
   drift_scale   ann yield   ann vol   Sharpe
             0       1.52%     5.57%    0.272
           0.5       1.87%     5.68%    0.329
             1       2.47%     5.14%    0.480
             2       3.09%     4.43%    0.697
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
2.42% with a Sharpe ratio of 0.47, against
-1.77% and -0.29 for the benchmark — a
risk-adjusted uplift of +0.76 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`drift_scale`) to show how the yield/risk trade-off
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

The drift is deterministic, so the horizon-average probabilities are
available in closed form and the model needs no simulation to price the
book; the Monte-Carlo moves every name's threshold along its own
intensity path and reproduces the period-by-period default frequencies.
With ``drift_scale`` of zero the model collapses to the static Merton
spot-probability book, the null of the sweep.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
