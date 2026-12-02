# Dynamic Minimum-Variance with an EWMA (RiskMetrics) Covariance

**Model 92 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Re-estimates the covariance every month from each scenario's own realised return history with an exponentially weighted average (RiskMetrics-style), blended with the structural one-factor prior so that early periods are not dominated by a handful of observations, and holds the capped minimum-variance book on that estimate.  The model uses no return forecast: its only information is the volatility and correlation of recent returns, which the GARCH factor process makes persistent.  It is the practitioner's version of model 81 - the same target, but with the covariance *estimated* from data rather than read off the true state of the world.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

For scenario $n$ with realised history $r_{1,t}, \dots, r_{t,n} \in \mathbb{R}^K$ the estimate is

$$ \hat\Sigma_{t,n} = \frac{\sum_{s \le t} \lambda^{t-s} r_{s,n} r_{s,n}^{\top} + \kappa \, \Sigma_0}{\sum_{s \le t} \lambda^{t-s} + \kappa}, $$

with $\lambda$ the monthly decay, $\kappa$ the prior weight in months of data and $\Sigma_0$ the structural covariance; the book is the "
"capped long-only minimum-variance solution on each scenario's own estimate,

$$ w_{t,n} = \arg\min_{\mathbf{1}^{\top} w = 1,\; 0 \le w \le c} w^{\top} \hat\Sigma_{t,n} w , $$

solved with a FISTA iteration whose step uses the largest eigenvalue across scenarios.  Returns are not demeaned, so the estimate "
"is a second-moment matrix; with persistent factor variance the EWMA tracks the current regime with a lag of about $1/(1-\lambda)$ months."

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
| `n_paths` | `2000` | Number of Monte-Carlo scenarios. |
| `seed` | `7` | Random seed of the base case (results are reproducible). |
| `ppy` | `12` | Periods per year used for annualisation. |
| `T` | `36` | Number of simulated periods (horizon = `T / ppy` years). |
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `drift_persistence` | `0.9` | AR(1) persistence of the latent deviation of each asset's expected return from its long-run value. |
| `drift_sd` | `0.04` | Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal). |
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor of the latent drift. |
| `cost_bps` | `0.0` | Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book). |
| `ewma_decay` | `0.94` | Monthly decay factor of the exponentially weighted covariance (RiskMetrics uses 0.94 for daily data). |
| `prior_weight` | `6.0` | Weight (in months of data) of the structural one-factor prior blended into the EWMA estimate. |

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
Dynamic Minimum-Variance with an EWMA (RiskMetrics) Covariance  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.70%    +4.67%    0.792    1.374     -2.61%     -5.36%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.227   yield -2.61 bps   vol -6.50 bps
vs benchmark          : alpha +1.41% p.a.   beta 0.349
model diagnostics     : active_share=1.2383, expected_return=0.036119, factor_exposure=0.261512, mean_estimated_variance=0.0258517, sharpe_uplift=0.227367
hit rate (positive yr): 88.3%
BENCHMARK_JSON {"alpha": 0.014137, "ann_vol": 0.046688, "ann_yield": 0.036963, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.3494, "cvar95": -0.026121, "family": "portfolio", "hit_rate": 0.883, "index": 92, "max_drawdown": -0.053574, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.7917, "sharpe_uplift": 0.2274, "slug": "portfolio-92-ewma-covariance-minimum-variance", "sortino": 1.3741, "title": "Dynamic Minimum-Variance with an EWMA (RiskMetrics) Covariance", "x_active_share": 1.238299, "x_expected_return": 0.036119, "x_factor_exposure": 0.261512, "x_mean_estimated_variance": 0.025852, "x_sharpe_uplift": 0.227367}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       3.70%     4.67%    0.792
    11       3.59%     4.66%    0.772
    23       3.59%     4.65%    0.772
    41       3.54%     4.67%    0.758
    97       3.72%     4.66%    0.797
mean +/- sd      : 3.63% +/- 0.08%   Sharpe 0.778 +/- 0.016

[sensitivity] ewma_decay sweep (n_paths=2000)
    ewma_decay   ann yield   ann vol   Sharpe
           0.6       3.58%     4.66%    0.767
           0.8       3.58%     4.67%    0.766
          0.94       3.58%     4.68%    0.765
          0.98       3.58%     4.68%    0.765
             1       3.58%     4.69%    0.764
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
3.70% with a Sharpe ratio of 0.79, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.23 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`ewma_decay`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `9` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

RiskMetrics made the exponentially weighted covariance the industry standard because it tracks regime changes with a single parameter; here the history is the scenario's own realised path and the prior keeps the estimate sane when the history is short.  The result is a minimum-variance book that reacts to realised volatility with a lag, which is exactly the gap between this model and the GARCH version (81) that observes the true variance state.  The sweep over the decay shows the usual bias-variance trade-off: a fast decay tracks regimes but estimates a noisy covariance from a few observations; a decay of one is the equal-weighted sample second moment.  Extensions: a two-factor EWMA, demeaned returns with an EWMA mean, and a shrinkage of the estimate towards the prior that grows with the estimation error.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
