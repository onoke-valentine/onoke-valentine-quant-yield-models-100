# Kalman-Filtered Expected Returns

**Model 87 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Treats each asset's expected return as an unobserved random walk
observed through noisy monthly returns and estimates it with the Kalman
filter of a local-level state-space model.  The filtered means replace the
static model means in the long-only mean-variance programme, giving an
allocation that adapts to drifting return regimes instead of assuming them
constant.  Benchmarked against the equal-weighted naive book on the same
scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**State-space model.**  For each asset $k$ the local-level model is

$$
m_{t,k} \;=\; m_{t-1,k} + \eta_{t,k}, \qquad \eta_{t,k} \sim N(0, q),
\qquad
R_{t,k} \;=\; m_{t,k} + \varepsilon_{t,k}, \qquad
\varepsilon_{t,k} \sim N(0, \sigma_k^2 h),
$$

with the observation variance fixed at the asset's model variance per period.

**Filter.**  The Kalman recursion over the synthetic history is

$$
P_{t|t-1} = P_{t-1} + q,\qquad
G_t = \frac{P_{t|t-1}}{P_{t|t-1} + \sigma_k^2 h},\qquad
m_t = m_{t-1} + G_t (R_t - m_{t-1}),\qquad
P_t = (1 - G_t) P_{t|t-1},
$$

vectorised across the $K$ assets.  The terminal filtered state
$\mathbf{m}_H$ is the estimate of the current per-period expected return;
annualising gives $\boldsymbol{\mu}^{\mathrm{KF}} = \text{ppy}\,\mathbf{m}_H$.

**Allocation.**  Long-only mean-variance on
$(\boldsymbol{\mu}^{\mathrm{KF}}, \Sigma)$ with the shared risk aversion and
caps; the realised Sharpe ratio is compared with the equal-weight benchmark
on identical simulated shocks.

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
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `lookback` | `60` | Length of the synthetic history the filter runs on, in months. |
| `state_var` | `1e-05` | Innovation variance q of the random-walk state. |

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
Kalman-Filtered Expected Returns  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.58%   +10.19%    0.548    0.896     -4.03%    -15.18%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.31%    -16.41%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe -0.010   yield -0.67 bps   vol -1.01 bps
vs benchmark          : alpha +0.31% p.a.   beta 0.843
model diagnostics     : active_share=1.25, expected_return=0.0582, kf_dispersion=0.0881453, portfolio_vol=0.102352
hit rate (positive yr): 87.5%
BENCHMARK_JSON {"alpha": 0.003124, "ann_vol": 0.101889, "ann_yield": 0.055847, "benchmark_ann_vol": 0.112004, "benchmark_ann_yield": 0.062521, "benchmark_cvar95": -0.043088, "benchmark_sharpe": 0.5582, "beta": 0.843, "cvar95": -0.04034, "family": "portfolio", "hit_rate": 0.8752, "index": 87, "max_drawdown": -0.151756, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5481, "sharpe_uplift": -0.0101, "slug": "portfolio-87-kalman-filtered-means", "sortino": 0.8956, "title": "Kalman-Filtered Expected Returns", "x_active_share": 1.25, "x_expected_return": 0.0582, "x_kf_dispersion": 0.088145, "x_portfolio_vol": 0.102352}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.55%    10.18%    0.545
    11       6.65%    11.43%    0.582
    23       4.39%     9.09%    0.483
    41       5.03%     8.01%    0.628
    97       6.27%    14.89%    0.421
mean +/- sd      : 5.58% +/- 0.92%   Sharpe 0.532 +/- 0.082

[sensitivity] lookback sweep (n_paths=4000)
      lookback   ann yield   ann vol   Sharpe
            12       4.45%     9.01%    0.494
            24       4.51%     6.01%    0.751
            36       4.04%     5.18%    0.781
            60       5.55%    10.18%    0.545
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
5.58% with a Sharpe ratio of 0.55, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of -0.01 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`lookback`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `7` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
