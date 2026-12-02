# EWMA-Covariance Portfolio (RiskMetrics)

**Model 88 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Replaces the static covariance with the exponentially weighted
moving average estimator of RiskMetrics: each month's demeaned outer product
enters with geometrically decaying weight, so the risk model responds to
recent volatility while remaining a single scalar recursion.  The EWMA
covariance feeds the standard long-only mean-variance allocation, benchmarked
against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Estimator.**  With decay factor $\lambda$ and demeaned returns
$\mathbf{x}_t = \mathbf{R}_t - \boldsymbol{\mu}_h$, the EWMA covariance
recursion is

$$
\Sigma^{\mathrm{EWMA}}_t \;=\;
\lambda\,\Sigma^{\mathrm{EWMA}}_{t-1}
   + (1 - \lambda)\,\mathbf{x}_t\mathbf{x}_t^{\top},
$$

initialised at the sample covariance of the first observations.  The implied
weight of an observation $j$ periods old is
$(1-\lambda)\lambda^{j}$ — an exponential forgetting profile with effective
memory $1/(1-\lambda)$ periods, the J.P. Morgan RiskMetrics convention with
$\lambda = 0.94$ at the monthly horizon.

**Allocation.**  The model's expected returns are combined with the annualised
EWMA covariance $\text{ppy}\,\Sigma^{\mathrm{EWMA}}_H$ in the long-only
mean-variance programme.  When the synthetic history ends in a turbulent
stretch the EWMA covariance inflates the equity blocks and the solution
de-risks — volatility clustering enters the weights through the estimator.

**Risk-adjusted yield.**  The weights are held over the horizon and the
realised Sharpe ratio is compared with the equal-weight benchmark on
identical shocks.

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
| `lookback` | `60` | Length of the synthetic history the recursion runs on, in months. |
| `ewma_lambda` | `0.94` | RiskMetrics decay factor of the EWMA recursion. |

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
EWMA-Covariance Portfolio (RiskMetrics)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.14%   +13.99%    0.582    0.962     -5.28%    -19.82%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.31%    -16.41%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.024   yield +1.89 bps   vol +2.79 bps
vs benchmark          : alpha +0.79% p.a.   beta 1.193
model diagnostics     : active_share=1.12912, ewma_vol=0.125972, expected_return=0.085868, portfolio_vol=0.140519
hit rate (positive yr): 88.9%
BENCHMARK_JSON {"alpha": 0.007865, "ann_vol": 0.139903, "ann_yield": 0.08143, "benchmark_ann_vol": 0.112004, "benchmark_ann_yield": 0.062521, "benchmark_cvar95": -0.043088, "benchmark_sharpe": 0.5582, "beta": 1.1926, "cvar95": -0.052752, "family": "portfolio", "hit_rate": 0.8892, "index": 88, "max_drawdown": -0.198232, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.582, "sharpe_uplift": 0.0238, "slug": "portfolio-88-ewma-covariance-riskmetrics", "sortino": 0.9619, "title": "EWMA-Covariance Portfolio (RiskMetrics)", "x_active_share": 1.129122, "x_ewma_vol": 0.125972, "x_expected_return": 0.085868, "x_portfolio_vol": 0.140519}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.13%    13.98%    0.581
    11       6.23%    10.51%    0.593
    23       7.14%    11.87%    0.602
    41       7.29%    12.32%    0.592
    97       6.22%     9.40%    0.662
mean +/- sd      : 7.00% +/- 0.80%   Sharpe 0.606 +/- 0.032

[sensitivity] ewma_lambda sweep (n_paths=4000)
   ewma_lambda   ann yield   ann vol   Sharpe
           0.9       8.40%    14.68%    0.572
          0.94       8.13%    13.98%    0.581
          0.97       7.85%    13.20%    0.595
          0.99       7.68%    12.74%    0.602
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
8.14% with a Sharpe ratio of 0.58, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.02 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`ewma_lambda`) to show how the yield/risk trade-off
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
