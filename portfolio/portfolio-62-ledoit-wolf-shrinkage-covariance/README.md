# Ledoit-Wolf Shrinkage-Covariance Portfolio

**Model 62 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Replaces the one-factor covariance with the Ledoit-Wolf
(2004) well-conditioned estimator learned from a scenario sample: the sample
covariance is shrunk towards a scaled-identity target with the
asymptotically optimal intensity, removing the estimation noise that makes
sample-covariance mean-variance portfolios unstable.  The shrunk covariance
then feeds the standard long-only mean-variance allocation, benchmarked
against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Estimator.**  From a scenario sample $\{\mathbf{R}_s\}$ with centred data
$X$, sample covariance $\hat{S} = X^{\top}X/S$ and average variance
$\bar{v} = \mathrm{tr}(\hat{S})/K$, the Ledoit-Wolf estimator shrinks towards
the scaled identity target $\bar{v}I$:

$$
\hat{S}_{\mathrm{LW}} \;=\; \delta\,\bar{v} I \;+\; (1 - \delta)\,\hat{S},
\qquad
\delta \;=\; \frac{\beta}{\gamma}\,\wedge\,1,
$$

where $\beta$ aggregates the sampling variation of the sample covariance
entries and $\gamma = \|\hat{S} - \bar{v}I\|_F^2 / K$ measures the dispersion
of the sample around the target; $\delta$ is chosen to minimise the expected
Frobenius loss, so the estimator is well-conditioned even in small samples.

**Allocation.**  The model's expected returns are combined with the annualised
shrunk covariance $\text{ppy}\,\hat{S}_{\mathrm{LW}}$ in the long-only
mean-variance programme; the weights are held over the horizon and the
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
| `estimation_scenarios` | `4000` | Size of the scenario sample the covariance is estimated on. |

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
Ledoit-Wolf Shrinkage-Covariance Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.35%   +11.86%    0.620    1.032     -4.02%    -16.68%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.062   yield +1.10 bps   vol +0.65 bps
vs benchmark          : alpha +1.08% p.a.   beta 1.002
model diagnostics     : active_share=1, expected_return=0.0762863, portfolio_vol=0.119058, shrinkage=0.0010685
hit rate (positive yr): 90.5%
BENCHMARK_JSON {"alpha": 0.010786, "ann_vol": 0.118552, "ann_yield": 0.073483, "benchmark_ann_vol": 0.11203, "benchmark_ann_yield": 0.062512, "benchmark_cvar95": -0.042695, "benchmark_sharpe": 0.558, "beta": 1.0019, "cvar95": -0.040169, "family": "portfolio", "hit_rate": 0.9053, "index": 62, "max_drawdown": -0.166825, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6198, "sharpe_uplift": 0.0618, "slug": "portfolio-62-ledoit-wolf-shrinkage-covariance", "sortino": 1.0321, "title": "Ledoit-Wolf Shrinkage-Covariance Portfolio", "x_active_share": 1.0, "x_expected_return": 0.076286, "x_portfolio_vol": 0.119058, "x_shrinkage": 0.001069}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.37%    11.85%    0.622
    11       7.25%    11.99%    0.605
    23       7.18%    11.61%    0.618
    41       7.21%    11.91%    0.605
    97       7.36%    11.90%    0.619
mean +/- sd      : 7.27% +/- 0.09%   Sharpe 0.614 +/- 0.008

[sensitivity] estimation_scenarios sweep (n_paths=4000)
estimation_scenarios   ann yield   ann vol   Sharpe
          1000       7.78%    12.94%    0.601
          2000       7.43%    12.04%    0.617
          4000       7.37%    11.85%    0.622
          8000       7.37%    11.94%    0.618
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
7.35% with a Sharpe ratio of 0.62, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.06 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`estimation_scenarios`) to show how the yield/risk trade-off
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
