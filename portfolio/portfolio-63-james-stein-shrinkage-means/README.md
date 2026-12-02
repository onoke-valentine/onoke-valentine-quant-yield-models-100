# James-Stein Shrinkage-Means Portfolio

**Model 63 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Shrinks the scenario-sample expected returns toward their grand
mean with the positive-part James-Stein factor before optimising: the
plug-in sample means are the noisiest input of mean-variance optimisation,
and the JS estimator provably dominates them in total squared error whenever
more than two assets are held.  The shrunk means feed the long-only
mean-variance rule, benchmarked against the equal-weighted naive book on the
same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Estimator.**  With sample means $\hat{\mathbf{m}}$ from $S$ scenarios and
grand mean $\bar{m} = \mathbf{1}^{\top}\hat{\mathbf{m}}/K$, the positive-part
James-Stein estimator is

$$
\hat{\boldsymbol{\mu}}_{\mathrm{JS}}
 \;=\; \bar{m}\,\mathbf{1}
     + \max\!\Big(0,\; 1 - \frac{(K-2)\,\bar{\sigma}^2}
     {\|\hat{\mathbf{m}} - \bar{m}\mathbf{1}\|^2}\Big)
       \big(\hat{\mathbf{m}} - \bar{m}\mathbf{1}\big),
$$

where $\bar{\sigma}^2$ is the average sampling variance of the mean
estimates.  The shrinkage factor is a continuous version of "discard the
signal when it is weaker than the noise": dispersed, significant sample
differences survive almost intact while noise is flattened to the grand mean.

**Allocation.**  The annualised shrunk means
$\text{ppy}\,\hat{\boldsymbol{\mu}}_{\mathrm{JS}}$ replace the model's
expected returns in the long-only mean-variance programme; the weights are
held over the horizon and the realised Sharpe ratio is compared with the
equal-weight benchmark on identical shocks.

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
| `estimation_scenarios` | `4000` | Size of the scenario sample the means are estimated on. |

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
James-Stein Shrinkage-Means Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.82%    +8.52%    0.683    1.152     -2.33%    -11.84%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.125   yield -0.43 bps   vol -2.68 bps
vs benchmark          : alpha +1.30% p.a.   beta 0.707
model diagnostics     : active_share=1.13605, expected_return=0.0593581, portfolio_vol=0.085627, shrinkage_factor=0.870568
hit rate (positive yr): 92.5%
BENCHMARK_JSON {"alpha": 0.013044, "ann_vol": 0.085231, "ann_yield": 0.058196, "benchmark_ann_vol": 0.11203, "benchmark_ann_yield": 0.062512, "benchmark_cvar95": -0.042695, "benchmark_sharpe": 0.558, "beta": 0.7074, "cvar95": -0.023337, "family": "portfolio", "hit_rate": 0.9251, "index": 63, "max_drawdown": -0.11841, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6828, "sharpe_uplift": 0.1248, "slug": "portfolio-63-james-stein-shrinkage-means", "sortino": 1.1517, "title": "James-Stein Shrinkage-Means Portfolio", "x_active_share": 1.136045, "x_expected_return": 0.059358, "x_portfolio_vol": 0.085627, "x_shrinkage_factor": 0.870568}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.85%     8.53%    0.686
    11       7.60%    12.87%    0.591
    23       6.94%    11.06%    0.628
    41       6.30%    10.41%    0.605
    97       7.44%    12.11%    0.615
mean +/- sd      : 6.83% +/- 0.75%   Sharpe 0.625 +/- 0.037

[sensitivity] estimation_scenarios sweep (n_paths=4000)
estimation_scenarios   ann yield   ann vol   Sharpe
          1000       4.86%     6.95%    0.700
          2000       4.91%     6.89%    0.712
          4000       5.85%     8.53%    0.686
          8000       6.33%     9.73%    0.651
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
5.82% with a Sharpe ratio of 0.68, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.12 Sharpe points.**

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
