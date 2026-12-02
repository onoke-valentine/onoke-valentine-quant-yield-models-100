# Wasserstein Distributionally-Robust Portfolio

**Model 77 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Treats the estimated moments themselves as uncertain and
optimises the worst case over a Wasserstein ball of return distributions
around the scenario sample.  For a mean-variance objective the robust
counterpart is the nominal programme plus a radius-scaled penalty on
portfolio volatility — explicit payment for the confidence radius of the
estimator.  Benchmarked against the equal-weighted naive book on the same
scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Ambiguity set.**  Let the true return distribution lie within Wasserstein
distance $\rho$ of the scenario empirical measure.  Mohajerin Esfahani-Kuhn
duality turns the distributionally-robust mean-variance problem into the
penalised deterministic programme

$$
\max_{\mathbf{w}}\;
\boldsymbol{\mu}_h^{\top}\mathbf{w}
 - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma_h\mathbf{w}
 - \gamma\,\rho\,\sqrt{\mathbf{w}^{\top}\Sigma_h\mathbf{w}}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max}.
$$

**Interpretation.**  The extra term $\gamma\rho\,\sigma_p$ is the worst-case
expected-return degradation over the ball: the larger the ambiguity radius
$\rho$, the more the solution flees volatility, smoothly interpolating
between the nominal mean-variance book ($\rho = 0$) and the
minimum-volatility book ($\rho \to \infty$).

**Solution.**  The objective is concave with gradient
$-\boldsymbol{\mu}_h + \gamma\Sigma_h\mathbf{w}
 + \gamma\rho\,\Sigma_h\mathbf{w}/\sigma_p$, so SLSQP solves it reliably;
the realised Sharpe ratio of the robust book is compared with the
equal-weight benchmark on identical simulated shocks.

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
| `wasserstein_radius` | `0.05` | Radius of the Wasserstein ambiguity ball. |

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
Wasserstein Distributionally-Robust Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.78%    +4.80%    0.788    1.360     -0.79%     -6.42%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.230   yield -2.46 bps   vol -6.40 bps
vs benchmark          : alpha +1.39% p.a.   beta 0.367
model diagnostics     : active_share=1.1, expected_return=0.0378901, portfolio_vol=0.0482173
hit rate (positive yr): 95.5%
BENCHMARK_JSON {"alpha": 0.013939, "ann_vol": 0.047991, "ann_yield": 0.037824, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.3674, "cvar95": -0.007897, "family": "portfolio", "hit_rate": 0.9553, "index": 77, "max_drawdown": -0.064181, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7881, "sharpe_uplift": 0.2304, "slug": "portfolio-77-wasserstein-distributionally-robust", "sortino": 1.3604, "title": "Wasserstein Distributionally-Robust Portfolio", "x_active_share": 1.1, "x_expected_return": 0.03789, "x_portfolio_vol": 0.048217}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.79%     4.80%    0.789
    11       3.71%     4.80%    0.772
    23       3.75%     4.80%    0.782
    41       3.72%     4.81%    0.773
    97       3.79%     4.80%    0.790
mean +/- sd      : 3.75% +/- 0.04%   Sharpe 0.781 +/- 0.009

[sensitivity] wasserstein_radius sweep (n_paths=4000)
wasserstein_radius   ann yield   ann vol   Sharpe
             0       7.29%    11.80%    0.618
          0.02       5.05%     6.85%    0.737
          0.05       3.79%     4.80%    0.789
           0.1       3.60%     4.63%    0.778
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
3.78% with a Sharpe ratio of 0.79, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.23 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`wasserstein_radius`) to show how the yield/risk trade-off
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
