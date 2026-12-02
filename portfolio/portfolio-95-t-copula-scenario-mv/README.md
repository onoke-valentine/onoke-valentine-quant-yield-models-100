# t-Copula Scenario Mean-Variance

**Model 95 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Generates the estimation scenarios from a multivariate
Student-t instead of a Gaussian: a common chi-square shock divides every
asset's innovation, producing the fat tails and tail dependence that real
asset returns exhibit.  Mean-variance weights are then computed on the
sample moments of the t scenarios — automatically more conservative because
the t distribution's variance exceeds the Gaussian's.  Benchmarked against
the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Scenario generator.**  Draw $\mathbf{z}_s \sim N(0, I_K)$ and
$\chi_s \sim \chi^2_\nu$ independently and set

$$
\mathbf{g}_s \;=\; \frac{\mathbf{z}_s}{\sqrt{\chi_s/\nu}},
\qquad
\mathbf{R}_s \;=\; \boldsymbol{\mu}_h + L\,\mathbf{g}_s,
$$

with $L$ the Cholesky factor of the per-period covariance $\Sigma_h$.  The
$\mathbf{g}_s$ are multivariate $t_\nu(0, I_K)$ margins: $\mathbb{E}[g] = 0$,
$\mathrm{Cov}(g) = \frac{\nu}{\nu - 2} I_K$ for $\nu > 2$, and the common
denominator induces tail dependence — extreme moves arrive together, as in
crashes.

**Allocation.**  The sample moments of the t scenarios,

$$
\hat{\boldsymbol{\mu}}_t = \frac{1}{S}\sum_s \mathbf{R}_s,
\qquad
\hat{S}_t = \frac{1}{S}\sum_s(\mathbf{R}_s - \hat{\boldsymbol{\mu}}_t)
(\mathbf{R}_s - \hat{\boldsymbol{\mu}}_t)^{\top},
$$

replace the Gaussian moments in the long-only mean-variance programme.  The
inflation factor $\nu/(\nu-2)$ and the co-crash structure shrink the
solution's appetite for the high-beta equity blocks.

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
| `estimation_scenarios` | `4000` | Number of t-distributed scenarios generated. |
| `nu` | `5.0` | Degrees of freedom of the Student-t (lower = fatter tails). |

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
t-Copula Scenario Mean-Variance  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.56%    +7.90%    0.704    1.193     -1.98%    -10.91%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.46%    -16.43%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.146   yield -0.70 bps   vol -3.31 bps
vs benchmark          : alpha +1.28% p.a.   beta 0.667
model diagnostics     : active_share=0.789924, expected_return=0.0564745, portfolio_vol=0.0792989, sample_kurtosis_proxy=4.92766e-06
hit rate (positive yr): 93.4%
BENCHMARK_JSON {"alpha": 0.012775, "ann_vol": 0.078964, "ann_yield": 0.055591, "benchmark_ann_vol": 0.112023, "benchmark_ann_yield": 0.062546, "benchmark_cvar95": -0.044636, "benchmark_sharpe": 0.5583, "beta": 0.6674, "cvar95": -0.019807, "family": "portfolio", "hit_rate": 0.9344, "index": 95, "max_drawdown": -0.109078, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.704, "sharpe_uplift": 0.1457, "slug": "portfolio-95-t-copula-scenario-mv", "sortino": 1.1935, "title": "t-Copula Scenario Mean-Variance", "x_active_share": 0.789924, "x_expected_return": 0.056475, "x_portfolio_vol": 0.079299, "x_sample_kurtosis_proxy": 5e-06}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.60%     7.89%    0.710
    11       6.14%     9.46%    0.649
    23       5.23%     7.35%    0.712
    41       4.80%     7.25%    0.662
    97       5.41%     7.61%    0.711
mean +/- sd      : 5.44% +/- 0.49%   Sharpe 0.689 +/- 0.031

[sensitivity] nu sweep (n_paths=4000)
            nu   ann yield   ann vol   Sharpe
             3       4.37%     5.66%    0.773
             5       5.60%     7.89%    0.710
             8       5.72%     8.13%    0.703
            15       6.24%     9.30%    0.671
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
5.56% with a Sharpe ratio of 0.70, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.15 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`nu`) to show how the yield/risk trade-off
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
