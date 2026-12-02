# Statistical-Factor-Model Portfolio

**Model 93 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Fits a statistical factor model by principal components — the
leading eigenvectors are the factors, everything left is idiosyncratic —
and rebuilds the covariance as factor covariances plus a diagonal residual
term before running mean-variance on it.  Factor structuring removes the
noise a full sample covariance would inject, keeping the allocation sensitive
to the real common risks.  Benchmarked against the equal-weighted naive book
on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Factor structure.**  From the scenario sample compute
$\hat{S} = V\Lambda V^{\top}$ and keep the leading $m$ components
$V_m \in \mathbb{R}^{K \times m}$, $\Lambda_m = \mathrm{diag}(\lambda_1, \dots, \lambda_m)$.
The factor-model covariance replaces the sample covariance by

$$
\Sigma^{\mathrm{FM}} \;=\;
V_m\,\Lambda_m\,V_m^{\top} \;+\; D,
\qquad
D \;=\; \mathrm{diag}\!\Big(\mathrm{diag}(\hat{S}) -
   \mathrm{diag}\big(V_m\Lambda_mV_m^{\top}\big)\Big),
$$

i.e. common variation through the $m$ factors and asset-specific variation
through the diagonal residual — the Ross arbitrage-pricing structure
estimated purely statistically.

**Allocation.**  Long-only mean-variance on the model's expected returns and
the annualised factor-model covariance
$\text{ppy}\,\Sigma^{\mathrm{FM}}$ with the shared risk aversion and caps.
Dropping the minor components acts as a structured shrinkage: pairwise
co-movement is assumed to flow only through the $m$ common factors, which
stabilises the inverse the optimiser implicitly computes.

**Risk-adjusted yield.**  The weights are held over the horizon and compared
with the equal-weight benchmark on identical shocks.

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
| `estimation_scenarios` | `4000` | Size of the scenario sample the factor model is fitted on. |
| `n_factors` | `3` | Number of principal components kept as factors. |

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
Statistical-Factor-Model Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.28%   +11.70%    0.622    1.036     -3.94%    -16.46%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.064   yield +1.03 bps   vol +0.49 bps
vs benchmark          : alpha +1.09% p.a.   beta 0.988
model diagnostics     : active_share=1, expected_return=0.0754964, portfolio_vol=0.117462, variance_explained=0.906421
hit rate (positive yr): 90.6%
BENCHMARK_JSON {"alpha": 0.010889, "ann_vol": 0.116969, "ann_yield": 0.072774, "benchmark_ann_vol": 0.11203, "benchmark_ann_yield": 0.062512, "benchmark_cvar95": -0.042695, "benchmark_sharpe": 0.558, "beta": 0.988, "cvar95": -0.039358, "family": "portfolio", "hit_rate": 0.9058, "index": 93, "max_drawdown": -0.164592, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6222, "sharpe_uplift": 0.0642, "slug": "portfolio-93-statistical-factor-model", "sortino": 1.0365, "title": "Statistical-Factor-Model Portfolio", "x_active_share": 1.0, "x_expected_return": 0.075496, "x_portfolio_vol": 0.117462, "x_variance_explained": 0.906421}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.30%    11.69%    0.625
    11       7.20%    11.84%    0.608
    23       7.12%    11.47%    0.621
    41       7.14%    11.75%    0.607
    97       7.31%    11.79%    0.620
mean +/- sd      : 7.21% +/- 0.09%   Sharpe 0.616 +/- 0.008

[sensitivity] n_factors sweep (n_paths=4000)
     n_factors   ann yield   ann vol   Sharpe
             1       7.34%    11.85%    0.620
             2       7.10%    11.44%    0.621
             3       7.30%    11.69%    0.625
             5       7.38%    11.87%    0.621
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
7.28% with a Sharpe ratio of 0.62, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.06 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`n_factors`) to show how the yield/risk trade-off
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
