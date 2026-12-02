# Risk Parity on an Estimated Covariance

**Model 60 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Risk parity needs only the covariance matrix, but in practice that matrix is estimated from a finite history.  This model estimates Sigma from 60 monthly observations, solves the equal-risk-contribution problem on the estimate, and is evaluated on fresh scenarios from the true process.  Because risk parity is a smooth, low-sensitivity function of Sigma, the estimated book keeps almost all of the edge of the oracle risk-parity book over equal weight.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

From $M$ observations $X_m \sim N(h\mu, h\Sigma)$ the sample covariance is
$\hat\Sigma = \tfrac1M\sum_m (X_m-\bar X)(X_m-\bar X)^{\top}$.  The equal-risk-contribution
weights are the solution of

$$ w_i (\hat\Sigma w)_i = w_j (\hat\Sigma w)_j \quad \forall\, i, j, \qquad \mathbf{1}^{\top}w = 1,\ w \ge 0, $$

found by the cyclical-coordinate method (positive root of
$\hat\Sigma_{ii} w_i^2 + w_i\sum_{j\ne i}\hat\Sigma_{ij}w_j - \tfrac{w^{\top}\hat\Sigma w}{K} = 0$).
The book is then evaluated on the *true* process: the realised risk contributions are
$w_i(\Sigma w)_i / w^{\top}\Sigma w$, which are no longer exactly equal, and their dispersion
is a direct measure of the estimation cost.  The equal-weight benchmark needs no estimate
and is again the hurdle.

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
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `n_obs` | `60` | Length (months) of the return history used to estimate the covariance. |
| `history_seed` | `11` | Seed of the history draw. |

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
Risk Parity on an Estimated Covariance  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.57%    +6.60%    0.692    1.169     -1.59%     -9.25%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.134   yield -1.67 bps   vol -4.60 bps
vs benchmark          : alpha +0.91% p.a.   beta 0.570
model diagnostics     : active_share=0.722157, covariance_error=0.218734, expected_return=0.0463683, portfolio_vol=0.0663295, risk_contribution_dispersion=0.0110246, sharpe_uplift=0.134487
hit rate (positive yr): 93.6%
BENCHMARK_JSON {"alpha": 0.009072, "ann_vol": 0.06605, "ann_yield": 0.04572, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.5697, "cvar95": -0.015946, "family": "portfolio", "hit_rate": 0.9358, "index": 60, "max_drawdown": -0.092512, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6922, "sharpe_uplift": 0.1345, "slug": "portfolio-60-estimated-covariance-risk-parity", "sortino": 1.169, "title": "Risk Parity on an Estimated Covariance", "x_active_share": 0.722157, "x_covariance_error": 0.218734, "x_expected_return": 0.046368, "x_portfolio_vol": 0.06633, "x_risk_contribution_dispersion": 0.011025, "x_sharpe_uplift": 0.134487}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.58%     6.60%    0.694
    11       4.49%     6.60%    0.680
    23       4.53%     6.60%    0.686
    41       4.49%     6.61%    0.678
    97       4.62%     6.61%    0.699
mean +/- sd      : 4.54% +/- 0.06%   Sharpe 0.687 +/- 0.009

[sensitivity] n_obs sweep (n_paths=4000)
         n_obs   ann yield   ann vol   Sharpe
            24       4.59%     6.67%    0.687
            36       4.60%     6.65%    0.691
            60       4.58%     6.60%    0.694
           120       4.72%     6.97%    0.677
           240       4.69%     6.85%    0.685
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
4.57% with a Sharpe ratio of 0.69, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.13 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`n_obs`) to show how the yield/risk trade-off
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

Risk parity's robustness to estimation error is the point of this model: the sweep over `n_obs` shows the Sharpe uplift barely moving between 24 and 240 observations, in sharp contrast to the mean-variance models where the expected-return error dominates.  Extensions: a shrunk covariance, a factor-structured covariance, and non-equal risk budgets.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
