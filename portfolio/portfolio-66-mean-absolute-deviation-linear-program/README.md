# Mean-Absolute-Deviation Linear Program (Konno-Yamazaki)

**Model 66 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Replaces variance with the mean absolute deviation of returns as the risk measure, which turns portfolio selection into a linear program solvable at the scale of thousands of scenarios.  Subject to a floor on expected return, the minimum-MAD book concentrates on the assets with the most stable returns - here, government bonds and cash-like instruments - and beats the equal-weighted book on Sharpe ratio with a fraction of its volatility.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

On a scenario set $X \in \mathbb{R}^{N\times K}$ of monthly returns with $\bar X$ the scenario
means, the mean absolute deviation of book $w$ is

$$ \mathrm{MAD}(w) = \frac{1}{N}\sum_{n}\big|X_n w - \bar X w\big| = \frac{1}{N}\sum_n \big|X^{c}_n w\big| , $$

with $X^c_n = X_n - \bar X$.  Lifting each absolute value to an auxiliary variable gives the
Konno-Yamazaki linear program

$$ \min_{w,u}\; \frac{1}{N}\sum_n u_n \quad\text{s.t.}\quad u_n \ge X^c_n w,\quad u_n \ge -X^c_n w,\quad
\bar X^{\top}w \ge R,\quad \mathbf{1}^{\top}w = 1,\quad 0 \le w \le c , $$

solved with HiGHS.  For elliptical returns $\mathrm{MAD} = \sqrt{2/\pi}\,\sigma$, so the MAD book
approximates the minimum-variance book while being far cheaper to solve; the return floor $R$
traces the efficient frontier in MAD-return space.  The equal-weight benchmark minimises nothing.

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
| `n_scenarios` | `500` | Number of historical monthly scenarios in the scenario set. |
| `history_seed` | `11` | Seed of the scenario draw. |
| `return_target` | `0.004` | Minimum expected monthly return required of the book (decimal per period). |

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
Mean-Absolute-Deviation Linear Program (Konno-Yamazaki)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.51%    +6.02%    0.749    1.282     -1.14%     -8.20%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.191   yield -1.74 bps   vol -5.18 bps
vs benchmark          : alpha +1.32% p.a.   beta 0.493
model diagnostics     : active_share=0.875923, effective_n=3.64808, expected_return=0.0452717, portfolio_vol=0.0604683, scenario_expected_return=0.048, scenario_mad=0.167064, sharpe_uplift=0.191011
hit rate (positive yr): 94.8%
BENCHMARK_JSON {"alpha": 0.013215, "ann_vol": 0.060186, "ann_yield": 0.045063, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.4926, "cvar95": -0.011425, "family": "portfolio", "hit_rate": 0.948, "index": 66, "max_drawdown": -0.082027, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7487, "sharpe_uplift": 0.191, "slug": "portfolio-66-mean-absolute-deviation-linear-program", "sortino": 1.2818, "title": "Mean-Absolute-Deviation Linear Program (Konno-Yamazaki)", "x_active_share": 0.875923, "x_effective_n": 3.648077, "x_expected_return": 0.045272, "x_portfolio_vol": 0.060468, "x_scenario_expected_return": 0.048, "x_scenario_mad": 0.167064, "x_sharpe_uplift": 0.191011}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.50%     6.02%    0.747
    11       4.41%     6.02%    0.732
    23       4.46%     6.02%    0.741
    41       4.41%     6.03%    0.731
    97       4.51%     6.02%    0.749
mean +/- sd      : 4.46% +/- 0.05%   Sharpe 0.740 +/- 0.008

[sensitivity] return_target sweep (n_paths=4000)
 return_target   ann yield   ann vol   Sharpe
             0       3.60%     4.63%    0.777
         0.002       3.60%     4.63%    0.777
         0.004       4.50%     6.02%    0.747
         0.006       6.30%     9.97%    0.632
         0.008       6.25%    11.19%    0.558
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
4.51% with a Sharpe ratio of 0.75, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.19 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`return_target`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `10` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

The LP is exact and fast: 500 scenarios and 8 assets solve in milliseconds, and the same code runs with 50,000 scenarios.  MAD and variance rank portfolios almost identically for near-normal returns; the difference appears with skewed scenarios, where MAD penalises large but rare losses less.  Extensions: lower-partial-moment variants (model 69), MAD with transaction costs as extra linear terms, and a mixed-integer cardinality constraint.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
