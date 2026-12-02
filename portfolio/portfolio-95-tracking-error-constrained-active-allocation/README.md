# Tracking-Error-Constrained Active Allocation versus Equal Weight

**Model 95 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The institutional form of the allocation problem: maximise expected return net of a variance penalty subject to a hard cap on the tracking error against the equal-weighted benchmark, which is the mandate under which most active managers operate.  The quadratic constraint is handled by a penalty method - the penalty weight is raised until the tracking error is within budget - inside the same capped projected-gradient solver used elsewhere in this collection.  Tight budgets reproduce the benchmark; loose ones recover the unconstrained mean-variance book; the sweep shows the active return bought per unit of tracking error.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With benchmark $w_b$ (equal weight), covariance $\Sigma$ and tracking-error budget $\tau$, the problem is the QCQP

$$ \max_{w}\; \mu^{\top} w - \tfrac{\gamma}{2} w^{\top} \Sigma w \quad \text{s.t.}\quad (w - w_b)^{\top} \Sigma (w - w_b) \le \tau^2,\;\; \mathbf{1}^{\top} w = 1,\;\; 0 \le w \le c . $$

The quadratic constraint is enforced with an exterior penalty: minimise $-\mu^{\top} w + \tfrac{\gamma}{2} w^{\top}\Sigma w + \tfrac{\rho}{2} [(w-w_b)^{\top}\Sigma(w-w_b) - \tau^2]_+^2$ "
"on the capped simplex by projected gradient, then multiply $\rho$ by three until the constraint holds within $10^{-6}$.  The "
"first-order condition makes the solution a mean-variance book with an *effective* risk aversion that rises with the active "
"position: the constraint is the limit on how far from the benchmark the information in $\mu$ is allowed to push the book."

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
| `risk_aversion` | `8.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `tracking_error` | `0.05` | Maximum annualised tracking error of the book against the equal-weighted benchmark. |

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
Tracking-Error-Constrained Active Allocation versus Equal Weight  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.31%    +7.34%    0.723    1.232     -1.61%    -10.04%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.165   yield -0.94 bps   vol -3.86 bps
vs benchmark          : alpha +1.35% p.a.   beta 0.616
model diagnostics     : active_share=0.874331, effective_n=3.83407, expected_active_return=-0.0117866, expected_return=0.0537134, portfolio_vol=0.0737419, sharpe_uplift=0.165477, tracking_error=0.05, tracking_error_budget=0.05
hit rate (positive yr): 93.9%
BENCHMARK_JSON {"alpha": 0.013494, "ann_vol": 0.073407, "ann_yield": 0.053087, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.6158, "cvar95": -0.016069, "family": "portfolio", "hit_rate": 0.9386, "index": 95, "max_drawdown": -0.100389, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7232, "sharpe_uplift": 0.1655, "slug": "portfolio-95-tracking-error-constrained-active-allocation", "sortino": 1.2315, "title": "Tracking-Error-Constrained Active Allocation versus Equal Weight", "x_active_share": 0.874331, "x_effective_n": 3.834066, "x_expected_active_return": -0.011787, "x_expected_return": 0.053713, "x_portfolio_vol": 0.073742, "x_sharpe_uplift": 0.165477, "x_tracking_error": 0.05, "x_tracking_error_budget": 0.05}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.30%     7.34%    0.722
    11       5.21%     7.34%    0.710
    23       5.26%     7.34%    0.717
    41       5.20%     7.35%    0.707
    97       5.33%     7.34%    0.726
mean +/- sd      : 5.26% +/- 0.06%   Sharpe 0.716 +/- 0.008

[sensitivity] tracking_error sweep (n_paths=4000)
tracking_error   ann yield   ann vol   Sharpe
          0.02       6.06%     9.70%    0.625
          0.04       5.66%     8.20%    0.691
          0.06       5.06%     6.87%    0.737
           0.1       5.06%     6.87%    0.737
           0.2       5.06%     6.87%    0.737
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
5.31% with a Sharpe ratio of 0.72, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.17 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`tracking_error`) to show how the yield/risk trade-off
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

A tracking-error constraint is the cleanest way to express 'be active, but not too different from the benchmark'; the information ratio of the book is the quantity to watch, and the model's tracking-error diagnostic shows how much of the budget the solution actually uses.  The penalty method is not the fastest way to solve a QCQP (a second-order cone solver would be), but it reuses the capped-simplex machinery and converges in a few outer iterations.  Extensions: a constraint on active *weights* (box relative to the benchmark) in addition to tracking error, a transaction-cost penalty on the distance from the *current* book rather than from the benchmark, and a dynamic version with the signal of model 71 as the source of active return.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
