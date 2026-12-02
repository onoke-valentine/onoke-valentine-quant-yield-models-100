# CVaR-Constrained Maximum-Return Linear Program

**Model 70 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The risk-budgeting complement of minimum-CVaR: maximise the expected return subject to the 95% expected shortfall staying inside a budget.  A tight budget forces the book into the defensive assets and produces a high Sharpe ratio; a loose budget lets it chase the highest-mean assets and the Sharpe ratio falls towards the equal-weight benchmark's.  The whole trade-off is one linear program and one scalar.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With the Rockafellar-Uryasev representation the constraint $\mathrm{CVaR}_\alpha(w) \le B$ is

$$ \exists\,\zeta:\quad \zeta + \frac{1}{(1-\alpha)N}\sum_n u_n \le B,\qquad u_n \ge -X_n w - \zeta,\quad u_n \ge 0 , $$

so the risk-budgeted problem is the LP

$$ \max_{w,\zeta,u}\; \bar X^{\top}w \quad\text{s.t.}\quad
\zeta + \frac{1}{(1-\alpha)N}\sum_n u_n \le B,\quad u_n + X_n w + \zeta \ge 0,\quad u_n \ge 0,\quad
\mathbf{1}^{\top}w = 1,\ 0 \le w \le c . $$

Because CVaR is a coherent risk measure the feasible set is convex and the LP is exact.  The
budget $B$ traces the return-CVaR efficient frontier: as $B \to \infty$ the solution tends to the
maximum-return book (all weight in the highest-mean asset, subject to the cap), and as $B$
tightens the solution tends towards the minimum-CVaR book of model 63.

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
| `cvar_alpha` | `0.95` | Confidence level of the CVaR constraint. |
| `cvar_budget` | `0.035` | Maximum allowed CVaR of the monthly loss (decimal per period). |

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
CVaR-Constrained Maximum-Return Linear Program  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.88%    +6.67%    0.732    1.248     -1.38%     -9.13%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.174   yield -1.37 bps   vol -4.53 bps
vs benchmark          : alpha +1.35% p.a.   beta 0.548
model diagnostics     : active_share=0.97714, benchmark_cvar=0.745488, budget_feasible=1, effective_n=3.54624, expected_return=0.0491226, portfolio_vol=0.0669732, scenario_cvar=0.416282, scenario_expected_return=0.0516386, sharpe_uplift=0.174139
hit rate (positive yr): 94.2%
BENCHMARK_JSON {"alpha": 0.013493, "ann_vol": 0.066662, "ann_yield": 0.048787, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.5476, "cvar95": -0.013847, "family": "portfolio", "hit_rate": 0.9417, "index": 70, "max_drawdown": -0.091335, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7319, "sharpe_uplift": 0.1741, "slug": "portfolio-70-cvar-constrained-max-return", "sortino": 1.2484, "title": "CVaR-Constrained Maximum-Return Linear Program", "x_active_share": 0.97714, "x_benchmark_cvar": 0.745488, "x_budget_feasible": 1.0, "x_effective_n": 3.546243, "x_expected_return": 0.049123, "x_portfolio_vol": 0.066973, "x_scenario_cvar": 0.416282, "x_scenario_expected_return": 0.051639, "x_sharpe_uplift": 0.174139}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.86%     6.67%    0.729
    11       4.77%     6.67%    0.715
    23       4.82%     6.67%    0.724
    41       4.76%     6.68%    0.714
    97       4.88%     6.66%    0.732
mean +/- sd      : 4.82% +/- 0.05%   Sharpe 0.723 +/- 0.008

[sensitivity] cvar_budget sweep (n_paths=4000)
   cvar_budget   ann yield   ann vol   Sharpe
          0.03       4.35%     5.78%    0.754
         0.035       4.86%     6.67%    0.729
          0.04       5.26%     7.67%    0.686
          0.05       5.81%     9.78%    0.594
          0.08       8.49%    14.96%    0.568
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
4.88% with a Sharpe ratio of 0.73, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.17 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`cvar_budget`) to show how the yield/risk trade-off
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

Risk budgets are how most institutional mandates are actually expressed - a tracking-error or expected-shortfall limit - so this is the practical twin of the minimum-CVaR model.  The scenario CVaR is an in-sample number; the out-of-sample performance is what the benchmark block reports.  Extensions: budgets on several confidence levels at once, a variance budget in addition, and robustness to scenario re-weighting.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
