# Minimum-CVaR Scenario Linear Program

**Model 63 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Chooses the long-only book that minimises the Conditional Value at Risk (expected shortfall) of the scenario losses subject to a floor on the expected return, solved exactly as a linear program with the Rockafellar-Uryasev formulation.  Unlike variance, CVaR focuses the risk budget on the tail of the loss distribution, so the book steers away from the assets that drive the worst scenarios - here, the high-beta equities.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

On a scenario set $X \in \mathbb{R}^{N\times K}$ of monthly returns with losses
$L_n(w) = -X_n w$, the CVaR at level $\alpha$ is

$$ \mathrm{CVaR}_\alpha(w) = \min_{\zeta}\; \zeta + \frac{1}{(1-\alpha)N}\sum_{n}\big[L_n(w) - \zeta\big]^{+} , $$

the Rockafellar-Uryasev representation, which is exact and convex.  Introducing
$u_n \ge L_n(w) - \zeta$, $u_n \ge 0$ gives the linear program

$$ \min_{w,\zeta,u}\; \zeta + \frac{1}{(1-\alpha)N}\sum_n u_n
\quad\text{s.t.}\quad u_n + X_n w + \zeta \ge 0,\quad \bar X^{\top}w \ge R,\quad \mathbf{1}^{\top}w = 1,\ 0 \le w \le c , $$

solved with the HiGHS simplex/interior-point solver.  The scenario set is the finite history
the model sees; the book is then evaluated on fresh paths from the true process against the
equal-weight benchmark, whose CVaR is not controlled at all.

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
| `cvar_alpha` | `0.95` | Confidence level of the CVaR (0.95 = expected loss in the worst 5% of scenarios). |
| `return_target` | `0.0` | Minimum expected monthly return required of the book (decimal per period). |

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
Minimum-CVaR Scenario Linear Program  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.59%    +4.63%    0.777    1.337     -0.69%     -6.26%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.219   yield -2.65 bps   vol -6.57 bps
vs benchmark          : alpha +1.36% p.a.   beta 0.345
model diagnostics     : active_share=1.25, effective_n=2.77778, expected_return=0.036, portfolio_vol=0.0464758, scenario_cvar=0.295919, scenario_expected_return=0.0372535, sharpe_uplift=0.219081
hit rate (positive yr): 95.6%
BENCHMARK_JSON {"alpha": 0.013555, "ann_vol": 0.04627, "ann_yield": 0.035942, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.3447, "cvar95": -0.006902, "family": "portfolio", "hit_rate": 0.9556, "index": 63, "max_drawdown": -0.062628, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7768, "sharpe_uplift": 0.2191, "slug": "portfolio-63-cvar-scenario-linear-program", "sortino": 1.3374, "title": "Minimum-CVaR Scenario Linear Program", "x_active_share": 1.25, "x_effective_n": 2.777778, "x_expected_return": 0.036, "x_portfolio_vol": 0.046476, "x_scenario_cvar": 0.295919, "x_scenario_expected_return": 0.037254, "x_sharpe_uplift": 0.219081}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.60%     4.63%    0.777
    11       3.52%     4.62%    0.762
    23       3.56%     4.63%    0.770
    41       3.53%     4.64%    0.762
    97       3.61%     4.63%    0.779
mean +/- sd      : 3.56% +/- 0.04%   Sharpe 0.770 +/- 0.008

[sensitivity] cvar_alpha sweep (n_paths=4000)
    cvar_alpha   ann yield   ann vol   Sharpe
           0.9       3.60%     4.63%    0.777
          0.93       3.60%     4.63%    0.777
          0.95       3.60%     4.63%    0.777
          0.97       3.60%     4.63%    0.777
          0.99       3.60%     4.63%    0.777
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
3.59% with a Sharpe ratio of 0.78, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.22 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`cvar_alpha`) to show how the yield/risk trade-off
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

CVaR minimisation with a return floor is coherent (CVaR is a coherent risk measure, unlike VaR) and is the textbook alternative to variance.  The scenario set is small (500 months) so the LP is solved in milliseconds; with tens of thousands of scenarios the same formulation still works with an interior-point solver.  Extensions: a mixture of scenario sets for different regimes, CVaR constraints on top of a variance objective (model 70), and robustness to scenario-weight uncertainty.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
