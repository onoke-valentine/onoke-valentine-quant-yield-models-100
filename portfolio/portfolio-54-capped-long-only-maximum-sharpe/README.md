# Capped Long-Only Maximum-Sharpe (Tangency) Allocation

**Model 54 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The portfolio on the efficient frontier with the highest Sharpe ratio, mu'w / sqrt(w'Sigma w), subject to long-only, fully-invested and a position cap. It is the single-period portfolio a mean-variance investor should hold if she can also lend or borrow at the risk-free rate, and the portfolio every risk-aversion-specific mean-variance book rotates towards as gamma falls.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The capped tangency portfolio solves

$$ \max_{w}\; \frac{\mu^{\top}w}{\sqrt{w^{\top}\Sigma w}} \quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\quad 0 \le w_k \le c . $$

Without the caps the solution is $w \propto \Sigma^{-1}\mu$, which is long in the high-Sharpe
assets and short in the low ones; long-only and the cap change the answer materially.  The
objective is quasi-concave on the feasible set (it is the ratio of a linear and a convex
positive function), and a key property is that the capped tangency portfolio is the capped
mean-variance portfolio for the risk aversion $\gamma^\*$ at which the mean-variance
portfolio's Sharpe ratio is maximal:

$$ \gamma^* = \arg\max_{\gamma}\; \mathrm{Sh}\big(w_{\mathrm{MV}}(\gamma)\big), \qquad
w_{\mathrm{MV}}(\gamma) = \arg\max_w \mu^{\top}w - \tfrac{\gamma}{2} w^{\top}\Sigma w . $$

The search is one-dimensional in $\log\gamma$ and is solved by golden-section over
$[10^{-3}, 10^{4}]$, with each $w_{\mathrm{MV}}(\gamma)$ obtained by accelerated projected
gradient.  The benchmark, equal capital in every asset, has a Sharpe ratio strictly below the
tangency portfolio's.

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
Capped Long-Only Maximum-Sharpe (Tangency) Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.92%    +4.96%    0.790    1.364     -0.71%     -6.66%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.232   yield -2.33 bps   vol -6.24 bps
vs benchmark          : alpha +1.42% p.a.   beta 0.385
model diagnostics     : active_share=1.1, expected_return=0.0392639, portfolio_vol=0.0498668, sharpe_uplift=0.231815
hit rate (positive yr): 95.8%
BENCHMARK_JSON {"alpha": 0.014159, "ann_vol": 0.049642, "ann_yield": 0.039194, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.3853, "cvar95": -0.007101, "family": "portfolio", "hit_rate": 0.9578, "index": 54, "max_drawdown": -0.0666, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7895, "sharpe_uplift": 0.2318, "slug": "portfolio-54-capped-long-only-maximum-sharpe", "sortino": 1.3641, "title": "Capped Long-Only Maximum-Sharpe (Tangency) Allocation", "x_active_share": 1.1, "x_expected_return": 0.039264, "x_portfolio_vol": 0.049867, "x_sharpe_uplift": 0.231815}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.92%     4.97%    0.790
    11       3.84%     4.96%    0.774
    23       3.89%     4.96%    0.783
    41       3.85%     4.98%    0.774
    97       3.93%     4.97%    0.791
mean +/- sd      : 3.89% +/- 0.04%   Sharpe 0.782 +/- 0.008

[sensitivity] max_weight sweep (n_paths=4000)
    max_weight   ann yield   ann vol   Sharpe
          0.13       6.23%    10.88%    0.573
           0.2       5.50%     8.11%    0.678
           0.3       4.09%     5.60%    0.731
           0.4       3.92%     4.97%    0.790
           0.6       3.62%     4.44%    0.814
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
3.92% with a Sharpe ratio of 0.79, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.23 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`max_weight`) to show how the yield/risk trade-off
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

The maximum-Sharpe book is concentrated: in this universe it wants more than 40% in government bonds and cash-like, so the cap binds and the sweep over the cap shows the Sharpe ratio rising as the cap is relaxed.  This is a feature of the illustrative calibration (bonds and cash have the highest unconditional Sharpe ratios), not a claim about live markets.  Extensions: a risk-free rate and a lending/borrowing spread, estimation error in mu, and cardinality constraints.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
