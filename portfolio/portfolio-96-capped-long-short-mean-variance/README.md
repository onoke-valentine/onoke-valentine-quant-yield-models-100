# Capped Long-Short Mean-Variance with a Borrow Cost

**Model 96 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Extends the long-only universe by letting the optimiser sell short each name up to a cap and invest the proceeds, so the gross exposure exceeds the capital.  The short leg pays a borrow cost on its notional and the box constraints are handled by the same bisection projection as the capped simplex.  Shorting starts exactly where the long-only constraint binds: the names the long-only book holds at zero are sold to finance more of the low-beta, high-Sharpe names, which lowers the book's factor exposure.  The gain is small and fragile - every name carries a positive premium, so the long-only book is already close to optimal - and the sweep over the borrow cost shows the short leg disappearing once borrowing costs more than about 15 basis points a year.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The book solves

$$ \max_w\; \mu^{\top} w - b \, \textstyle\sum_k \max(0, -w_k) - \tfrac{\gamma}{2} w^{\top} \Sigma w \quad \text{s.t.}\quad \mathbf{1}^{\top} w = 1,\;\; -s \le w_k \le 1, $$

with $s$ the per-name short cap and $b$ the borrow cost; the long notional is $1 + \textstyle\sum_k \max(0, -w_k)$ and the gross exposure "
"$\sum_k |w_k|$.  The hinge $\max(0, -w_k)$ is smoothed by $\max(0, -w_k)^2 / (2\epsilon)$ with $\epsilon = 10^{-3}$ so the objective is "
"differentiable, and the solve is a FISTA projected gradient where the projection onto $\{\mathbf{1}^{\top} w = 1, -s \le w \le 1+s\}$ is a "
"bisection on the shift.  The borrow cost enters as a hinge on the short notional, so a name is sold short only while its risk-adjusted marginal return $\mu_k - \gamma (\Sigma w)_k$ falls below the multiplier on the budget constraint by more than $b$: the short leg survives only while $b$ is below the shadow value of the long-only constraint.  In the default universe that break-even is about $1.5 \times 10^{-3}$ a year, so a 1% borrow cost removes the short leg entirely and the book reverts to the long-only mean-variance solution."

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
| `short_cap` | `0.3` | Largest short position in any single name as a fraction of capital (0 = long-only); the model reports the resulting total short notional. |
| `borrow_cost` | `0.0` | Annual cost (decimal) paid on the short notional, on top of the return give-up. |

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
Capped Long-Short Mean-Variance with a Borrow Cost  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.46%    +7.11%    0.767    1.321     -1.33%     -9.55%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.210   yield -0.79 bps   vol -4.09 bps
vs benchmark          : alpha +2.20% p.a.   beta 0.507
model diagnostics     : active_share=1.43719, effective_n=2.10987, expected_return=0.0550455, gross_exposure=1.59625, long_notional=1.29812, number_of_shorts=3, portfolio_vol=0.0715091, sharpe_uplift=0.209587, short_notional=0.298124
hit rate (positive yr): 94.7%
BENCHMARK_JSON {"alpha": 0.02196, "ann_vol": 0.07115, "ann_yield": 0.054593, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.5069, "cvar95": -0.013279, "family": "portfolio", "hit_rate": 0.9473, "index": 96, "max_drawdown": -0.095499, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7673, "sharpe_uplift": 0.2096, "slug": "portfolio-96-capped-long-short-mean-variance", "sortino": 1.3206, "title": "Capped Long-Short Mean-Variance with a Borrow Cost", "x_active_share": 1.437191, "x_effective_n": 2.109873, "x_expected_return": 0.055045, "x_gross_exposure": 1.596248, "x_long_notional": 1.298124, "x_number_of_shorts": 3.0, "x_portfolio_vol": 0.071509, "x_sharpe_uplift": 0.209587, "x_short_notional": 0.298124}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.46%     7.12%    0.767
    11       5.37%     7.12%    0.754
    23       5.44%     7.12%    0.764
    41       5.36%     7.12%    0.753
    97       5.46%     7.12%    0.767
mean +/- sd      : 5.42% +/- 0.05%   Sharpe 0.761 +/- 0.007

[sensitivity] borrow_cost sweep (n_paths=4000)
   borrow_cost   ann yield   ann vol   Sharpe
             0       5.46%     7.12%    0.767
        0.0005       5.30%     6.90%    0.768
         0.001       5.16%     6.79%    0.760
         0.002       5.02%     6.78%    0.741
         0.005       5.02%     6.78%    0.741
          0.01       5.02%     6.78%    0.741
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
5.46% with a Sharpe ratio of 0.77, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.21 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`borrow_cost`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `14` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

Long-only constraints are a big part of why long-only mean-variance books disappoint: without shorts, the only way to under-weight an unattractive asset is to hold less of it, and the proceeds must go somewhere.  A 130/30 book is the standard relaxation; the borrow cost is what keeps the short leg honest.  Here the shorts land in the names the long-only book already holds at zero - the high-beta names with the lowest risk-adjusted marginal return - and finance longs in the low-beta, high-Sharpe names, so the book's beta falls.  But every name in this universe carries a positive premium, so the gain is worth only a few percent of Sharpe at a zero borrow cost and disappears entirely once borrowing costs more than about 15 basis points; the default therefore charges no borrow cost so the mechanism is visible, and the sweep prices it.  Extensions: a separate short cap per name, a margin/financing model with a levered long book, and a long-short version of the dynamic signal models.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
