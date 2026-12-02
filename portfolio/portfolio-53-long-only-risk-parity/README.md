# Long-Only Risk-Parity Allocation

**Model 53 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Risk parity allocates capital so that every asset class contributes the same share of portfolio variance, rather than the same share of capital.  Compared with the equal-weighted book it shifts weight from the high-beta equities to bonds and cash-like instruments, which lowers volatility and raises the Sharpe ratio while keeping every asset in the book.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The risk contribution of asset $k$ is $RC_k = w_k (\Sigma w)_k / (w^{\top}\Sigma w)$, and the
risk-parity book equalises them, $RC_k = 1/K$.  It is the unique minimiser (up to scaling) of
the convex function

$$ f(w) = \sum_{i}\sum_{j}\big(w_i(\Sigma w)_i - w_j(\Sigma w)_j\big)^2 , $$

and the first-order condition with respect to a single coordinate $w_i$ (others fixed) is the
quadratic

$$ \Sigma_{ii}\,w_i^{2} + w_i \sum_{j\ne i}\Sigma_{ij}w_j - \frac{w^{\top}\Sigma w}{K} = 0 , $$

whose positive root gives the cyclical-coordinate update (Griveau-Billion, Richard & Roncalli,
2013).  The iteration is a fixed point of a contraction and converges linearly; with equal
correlations and no caps the solution reduces to the inverse-volatility weights
$w_k \propto 1/\sigma_k$.  The benchmark is equal-weight *capital*, which over-weights the
high-volatility assets in risk terms.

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
Long-Only Risk-Parity Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.03%    +7.71%    0.652    1.091     -2.19%    -10.98%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.094   yield -1.22 bps   vol -3.49 bps
vs benchmark          : alpha +0.69% p.a.   beta 0.678
model diagnostics     : active_share=0.526058, expected_return=0.0512635, portfolio_vol=0.0773995, sharpe_uplift=0.094261
hit rate (positive yr): 92.1%
BENCHMARK_JSON {"alpha": 0.006894, "ann_vol": 0.077074, "ann_yield": 0.05025, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.6784, "cvar95": -0.0219, "family": "portfolio", "hit_rate": 0.9208, "index": 53, "max_drawdown": -0.109754, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.652, "sharpe_uplift": 0.0943, "slug": "portfolio-53-long-only-risk-parity", "sortino": 1.0911, "title": "Long-Only Risk-Parity Allocation", "x_active_share": 0.526058, "x_expected_return": 0.051263, "x_portfolio_vol": 0.077399, "x_sharpe_uplift": 0.094261}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.02%     7.70%    0.652
    11       4.92%     7.70%    0.639
    23       4.97%     7.70%    0.645
    41       4.91%     7.72%    0.637
    97       5.07%     7.71%    0.658
mean +/- sd      : 4.98% +/- 0.07%   Sharpe 0.646 +/- 0.009

[sensitivity] max_weight sweep (n_paths=4000)
    max_weight   ann yield   ann vol   Sharpe
           0.2       5.50%     9.04%    0.609
           0.3       5.19%     8.15%    0.636
           0.4       5.02%     7.70%    0.652
           0.6       4.77%     7.03%    0.678
             1       4.77%     7.03%    0.678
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
5.03% with a Sharpe ratio of 0.65, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.09 Sharpe points.**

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

The cap matters here only when it binds: in this universe the risk-parity book wants about 37% in cash-like instruments, so caps below that force a re-normalisation and the contributions are no longer exactly equal (the sweep shows how the Sharpe ratio degrades).  Extensions: risk budgeting with non-equal targets, a covariance estimated from data, and an ERC variant with a factor structure.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
