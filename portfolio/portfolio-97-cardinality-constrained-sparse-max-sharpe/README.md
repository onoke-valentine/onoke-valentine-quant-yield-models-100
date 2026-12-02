# Cardinality-Constrained (Sparse) Allocation by Greedy Selection

**Model 97 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Limits the book to a fixed number of holdings.  Cardinality constraints make the mean-variance problem combinatorial; the model uses greedy forward selection - start with the best single asset, then add at each step the asset that most raises the Sharpe ratio of the mean-variance book optimised on the current subset.  The result is a sparse, concentrated book whose Sharpe ratio is close to the unconstrained one with a handful of names, which is the practical argument for sparse portfolios: most of the diversification benefit comes from the first few holdings.  The sweep over the number of holdings traces that profile.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

For a subset $A \subseteq \{1, \dots, K\}$ let $w(A)$ be the capped mean-variance book restricted to $A$ (zero outside).  The "
"cardinality-constrained problem is $\max_{|A| = k} \mathrm{Sharpe}(w(A))$; the greedy heuristic builds $A$ by

$$ a_{m+1} = \arg\max_{j \notin A_m} \mathrm{Sharpe}\big(w(A_m \cup \{j\})\big), \qquad A_0 = \{\arg\max_j \mu_j / \sigma_j\} , $$

so each step costs $K - m$ mean-variance solves on small subsets.  With $k = K$ the solution coincides with the unconstrained "
"capped book (the cap is re-applied inside the subset); with small $k$ the book is sparse and its idiosyncratic risk is "
"concentrated in a few names, which is exactly what the effective number of holdings reported by the model measures."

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
| `max_weight` | `1.0` | Long-only position cap per asset. |
| `n_holdings` | `4` | Number of assets the book may hold (cardinality constraint). |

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
Cardinality-Constrained (Sparse) Allocation by Greedy Selection  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.69%    +4.86%    0.759    1.301     -0.82%     -6.64%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.201   yield -2.56 bps   vol -6.34 bps
vs benchmark          : alpha +1.29% p.a.   beta 0.370
model diagnostics     : active_share=1.25, assets_held=3, effective_n=2.90026, expected_return=0.0369758, portfolio_vol=0.0488377, selected_assets=4, sharpe_uplift=0.200934
hit rate (positive yr): 95.1%
BENCHMARK_JSON {"alpha": 0.012921, "ann_vol": 0.048618, "ann_yield": 0.036884, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.3695, "cvar95": -0.00821, "family": "portfolio", "hit_rate": 0.9513, "index": 97, "max_drawdown": -0.066377, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7586, "sharpe_uplift": 0.2009, "slug": "portfolio-97-cardinality-constrained-sparse-max-sharpe", "sortino": 1.3006, "title": "Cardinality-Constrained (Sparse) Allocation by Greedy Selection", "x_active_share": 1.25, "x_assets_held": 3.0, "x_effective_n": 2.900265, "x_expected_return": 0.036976, "x_portfolio_vol": 0.048838, "x_selected_assets": 4.0, "x_sharpe_uplift": 0.200934}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.69%     4.86%    0.758
    11       3.61%     4.86%    0.743
    23       3.65%     4.86%    0.751
    41       3.62%     4.87%    0.743
    97       3.70%     4.86%    0.760
mean +/- sd      : 3.65% +/- 0.04%   Sharpe 0.751 +/- 0.008

[sensitivity] n_holdings sweep (n_paths=4000)
    n_holdings   ann yield   ann vol   Sharpe
             1       3.77%     5.98%    0.631
             2       3.42%     4.42%    0.775
             4       3.69%     4.86%    0.758
             6       4.47%     6.03%    0.741
             8       5.02%     6.78%    0.741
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
3.69% with a Sharpe ratio of 0.76, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.20 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`n_holdings`) to show how the yield/risk trade-off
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

Sparse portfolios are popular with private clients and with anyone who pays per-line custody fees; the greedy heuristic is the simplest of the selection methods (the exact problem is NP-hard, and Michaud's resampling has been adapted to it).  The greedy path is not monotone in Sharpe ratio - adding an asset can lower the subset's Sharpe - which is why the sweep over the number of holdings is informative.  Extensions: backward elimination, a genetic or mixed-integer solver for the exact problem, a minimum-position constraint that kills 'scraps', and selection by the *out-of-sample* Sharpe of each subset.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
