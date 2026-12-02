# Nested Clustered Optimisation (NCO)

**Model 66 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Lopez de Prado's two-level diversification: assets are grouped
by correlation distance into two clusters, the minimum-variance programme is
solved *inside* each cluster, and capital is then split *between* clusters by
inverse cluster volatility.  The separation of intra- and inter-cluster risk
budgeting is what makes the machine-learning-era estimator dramatically more
stable than a single global optimisation.  Benchmarked against the
equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Intra-cluster allocation.**  Partition the $K$ assets into clusters
$\mathcal{C}_1, \mathcal{C}_2$ by single-linkage clustering of the
correlation distance $d_{ij} = \sqrt{\tfrac12(1 - C_{ij})}$.  Within cluster
$c$, solve the long-only minimum-variance programme on the cluster
sub-covariance:

$$
\mathbf{w}_c \;=\; \arg\min_{\mathbf{w}}\; \mathbf{w}^{\top}\Sigma_c\mathbf{w}
\quad\text{s.t.}\quad \sum_{k \in c} w_k = 1,\;\; w_k \ge 0,
$$

and record the cluster variance
$\sigma_c^2 = \mathbf{w}_c^{\top}\Sigma_c\mathbf{w}_c$.

**Inter-cluster allocation.**  Capital is split across clusters in inverse
proportion to cluster volatility, $b_c \propto 1/\sigma_c$ with
$\sum_c b_c = 1$, and the final weights are the nested composition
$w_k = b_c\,w_{c,k}$ for $k \in c$.

**Why nested.**  A global mean-variance solve treats every pairwise
covariance as equally reliable; the nested estimator only trusts the
correlation matrix enough to form clusters, budgets risk between them with a
robust inverse-vol rule, and optimises only within homogeneous blocks —
exactly where the covariance is best conditioned.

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
| `risk_aversion` | `4.0` | Unused by the rule (kept for harness compatibility). |
| `max_weight` | `0.4` | Unused by the rule (kept for harness compatibility). |
| `estimation_scenarios` | `4000` | Size of the scenario sample the clusters are estimated on. |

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
Nested Clustered Optimisation (NCO)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.25%    +4.06%    0.799    1.383     -0.62%     -5.43%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.241   yield -3.00 bps   vol -7.14 bps
vs benchmark          : alpha +1.57% p.a.   beta 0.257
model diagnostics     : active_share=1.44456, effective_n=2.04965, expected_return=0.0325656, portfolio_vol=0.040817
hit rate (positive yr): 95.8%
BENCHMARK_JSON {"alpha": 0.015742, "ann_vol": 0.04064, "ann_yield": 0.032483, "benchmark_ann_vol": 0.11203, "benchmark_ann_yield": 0.062512, "benchmark_cvar95": -0.042695, "benchmark_sharpe": 0.558, "beta": 0.2572, "cvar95": -0.006223, "family": "portfolio", "hit_rate": 0.9579, "index": 66, "max_drawdown": -0.054276, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7993, "sharpe_uplift": 0.2413, "slug": "portfolio-66-nested-clustered-optimisation", "sortino": 1.3833, "title": "Nested Clustered Optimisation (NCO)", "x_active_share": 1.444557, "x_effective_n": 2.049647, "x_expected_return": 0.032566, "x_portfolio_vol": 0.040817}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.29%     4.07%    0.808
    11       3.20%     4.05%    0.790
    23       3.24%     4.06%    0.798
    41       3.21%     4.07%    0.790
    97       3.26%     4.07%    0.801
mean +/- sd      : 3.24% +/- 0.03%   Sharpe 0.797 +/- 0.008

[sensitivity] estimation_scenarios sweep (n_paths=4000)
estimation_scenarios   ann yield   ann vol   Sharpe
          1000       3.28%     4.08%    0.805
          2000       3.27%     4.06%    0.805
          4000       3.29%     4.07%    0.808
          8000       3.28%     4.07%    0.806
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
3.25% with a Sharpe ratio of 0.80, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.24 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`estimation_scenarios`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `6` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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
