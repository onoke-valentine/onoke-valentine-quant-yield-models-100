# Hierarchical Risk Parity (Lopez de Prado)

**Model 65 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Builds the portfolio top-down instead of inverting the
covariance: assets are ordered by correlation distance, the ordering is
turned into a quasi-diagonal matrix, and capital is split recursively
between the two halves of every cluster in inverse proportion to cluster
variance.  Correlation information enters only through the tree, which makes
the allocation robust to covariance estimation noise.  Benchmarked against
the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Step 1 — tree.**  From the scenario-sample correlation matrix $C$, define
the distance $d_{ij} = \sqrt{\tfrac{1}{2}(1 - C_{ij})}$ and build the
single-linkage dendrogram of the $K$ assets.

**Step 2 — quasi-diagonalisation.**  The dendrogram leaves define an ordering
$\mathcal{O}$ in which similar assets sit next to each other, so the
reordered covariance is nearly banded (largest entries near the diagonal).

**Step 3 — recursive bisection.**  Starting from the full ordering, split
every cluster in two along the ordering and allocate capital between the
halves by inverse cluster variance:

$$
\alpha \;=\; 1 - \frac{\sigma^2_1}{\sigma^2_1 + \sigma^2_2},
\qquad
\sigma^2_c \;=\; \mathbf{w}_c^{\top}\Sigma_c\mathbf{w}_c,
\quad
w_{c,k} \propto 1/\Sigma_{c,kk},
$$

recursing until every asset is its own cluster.

**Why it works.**  HRP never inverts $\Sigma$ and never uses expected
returns: the tree supplies the diversification structure and the bisection
supplies the risk budgeting, so small perturbations of the correlation
matrix move the weights only slightly — the property Markowitz
optimisation lacks.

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
| `estimation_scenarios` | `4000` | Size of the scenario sample the correlation tree is estimated on. |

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
Hierarchical Risk Parity (Lopez de Prado)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.74%    +4.82%    0.777    1.338     -0.83%     -6.49%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.219   yield -2.51 bps   vol -6.38 bps
vs benchmark          : alpha +1.34% p.a.   beta 0.370
model diagnostics     : active_share=1.13522, effective_n=2.59411, expected_return=0.0376236, portfolio_vol=0.0483928
hit rate (positive yr): 95.4%
BENCHMARK_JSON {"alpha": 0.013404, "ann_vol": 0.048181, "ann_yield": 0.037434, "benchmark_ann_vol": 0.11203, "benchmark_ann_yield": 0.062512, "benchmark_cvar95": -0.042695, "benchmark_sharpe": 0.558, "beta": 0.3696, "cvar95": -0.008316, "family": "portfolio", "hit_rate": 0.9536, "index": 65, "max_drawdown": -0.064867, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7769, "sharpe_uplift": 0.2189, "slug": "portfolio-65-hierarchical-risk-parity", "sortino": 1.3381, "title": "Hierarchical Risk Parity (Lopez de Prado)", "x_active_share": 1.135222, "x_effective_n": 2.594112, "x_expected_return": 0.037624, "x_portfolio_vol": 0.048393}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.78%     4.82%    0.784
    11       3.71%     4.82%    0.768
    23       3.72%     4.81%    0.774
    41       3.69%     4.81%    0.768
    97       3.78%     4.85%    0.779
mean +/- sd      : 3.74% +/- 0.04%   Sharpe 0.775 +/- 0.007

[sensitivity] estimation_scenarios sweep (n_paths=4000)
estimation_scenarios   ann yield   ann vol   Sharpe
          1000       3.81%     4.88%    0.782
          2000       3.77%     4.81%    0.784
          4000       3.78%     4.82%    0.784
          8000       3.78%     4.84%    0.780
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
3.74% with a Sharpe ratio of 0.78, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.22 Sharpe points.**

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
