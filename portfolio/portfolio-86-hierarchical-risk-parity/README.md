# Hierarchical Risk Parity (HRP)

**Model 86 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Lopez de Prado's hierarchical risk parity: assets are ordered by single-linkage clustering of the correlation distance (quasi-diagonalisation) and capital is allocated top-down by recursively bisecting the ordered list, each half receiving an inverse-variance share of its parent.  HRP uses the covariance only through the ordering and two-variance comparisons at each split, so it is far less exposed to estimation error than a full optimiser, yet it lands close to the minimum-variance book in this universe and beats equal weight on Sharpe ratio.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $d_{ij} = \sqrt{(1 - \rho_{ij})/2}$ be the correlation distance; single-linkage clustering gives a "
"dendrogram whose leaf order $o = (o_1, \dots, o_K)$ makes the reordered correlation matrix nearly "
"diagonal.  Starting from the full list, every cluster $c$ is split into halves $c_0, c_1$ and the capital "
"split is

$$ \alpha(c_0) = 1 - \frac{V(c_0)}{V(c_0) + V(c_1)}, \qquad V(c) = \tilde w_c^{\top} \Sigma_c \tilde w_c, \quad \tilde w_c = \frac{1/\mathrm{diag}\,\Sigma_c}{\sum_k 1/\Sigma_{c,kk}} , $$

so that $w_{c_0} \leftarrow \alpha w_{c_0}$ and $w_{c_1} \leftarrow (1 - \alpha) w_{c_1}$, recursively "
"until singletons remain.  With a diagonal covariance this reproduces inverse-variance weighting exactly; "
"with correlated assets the recursion allocates *between* correlated blocks by inverse variance and "
"*within* a block by the same rule, so no asset is short-changed merely because of a noisy off-diagonal "
"estimate.  The book is long-only and sums to one by construction; the cap is applied afterwards."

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
Hierarchical Risk Parity (HRP)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.39%    +6.13%    0.716    1.215     -1.33%     -8.50%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.158   yield -1.86 bps   vol -5.07 bps
vs benchmark          : alpha +1.02% p.a.   beta 0.523
model diagnostics     : active_share=0.867979, expected_return=0.044332, portfolio_vol=0.061558, sharpe_uplift=0.157991
hit rate (positive yr): 94.1%
BENCHMARK_JSON {"alpha": 0.010155, "ann_vol": 0.061299, "ann_yield": 0.043872, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.5225, "cvar95": -0.013254, "family": "portfolio", "hit_rate": 0.9408, "index": 86, "max_drawdown": -0.085006, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7157, "sharpe_uplift": 0.158, "slug": "portfolio-86-hierarchical-risk-parity", "sortino": 1.2152, "title": "Hierarchical Risk Parity (HRP)", "x_active_share": 0.867979, "x_expected_return": 0.044332, "x_portfolio_vol": 0.061558, "x_sharpe_uplift": 0.157991}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.40%     6.13%    0.717
    11       4.31%     6.13%    0.703
    23       4.35%     6.13%    0.709
    41       4.30%     6.14%    0.701
    97       4.42%     6.13%    0.721
mean +/- sd      : 4.36% +/- 0.05%   Sharpe 0.710 +/- 0.009

[sensitivity] max_weight sweep (n_paths=4000)
    max_weight   ann yield   ann vol   Sharpe
           0.2       5.55%     9.14%    0.607
           0.3       4.79%     7.10%    0.675
           0.4       4.40%     6.13%    0.717
           0.6       3.76%     4.83%    0.780
             1       3.76%     4.83%    0.780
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
4.39% with a Sharpe ratio of 0.72, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.16 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`max_weight`) to show how the yield/risk trade-off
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

HRP was proposed as an answer to the instability of Markowitz optimisation: instead of inverting the covariance, it only asks the correlation matrix for an ordering and the variances for a handful of comparisons.  In this eight-asset, one-factor universe the ordering is essentially by beta, so the recursion splits the universe into a high-beta and a low-beta block and allocates most capital to the low-beta block - close to the minimum-variance book but without the corner solutions.  Extensions: clustering with a chosen number of clusters (HERC) and optimal number-of-clusters selection, quasi-diagonalisation with a denoised correlation (model 87), and applying HRP to a rolling estimation window.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
