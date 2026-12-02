# Maximum-Diversification Allocation

**Model 67 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Maximises the diversification ratio - the weighted average volatility of the holdings divided by the volatility of the portfolio - which is the fraction of the assets' individual risk that diversification cancels.  The ratio rewards assets that are volatile on their own but weakly correlated with the rest, so the maximum-diversification book holds every asset class and carries less factor risk than equal weight.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The diversification ratio of a book is

$$ \mathrm{DR}(w) = \frac{w^{\top}\sigma}{\sqrt{w^{\top}\Sigma w}} , \qquad \sigma_k = \sqrt{\Sigma_{kk}} , $$

which is at least 1 for any long-only book and equals 1 only for a single-asset book.  On the
capped simplex $\mathrm{DR}$ is quasi-concave, and the substitution $\mu := \sigma$ turns the
problem into a maximum-Sharpe problem, so the capped optimum is the mean-variance book for
$(\sigma, \Sigma)$ at the risk aversion $\gamma^{\mathrm{DR}}$ that maximises the ratio:

$$ w^{\mathrm{DR}} = w_{\mathrm{MV}}(\sigma, \Sigma, \gamma^{\mathrm{DR}}), \qquad
\gamma^{\mathrm{DR}} = \arg\max_{\gamma} \mathrm{DR}\big(w_{\mathrm{MV}}(\sigma, \Sigma, \gamma)\big) , $$

found by golden-section search on $\log\gamma$.  Equivalently, the unconstrained solution is
$w \propto \Sigma^{-1}\sigma$, the *most diversified portfolio* of Choueifaty & Coignard (2008),
which is anti-perturbed to be the least correlated with the market portfolio.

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
Maximum-Diversification Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.14%    +6.10%    0.679    1.142     -1.53%     -8.65%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.121   yield -2.11 bps   vol -5.10 bps
vs benchmark          : alpha +0.82% p.a.   beta 0.516
model diagnostics     : active_share=0.965333, benchmark_diversification_ratio=1.26157, diversification_ratio=1.37832, effective_n=3.46066, expected_return=0.0419666, portfolio_vol=0.0612192, sharpe_uplift=0.121059
hit rate (positive yr): 93.0%
BENCHMARK_JSON {"alpha": 0.008198, "ann_vol": 0.060975, "ann_yield": 0.041388, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.5157, "cvar95": -0.015252, "family": "portfolio", "hit_rate": 0.9299, "index": 67, "max_drawdown": -0.086538, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6788, "sharpe_uplift": 0.1211, "slug": "portfolio-67-maximum-diversification", "sortino": 1.1419, "title": "Maximum-Diversification Allocation", "x_active_share": 0.965333, "x_benchmark_diversification_ratio": 1.261569, "x_diversification_ratio": 1.378325, "x_effective_n": 3.460656, "x_expected_return": 0.041967, "x_portfolio_vol": 0.061219, "x_sharpe_uplift": 0.121059}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.16%     6.10%    0.683
    11       4.06%     6.09%    0.667
    23       4.10%     6.09%    0.672
    41       4.06%     6.11%    0.666
    97       4.19%     6.10%    0.686
mean +/- sd      : 4.11% +/- 0.06%   Sharpe 0.675 +/- 0.009

[sensitivity] max_weight sweep (n_paths=4000)
    max_weight   ann yield   ann vol   Sharpe
          0.13       6.10%    10.94%    0.557
           0.2       5.23%     9.16%    0.571
           0.3       4.56%     7.20%    0.633
           0.4       4.16%     6.10%    0.683
           0.6       3.93%     5.57%    0.706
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
4.14% with a Sharpe ratio of 0.68, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.12 Sharpe points.**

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

The maximum-diversification book is the long-only cousin of the equal-risk-contribution portfolio: both are driven by the covariance alone, but DR rewards low correlation rather than equal risk shares, so it holds more of the low-beta assets.  Extensions: the DR-maximiser with a tracking-error constraint, a sample covariance, and the long-short 'most diversified' portfolio with a beta-neutrality constraint.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
