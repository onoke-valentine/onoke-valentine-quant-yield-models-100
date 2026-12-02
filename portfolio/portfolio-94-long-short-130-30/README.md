# 130/30 Long-Short Extension Portfolio

**Model 94 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Extends the long-only universe with a short book: weights solve
mean-variance with bounds of minus 30 to plus 50 percent per asset, so the
book can be 130 percent long and 30 percent short — the classic equity
extension structure.  Shorts fund incremental long exposure in the
highest-conviction assets, adding alpha sources and market-neutral-ish risk
control at the cost of short-side risk.  Benchmarked against the
equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Programme.**  The long-only mean-variance programme is relaxed to

$$
\max_{\mathbf{w}}\;
\mathbf{w}^{\top}\boldsymbol{\mu}_h
   - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma_h\mathbf{w}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\qquad
-w_{\mathrm{short}} \;\le\; w_k \;\le\; w_{\max},
$$

with short bound $w_{\mathrm{short}} = 0.30$ and long bound
$w_{\max} = 0.50$, so the gross exposure satisfies
$\sum_k |w_k| \le 1 + 2\,w_{\mathrm{short}}$ in the worst case and the net
exposure is exactly one.

**Effect of the short leg.**  Negative weights let the optimiser express
*relative* views: an asset with a below-average risk-adjusted expected return
is not merely under-weighted but funded by the over-performers, which raises
the expected return of the net book without raising net equity exposure.  The
price is short-side volatility and the asymmetric risk of crowded shorts —
visible in the heavier left tail of the return distribution.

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
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.5` | Long position cap per asset class. |
| `max_short` | `0.3` | Short position cap per asset class (as a positive fraction). |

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
130/30 Long-Short Extension Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.09%   +12.51%    0.646    1.084     -4.08%    -17.29%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.089   yield +1.84 bps   vol +1.31 bps
vs benchmark          : alpha +2.34% p.a.   beta 0.926
model diagnostics     : active_share=2.11012, expected_return=0.083846, gross_exposure=2.172, portfolio_vol=0.125718, short_exposure=0.585998
hit rate (positive yr): 91.2%
BENCHMARK_JSON {"alpha": 0.023395, "ann_vol": 0.12512, "ann_yield": 0.080858, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.9256, "cvar95": -0.040842, "family": "portfolio", "hit_rate": 0.9125, "index": 94, "max_drawdown": -0.172878, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6462, "sharpe_uplift": 0.0885, "slug": "portfolio-94-long-short-130-30", "sortino": 1.0838, "title": "130/30 Long-Short Extension Portfolio", "x_active_share": 2.110124, "x_expected_return": 0.083846, "x_gross_exposure": 2.171997, "x_portfolio_vol": 0.125718, "x_short_exposure": 0.585998}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.06%    12.51%    0.645
    11       7.95%    12.52%    0.635
    23       8.04%    12.51%    0.643
    41       7.89%    12.50%    0.631
    97       8.09%    12.51%    0.646
mean +/- sd      : 8.01% +/- 0.08%   Sharpe 0.640 +/- 0.007

[sensitivity] max_short sweep (n_paths=4000)
     max_short   ann yield   ann vol   Sharpe
             0       7.29%    11.80%    0.618
          0.15       7.80%    12.22%    0.638
           0.3       8.06%    12.51%    0.645
           0.5       8.16%    12.66%    0.645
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
8.09% with a Sharpe ratio of 0.65, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.09 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`max_short`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `7` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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
