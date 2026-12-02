# Resampled-Efficiency Portfolio (Michaud)

**Model 64 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Michaud's answer to Markowitz error maximisation: bootstrap the
scenario sample, solve the long-only mean-variance programme on every
resample and average the resulting weights.  Averaging over estimation noise
produces a deliberately diversified book whose composition is stable, and
its risk-adjusted yield is benchmarked against the equal-weighted naive book
on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Resampling.**  From a scenario sample of size $S$, draw $B$ bootstrap
samples $\{\mathbf{R}^{(b)}_s\}_{s=1}^{S}$ (with replacement) and solve on
each the long-only mean-variance programme

$$
\mathbf{w}^{(b)} = \arg\max_{\mathbf{w}}\;
\mathbf{w}^{\top}\hat{\boldsymbol{\mu}}_b
 - \frac{\gamma}{2}\,\mathbf{w}^{\top}\hat{S}_b\mathbf{w}
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

with $(\hat{\boldsymbol{\mu}}_b, \hat{S}_b)$ the per-period sample moments of
resample $b$.

**Estimator.**  The resampled-efficient weights are the bootstrap average

$$
\mathbf{w}^{\mathrm{RE}} \;=\; \frac{1}{B}\sum_{b=1}^{B}\mathbf{w}^{(b)}.
$$

A single Markowitz solution is an extreme point that concentrates on the
luckiest sample estimates; averaging over resamples washes that extremeness
out, at the cost of a slight expected-return haircut traded for stability
and breadth.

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
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `estimation_scenarios` | `2500` | Size of each bootstrap resample. |
| `resamples` | `40` | Number of bootstrap resamples averaged over. |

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
Resampled-Efficiency Portfolio (Michaud)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.30%    +9.60%    0.656    1.101     -2.86%    -13.43%
benchmark (equal wt)       +6.24%   +11.20%    0.557    0.913     -4.23%    -16.38%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.099   yield +0.06 bps   vol -1.60 bps
vs benchmark          : alpha +1.30% p.a.   beta 0.790
model diagnostics     : active_share=1.13934, effective_n=3.30088, expected_return=0.0646855, portfolio_vol=0.0964577
hit rate (positive yr): 91.9%
BENCHMARK_JSON {"alpha": 0.013015, "ann_vol": 0.096034, "ann_yield": 0.063001, "benchmark_ann_vol": 0.112033, "benchmark_ann_yield": 0.062405, "benchmark_cvar95": -0.042297, "benchmark_sharpe": 0.557, "beta": 0.7899, "cvar95": -0.028573, "family": "portfolio", "hit_rate": 0.9194, "index": 64, "max_drawdown": -0.134328, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.656, "sharpe_uplift": 0.099, "slug": "portfolio-64-resampled-efficiency-michaud", "sortino": 1.1007, "title": "Resampled-Efficiency Portfolio (Michaud)", "x_active_share": 1.139336, "x_effective_n": 3.300879, "x_expected_return": 0.064685, "x_portfolio_vol": 0.096458}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.28%     9.60%    0.655
    11       7.03%    12.00%    0.586
    23       6.95%    11.39%    0.610
    41       6.35%    10.53%    0.603
    97       7.25%    11.81%    0.614
mean +/- sd      : 6.77% +/- 0.43%   Sharpe 0.614 +/- 0.025

[sensitivity] resamples sweep (n_paths=4000)
     resamples   ann yield   ann vol   Sharpe
            10       6.34%     9.68%    0.655
            20       6.29%     9.53%    0.659
            40       6.28%     9.60%    0.655
            80       6.23%     9.55%    0.652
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
6.30% with a Sharpe ratio of 0.66, against
6.24% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.10 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`resamples`) to show how the yield/risk trade-off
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
