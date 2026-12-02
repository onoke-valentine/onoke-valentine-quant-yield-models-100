# Markov Regime-Switching Allocation

**Model 86 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Two-regime allocation driven by realised volatility: while
the trailing volatility of the equal-weight market book stays below a
threshold the strategy holds the mean-variance risk-on book; above it, the
book flips to the minimum-variance risk-off allocation until calm returns.
Regimes are detected on the simulated paths themselves, so the allocation is
genuinely state dependent, and the path-wise risk-adjusted yield is
benchmarked against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Regime detection.**  With the equal-weight book's period returns
$\bar r_{t}$ observed on the path, the trailing volatility estimate is

$$
\hat\sigma_t \;=\; \sqrt{\text{ppy}\;
\frac{1}{n}\sum_{u=t-n+1}^{t} \bar r_u^2},
\qquad
\mathrm{regime}_t \;=\;
\begin{cases}
\text{bull}, & \hat\sigma_t \le \bar\sigma,\\
\text{bear}, & \hat\sigma_t > \bar\sigma,
\end{cases}
$$

a two-state Markov chain whose transitions are triggered by the volatility
threshold $\bar\sigma$ rather than by estimated transition probabilities.

**Allocation.**  In the bull regime the book holds the mean-variance weights
$\mathbf{w}_{\mathrm{MV}}(\gamma)$; in the bear regime it holds the
minimum-variance weights $\mathbf{w}_{\mathrm{GMV}}$:

$$
\mathbf{w}_t \;=\;
\mathbf{1}\{\mathrm{regime}_t = \text{bull}\}\,\mathbf{w}_{\mathrm{MV}}
 + \mathbf{1}\{\mathrm{regime}_t = \text{bear}\}\,\mathbf{w}_{\mathrm{GMV}},
\qquad
r_t \;=\; \mathbf{w}_t^{\top}\mathbf{R}_t.
$$

**Risk-adjusted yield.**  The switching book's period returns are collected
path-wise, annualised, and compared with the equal-weight benchmark on
identical shocks; the bull/bear split of time is reported as a diagnostic.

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
| `risk_aversion` | `4.0` | Risk aversion of the bull-regime mean-variance book. |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `regime_window` | `6` | Length of the trailing volatility window, in periods. |
| `regime_vol_threshold` | `0.15` | Annualised volatility level separating bull from bear. |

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
Markov Regime-Switching Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.89%   +11.26%    0.612    1.023     -3.91%    -15.92%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.055   yield +0.65 bps   vol +0.06 bps
vs benchmark          : alpha +1.11% p.a.   beta 0.925
model diagnostics     : bull_share=0.887878
hit rate (positive yr): 90.3%
BENCHMARK_JSON {"alpha": 0.011075, "ann_vol": 0.112569, "ann_yield": 0.068948, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.9253, "cvar95": -0.039103, "family": "portfolio", "hit_rate": 0.9031, "index": 86, "max_drawdown": -0.15924, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6125, "sharpe_uplift": 0.0548, "slug": "portfolio-86-regime-switching-allocation", "sortino": 1.0229, "title": "Markov Regime-Switching Allocation", "x_bull_share": 0.887878}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.85%    11.25%    0.608
    11       6.80%    11.26%    0.604
    23       6.85%    11.25%    0.609
    41       6.73%    11.25%    0.598
    97       6.94%    11.24%    0.618
mean +/- sd      : 6.83% +/- 0.08%   Sharpe 0.607 +/- 0.007

[sensitivity] regime_vol_threshold sweep (n_paths=4000)
regime_vol_threshold   ann yield   ann vol   Sharpe
           0.1       5.12%     8.48%    0.604
          0.15       6.85%    11.25%    0.608
           0.2       7.26%    11.77%    0.617
          0.25       7.29%    11.80%    0.618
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
6.89% with a Sharpe ratio of 0.61, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.05 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`regime_vol_threshold`) to show how the yield/risk trade-off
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
