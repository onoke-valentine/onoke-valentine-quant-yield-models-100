# Moving-Average Trend-Following Portfolio

**Model 81 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

The classic dual moving-average rule applied asset by asset:
an asset is held only while its short moving average of trailing returns sits
above its long one, at inverse-volatility weights, with the balance in the
cash-like asset.  Trend filters of this family are the workhorse of
managed-futures programmes, and the rule's crash-protection — automatic exit
into cash when trends break — is exactly what the simulation exercises.
Benchmarked against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Filter.**  On the synthetic history of $H$ monthly returns, define for each
asset the short and long moving averages of returns

$$
\mathrm{MA}^{\mathrm{fast}}_k = \frac{1}{n_f}\sum_{t=H-n_f+1}^{H} R_{t,k},
\qquad
\mathrm{MA}^{\mathrm{slow}}_k = \frac{1}{H}\sum_{t=1}^{H} R_{t,k},
$$

path-averaged across the simulated histories.  Asset $k$ is *in market* when
$\mathrm{MA}^{\mathrm{fast}}_k > \mathrm{MA}^{\mathrm{slow}}_k$.

**Rule.**

$$
w_k \;=\;
\frac{\mathbf{1}\{k \text{ in market}\}/\sigma_k}
     {\sum_j \mathbf{1}\{j \text{ in market}\}/\sigma_j},
\qquad
w_{\mathrm{cash}} \;=\; 1 - \sum_{k \ne \mathrm{cash}} w_k,
$$

so held assets are volatility-scaled and the uninvested balance compounds at
the cash rate.  A short average above a long average is the simplest
consistent detector of a positive drift; when it flips, the position is
funded to cash until the trend re-establishes.

**Risk-adjusted yield.**  The trend weights are held over the simulated
horizon; the realised Sharpe ratio is compared with the equal-weight
benchmark on identical shocks.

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
| `signal_paths` | `200` | Number of synthetic history paths averaged for the filter. |
| `fast_window` | `3` | Length of the short moving average, in months. |
| `slow_window` | `10` | Length of the long moving average, in months. |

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
Moving-Average Trend-Following Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.39%    +5.92%    0.572    0.937     -2.18%     -8.98%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.29%    -16.40%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.014   yield -2.86 bps   vol -5.28 bps
vs benchmark          : alpha +0.98% p.a.   beta 0.379
model diagnostics     : active_share=1.5, expected_return=0.0349344, n_long=1, portfolio_vol=0.0594757
hit rate (positive yr): 89.4%
BENCHMARK_JSON {"alpha": 0.009824, "ann_vol": 0.059236, "ann_yield": 0.033877, "benchmark_ann_vol": 0.111989, "benchmark_ann_yield": 0.062499, "benchmark_cvar95": -0.042857, "benchmark_sharpe": 0.5581, "beta": 0.3791, "cvar95": -0.021818, "family": "portfolio", "hit_rate": 0.8937, "index": 81, "max_drawdown": -0.089788, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5719, "sharpe_uplift": 0.0138, "slug": "portfolio-81-moving-average-trend-following", "sortino": 0.9375, "title": "Moving-Average Trend-Following Portfolio", "x_active_share": 1.5, "x_expected_return": 0.034934, "x_n_long": 1.0, "x_portfolio_vol": 0.059476}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.46%     5.92%    0.584
    11       2.74%     4.48%    0.610
    23       5.16%     9.31%    0.554
    41       4.93%     7.72%    0.638
    97       5.06%     7.71%    0.656
mean +/- sd      : 4.27% +/- 1.10%   Sharpe 0.608 +/- 0.041

[sensitivity] fast_window sweep (n_paths=4000)
   fast_window   ann yield   ann vol   Sharpe
             2       3.96%     5.24%    0.755
             3       3.46%     5.92%    0.584
             5       4.16%     5.78%    0.720
             8       4.31%     6.50%    0.663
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
3.39% with a Sharpe ratio of 0.57, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.01 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`fast_window`) to show how the yield/risk trade-off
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
