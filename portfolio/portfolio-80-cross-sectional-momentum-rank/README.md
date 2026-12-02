# Cross-Sectional Momentum-Rank Portfolio

**Model 80 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Jegadeesh-Titman cross-sectional momentum: assets are ranked
by trailing return and only the top of the ranking is held, at
inverse-volatility weights, with the balance in cash.  Where time-series
momentum asks whether each asset is rising on its own, the cross-sectional
rule asks which assets are rising *relative to the others*.  Benchmarked
against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Ranking.**  On the synthetic history, compute each asset's trailing
compounded return $s_k$ (path-averaged over $H$ months) and order the assets
$s_{(1)} \ge s_{(2)} \ge \dots \ge s_{(K)}$.

**Rule.**  Hold the top $n$ assets of the ranking — provided their signal is
positive — at inverse-volatility weights:

$$
w_{(i)} \;=\;
\frac{1/\sigma_{(i)}}{\sum_{j \le n} 1/\sigma_{(j)}}
\quad\text{for } i \le n,\qquad
w_{\mathrm{cash}} \;=\; 1 - \sum_{i \le n} w_{(i)}.
$$

**Contrast with time-series momentum.**  TSMOM holds every asset with a
positive absolute trend; the rank rule is *relative*, so in a broadly falling
market it concentrates in the fewest-bad assets and holds the rest in cash —
a materially different book from the same universe.

**Risk-adjusted yield.**  The rank weights are held over the simulated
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
| `signal_paths` | `200` | Number of synthetic history paths averaged to estimate the ranking. |
| `lookback` | `12` | Length of the trailing return window, in months. |
| `n_long` | `3` | Number of top-ranked assets held. |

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
Cross-Sectional Momentum-Rank Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.33%   +14.48%    0.576    0.950     -5.55%    -20.50%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.29%    -16.40%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.018   yield +2.08 bps   vol +3.27 bps
vs benchmark          : alpha +0.78% p.a.   beta 1.229
model diagnostics     : active_share=1.25, expected_return=0.0882, n_long=3, portfolio_vol=0.1454
hit rate (positive yr): 88.6%
BENCHMARK_JSON {"alpha": 0.007837, "ann_vol": 0.144755, "ann_yield": 0.083349, "benchmark_ann_vol": 0.112009, "benchmark_ann_yield": 0.062505, "benchmark_cvar95": -0.042924, "benchmark_sharpe": 0.558, "beta": 1.2287, "cvar95": -0.055482, "family": "portfolio", "hit_rate": 0.8864, "index": 80, "max_drawdown": -0.204971, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5758, "sharpe_uplift": 0.0178, "slug": "portfolio-80-cross-sectional-momentum-rank", "sortino": 0.9505, "title": "Cross-Sectional Momentum-Rank Portfolio", "x_active_share": 1.25, "x_expected_return": 0.0882, "x_n_long": 3.0, "x_portfolio_vol": 0.1454}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.35%    14.47%    0.577
    11       8.46%    17.94%    0.472
    23       8.29%    14.46%    0.573
    41       8.10%    14.48%    0.560
    97       8.65%    17.94%    0.482
mean +/- sd      : 8.37% +/- 0.20%   Sharpe 0.533 +/- 0.052

[sensitivity] lookback sweep (n_paths=4000)
      lookback   ann yield   ann vol   Sharpe
             6       8.64%    17.92%    0.482
            12       8.35%    14.47%    0.577
            24       8.70%    17.93%    0.485
            36       8.64%    17.93%    0.482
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
8.33% with a Sharpe ratio of 0.58, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.02 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`lookback`) to show how the yield/risk trade-off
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
