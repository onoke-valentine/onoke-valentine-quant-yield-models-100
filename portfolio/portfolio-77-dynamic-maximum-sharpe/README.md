# Dynamic Maximum-Sharpe (Tangency) Rebalancing

**Model 77 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Re-solves the capped tangency portfolio every period on the signal-updated forecast.  Where the mean-variance model fixes the risk aversion, this one chooses it each month to maximise the forecast Sharpe ratio, which is the right objective when the investor's aversion is unspecified or when she can scale the book with cash.  The implied risk aversion moves with the strength of the signal, and the book is the Sharpe-maximising response to each month's information.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With forecast $\hat\mu_t = \mu + s_t$ and covariance $\Sigma$, the capped tangency portfolio is

$$ w^{\mathrm{tan}}_t = \arg\max_{w \in \mathcal{W}} \frac{\hat\mu_t^{\top} w}{\sqrt{w^{\top}\Sigma w}} . $$

On the capped simplex the ratio is quasi-concave and the maximiser is the mean-variance book
$w_{\mathrm{MV}}(\hat\mu_t, \Sigma, \gamma_t^{*})$ at the risk aversion that maximises the ratio,

$$ \gamma_t^{*} = \arg\max_{\gamma}\; \mathrm{Sh}\big(w_{\mathrm{MV}}(\hat\mu_t, \Sigma, \gamma)\big) , $$

found by golden-section search on $\log\gamma$; the inner solves are warm-started and shared by
all scenario rows.  The reported *implied risk aversion* is the time average of $\gamma_t^{*}$:
a strong, dispersed forecast lowers it (the book takes more risk) and a weak one raises it.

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
| `n_paths` | `2000` | Number of Monte-Carlo scenarios. |
| `seed` | `7` | Random seed of the base case (results are reproducible). |
| `ppy` | `12` | Periods per year used for annualisation. |
| `T` | `36` | Number of simulated periods (horizon = `T / ppy` years). |
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `risk_aversion` | `8.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `drift_persistence` | `0.9` | AR(1) persistence of the latent deviation of each asset's expected return from its long-run value. |
| `drift_sd` | `0.04` | Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal). |
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor of the latent drift. |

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
Dynamic Maximum-Sharpe (Tangency) Rebalancing  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.79%    +6.93%    0.979    1.789     -2.13%     -6.98%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.414   yield +0.48 bps   vol -4.23 bps
vs benchmark          : alpha +3.12% p.a.   beta 0.553
model diagnostics     : active_share=0.751048, expected_return=0.0465725, implied_risk_aversion=14.9968, sharpe_uplift=0.414178
hit rate (positive yr): 94.5%
BENCHMARK_JSON {"alpha": 0.031214, "ann_vol": 0.069348, "ann_yield": 0.067858, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.5533, "cvar95": -0.021301, "family": "portfolio", "hit_rate": 0.945, "index": 77, "max_drawdown": -0.069789, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9785, "sharpe_uplift": 0.4142, "slug": "portfolio-77-dynamic-maximum-sharpe", "sortino": 1.7892, "title": "Dynamic Maximum-Sharpe (Tangency) Rebalancing", "x_active_share": 0.751048, "x_expected_return": 0.046573, "x_implied_risk_aversion": 14.996822, "x_sharpe_uplift": 0.414178}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       6.79%     6.93%    0.979
    11       6.66%     6.86%    0.971
    23       6.72%     6.98%    0.963
    41       6.62%     6.97%    0.949
    97       6.83%     6.89%    0.991
mean +/- sd      : 6.72% +/- 0.09%   Sharpe 0.971 +/- 0.016

[sensitivity] signal_snr sweep (n_paths=2000)
    signal_snr   ann yield   ann vol   Sharpe
           0.5       5.99%     7.62%    0.786
             1       6.45%     7.12%    0.905
           1.5       6.67%     6.96%    0.958
             2       6.79%     6.90%    0.985
             3       6.85%     6.79%    1.008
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
6.79% with a Sharpe ratio of 0.98, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.41 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`signal_snr`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `8` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

The golden-section search adds a one-dimensional outer loop to each rebalance; it is cheap because the inner solves are warm-started and the forecast dispersion is common across scenarios.  In a static setting the tangency book is model 54; the dynamic version's edge is the time variation of the forecast.  Extensions: a risk-free asset (so the search is over excess returns), estimation error in the forecast, and a constraint on the implied risk aversion's variability.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
