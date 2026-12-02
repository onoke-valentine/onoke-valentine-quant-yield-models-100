# Kelly Growth-Optimal Allocation with a Time-Varying Forecast

**Model 78 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Maximises the expected logarithmic growth of wealth rather than a mean-variance utility: with a per-period forecast from the signal, the growth-optimal book is the mean-variance book with unit risk aversion, and larger risk aversions trace the fractional-Kelly family.  The model reports expected log growth alongside the Sharpe ratio because the two criteria rank books differently - full Kelly grows wealth fastest but carries more volatility than a Sharpe-maximiser would choose.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Maximising $\mathbb{E}[\log(1 + w^{\top}R_t)]$ with $R_t \sim N(h\hat\mu_t, h\Sigma)$ and expanding
to second order in $h$ gives

$$ w^{\mathrm{Kelly}}_t = \arg\max_{w \in \mathcal{W}}\; h\,\hat\mu_t^{\top}w - \frac{1}{2}\,h\, w^{\top}\Sigma w , $$

i.e. mean-variance with $\gamma = 1$.  The fractional-Kelly family replaces $\gamma = 1$ by
$\gamma \ge 1$: $w_t = w_{\mathrm{MV}}(\hat\mu_t, \Sigma, \gamma)$, with $\gamma = 2$ popularly "
"described as half-Kelly.  The expected log growth of a book under the long-run forecast is
$g(w) = \mu^{\top}w - \tfrac12 w^{\top}\Sigma w$ per year, which the model reports for both the "
"strategy and the benchmark; Kelly maximises $g$, not the Sharpe ratio $\mu^{\top}w/\sqrt{w^{\top}\Sigma w}$.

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
| `risk_aversion` | `1.0` | Risk aversion of the growth-optimal criterion: 1 = full Kelly, larger values are fractional Kelly. |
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
Kelly Growth-Optimal Allocation with a Time-Varying Forecast  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy            +10.40%   +14.65%    0.710    1.215     -7.48%    -16.05%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.146   yield +4.10 bps   vol +3.48 bps
vs benchmark          : alpha +2.74% p.a.   beta 1.211
model diagnostics     : active_share=0.402561, benchmark_log_growth=0.0591765, expected_log_growth=0.069062, expected_return=0.078348, sharpe_uplift=0.145611
hit rate (positive yr): 87.4%
BENCHMARK_JSON {"alpha": 0.027393, "ann_vol": 0.146489, "ann_yield": 0.104, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 1.211, "cvar95": -0.074819, "family": "portfolio", "hit_rate": 0.8735, "index": 78, "max_drawdown": -0.160476, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.71, "sharpe_uplift": 0.1456, "slug": "portfolio-78-kelly-growth-optimal-forecast", "sortino": 1.2151, "title": "Kelly Growth-Optimal Allocation with a Time-Varying Forecast", "x_active_share": 0.402561, "x_benchmark_log_growth": 0.059176, "x_expected_log_growth": 0.069062, "x_expected_return": 0.078348, "x_sharpe_uplift": 0.145611}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7      10.40%    14.65%    0.710
    11      10.27%    14.55%    0.706
    23      10.33%    14.64%    0.706
    41      10.18%    14.66%    0.694
    97      10.44%    14.61%    0.715
mean +/- sd      : 10.32% +/- 0.10%   Sharpe 0.706 +/- 0.008

[sensitivity] risk_aversion sweep (n_paths=2000)
 risk_aversion   ann yield   ann vol   Sharpe
           0.5      10.19%    15.22%    0.670
             1      10.14%    14.69%    0.690
             2       9.97%    13.61%    0.732
             4       9.35%    11.59%    0.807
             8       8.09%     8.98%    0.901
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
10.40% with a Sharpe ratio of 0.71, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.15 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`risk_aversion`) to show how the yield/risk trade-off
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

Kelly's criterion is the long-run-growth optimum only if the forecast is right; with estimation error it is famously over-aggressive, which is why the sweep over the risk aversion is really a sweep over forecast confidence.  The model uses the capped simplex, so the Kelly book cannot leverage; with a risk-free asset and leverage the uncapped Kelly book would be substantially more concentrated.  Extensions: drawdown-constrained Kelly, a multi-period Kelly with intertemporal hedging, and Kelly under estimation uncertainty.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
