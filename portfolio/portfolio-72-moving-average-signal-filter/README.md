# Moving-Average Signal Filter

**Model 72 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The same mean-variance rebalancing engine as the signal-filtered model, fed through a moving-average filter that averages the last few predictor readings. Averaging exploits the persistence of the latent drift: consecutive readings of the same slowly moving quantity share the signal but not the noise, so the filtered forecast has a higher signal-to-noise ratio, a smoother book and a better Sharpe ratio than the raw-signal model at the cost of some lag.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With predictor readings $s_{t}, s_{t-1},\dots$ of a persistent latent drift, the moving-average
filter forms

$$ \bar s_t^{(L)} = \frac{1}{L}\sum_{\ell=0}^{L-1} s_{t-\ell}, \qquad \hat\mu_t = \mu + \bar s_t^{(L)} , $$

and the book is the capped long-only mean-variance portfolio for $(h\hat\mu_t, h\Sigma)$, re-solved
every period.  Writing $s_t = x_t + \eta_t$ with independent noise $\eta_t$ of variance $R$ and
$x_t$ an AR(1) with autocorrelation $\phi$, the filtered forecast has noise variance $R/L$ and
signal variance reduced by the averaging only through $(1-\phi)$-dependent cross terms, so for
$\phi$ close to 1 and $L \ll 1/(1-\phi)$ the filter removes noise almost for free.  The optimal
window therefore grows with the persistence of the drift; the sweep over $L$ shows the Sharpe
ratio peaking and then declining as lag dominates.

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
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor: higher = the model sees the latent drift more clearly. |
| `filter_window` | `6.0` | Number of past predictor readings averaged by the moving-average filter. |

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
Moving-Average Signal Filter  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.92%    +8.53%    0.929    1.676     -2.72%     -8.69%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.365   yield +1.62 bps   vol -2.64 bps
vs benchmark          : alpha +3.34% p.a.   beta 0.694
model diagnostics     : active_share=0.503132, expected_return=0.0550213, sharpe_uplift=0.364555
hit rate (positive yr): 93.5%
BENCHMARK_JSON {"alpha": 0.033448, "ann_vol": 0.085257, "ann_yield": 0.079195, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.6945, "cvar95": -0.027245, "family": "portfolio", "hit_rate": 0.9355, "index": 72, "max_drawdown": -0.086937, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9289, "sharpe_uplift": 0.3646, "slug": "portfolio-72-moving-average-signal-filter", "sortino": 1.6764, "title": "Moving-Average Signal Filter", "x_active_share": 0.503132, "x_expected_return": 0.055021, "x_sharpe_uplift": 0.364555}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.82%     8.55%    0.915
    11       7.92%     8.52%    0.930
    23       7.79%     8.52%    0.914
    41       7.90%     8.54%    0.925
    97       7.93%     8.52%    0.931
mean +/- sd      : 7.87% +/- 0.06%   Sharpe 0.923 +/- 0.008

[sensitivity] filter_window sweep (n_paths=4000)
 filter_window   ann yield   ann vol   Sharpe
             1       8.09%     8.98%    0.901
             3       8.08%     8.70%    0.929
             6       7.82%     8.55%    0.915
            12       7.41%     8.37%    0.885
            24       7.04%     8.20%    0.859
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
7.92% with a Sharpe ratio of 0.93, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.36 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`filter_window`) to show how the yield/risk trade-off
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

The moving average is the simplest possible filter and already captures the key trade-off of signal processing in portfolio choice: noise reduction against lag.  The Kalman filter (model 73) is the optimal linear filter for this process and should dominate it at every window; the comparison between the two is the point of having both in the collection.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
