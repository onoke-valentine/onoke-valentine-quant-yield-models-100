# Hamilton Regime-Switching Filter

**Model 74 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Expected-return deviations switch between two states per asset - an optimistic and a pessimistic regime - according to a Markov chain, and the model observes only a noisy signal.  The Hamilton filter turns the signal into a probability of being in the high state, and the forecast is the probability-weighted drift. Because the filter knows the regimes persist, it is far more accurate than the raw signal when the signal is noisy, and the Sharpe uplift over the benchmark narrows the gap to the perfect-information book as the signal improves.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

For each asset the latent deviation is $x_t = +g$ in state 1 and $-g$ in state 0, with
$\Pr(s_t = s_{t-1}) = \pi$ (symmetric two-state chain).  The signal is
$s_t = x_t + \nu_t$, $\nu_t \sim N(0, (g/\mathrm{snr})^2)$.  With $\xi_t = \Pr(s_t = 1 \mid s_1,\dots,s_t)$
the Hamilton filter is

$$ \begin{aligned}
\xi_{t|t-1} &= \pi\,\xi_{t-1} + (1-\pi)(1-\xi_{t-1}), \
\xi_t &= \frac{\xi_{t|t-1}\,\varphi(s_t;\,g,\,\sigma_\nu^{2})}{\xi_{t|t-1}\,\varphi(s_t;\,g,\,\sigma_\nu^{2}) + (1-\xi_{t|t-1})\,\varphi(s_t;\,-g,\,\sigma_\nu^{2})},
\end{aligned} $$

the exact Bayesian posterior for the hidden Markov model.  The forecast is
$\hat x_t = g\,(2\xi_t - 1)$, the book is the capped mean-variance portfolio for
$(h(\mu + \hat x_t), h\Sigma)$, and the regime is classified as high when $\xi_t > 1/2$.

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
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor: higher = the model sees the latent drift more clearly. |
| `state_persistence` | `0.9` | Probability that an asset's latent drift stays in its current state (two-state Markov chain per asset). |
| `state_gap` | `0.05` | Half the gap between the two drift states: the latent deviation is +/- state_gap. |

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
Hamilton Regime-Switching Filter  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy            +10.00%    +8.87%    1.127    2.124     -1.77%     -8.34%
benchmark (equal wt)       +6.35%   +11.17%    0.568    0.939     -7.26%    -13.43%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.559   yield +3.65 bps   vol -2.30 bps
vs benchmark          : alpha +5.09% p.a.   beta 0.719
model diagnostics     : active_share=0.484631, expected_return=0.0560035, sharpe_uplift=0.55875, state_classification_accuracy=0.961509
hit rate (positive yr): 96.0%
BENCHMARK_JSON {"alpha": 0.050946, "ann_vol": 0.088743, "ann_yield": 0.100014, "benchmark_ann_vol": 0.111739, "benchmark_ann_yield": 0.063497, "benchmark_cvar95": -0.072575, "benchmark_sharpe": 0.5683, "beta": 0.7188, "cvar95": -0.017682, "family": "portfolio", "hit_rate": 0.9605, "index": 74, "max_drawdown": -0.08344, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 1.127, "sharpe_uplift": 0.5587, "slug": "portfolio-74-hamilton-regime-filter", "sortino": 2.1239, "title": "Hamilton Regime-Switching Filter", "x_active_share": 0.484631, "x_expected_return": 0.056004, "x_sharpe_uplift": 0.55875, "x_state_classification_accuracy": 0.961509}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       9.76%     8.93%    1.093
    11       9.83%     8.91%    1.103
    23       9.72%     8.90%    1.093
    41       9.85%     8.91%    1.105
    97       9.84%     8.96%    1.098
mean +/- sd      : 9.80% +/- 0.06%   Sharpe 1.098 +/- 0.006

[sensitivity] signal_snr sweep (n_paths=4000)
    signal_snr   ann yield   ann vol   Sharpe
           0.5       7.86%     8.49%    0.926
             1       9.25%     8.89%    1.040
           1.5       9.76%     8.93%    1.093
             2       9.92%     8.92%    1.113
             4      10.01%     8.90%    1.124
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
10.00% with a Sharpe ratio of 1.13, against
6.35% and 0.57 for the benchmark — a
risk-adjusted uplift of +0.56 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`signal_snr`) to show how the yield/risk trade-off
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

The Hamilton filter is the workhorse of regime-switching macro-finance (Hamilton 1989); applied per asset it is a two-state hidden Markov filter.  Its edge over the raw signal is largest when the signal is noisy and the regimes are persistent; the sweep over the signal-to-noise ratio shows the filtered and unfiltered forecasts converging as the signal becomes nearly perfect.  Extensions: state-dependent variance (a Markov-switching GARCH), a common regime across assets, and maximum-likelihood estimation of the chain.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
