# Kalman-Filtered Expected Returns

**Model 73 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Treats each asset's expected-return deviation as an unobserved AR(1) state and the predictor as a noisy measurement of it, and runs the exact Kalman filter recursion to form the forecast.  The filter is the optimal linear estimator for this process: its steady-state gain is below one, so it discounts the noisy predictor in proportion to the predictor's noise relative to the drift's variation, which is why it beats the raw-signal model most when the predictor is noisiest.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The latent deviation follows $x_t = \phi x_{t-1} + \omega_t$ with
$\mathrm{Var}(\omega) = Q = (1-\phi^{2})\sigma_x^{2}$ (so $x_t$ has stationary variance
$\sigma_x^2$) and the predictor is $s_t = x_t + \eta_t$ with $\mathrm{Var}(\eta) = R = (\sigma_x/\mathrm{snr})^2$.
The Kalman recursion is, per asset,

$$ \begin{aligned}
\hat x_{t|t-1} &= \phi\,\hat x_{t-1|t-1}, & P_{t|t-1} &= \phi^{2} P_{t-1|t-1} + Q, \
K_t &= \frac{P_{t|t-1}}{P_{t|t-1} + R}, & \hat x_{t|t} &= \hat x_{t|t-1} + K_t (s_t - \hat x_{t|t-1}), \
P_{t|t} &= (1 - K_t)\, P_{t|t-1}. & &
\end{aligned} $$

The forecast is $\hat\mu_t = \mu + \hat x_{t|t}$ and the book is the capped mean-variance portfolio for
$(h\hat\mu_t, h\Sigma)$.  For a stationary AR(1) the gain converges geometrically to the fixed point
of the Riccati equation; with $\phi \to 1$ and $R \ll Q$ it tends to one (trust the predictor),
with $R \gg Q$ it tends to $\sqrt{Q/R}$ (mostly ignore it).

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
Kalman-Filtered Expected Returns  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.12%    +8.48%    0.958    1.740     -2.58%     -8.56%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.393   yield +1.81 bps   vol -2.69 bps
vs benchmark          : alpha +3.55% p.a.   beta 0.690
model diagnostics     : active_share=0.511222, expected_return=0.0548228, sharpe_uplift=0.393249, steady_state_gain=0.439236
hit rate (positive yr): 94.5%
BENCHMARK_JSON {"alpha": 0.035538, "ann_vol": 0.084755, "ann_yield": 0.08116, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.6901, "cvar95": -0.025825, "family": "portfolio", "hit_rate": 0.9445, "index": 73, "max_drawdown": -0.085578, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9576, "sharpe_uplift": 0.3932, "slug": "portfolio-73-kalman-filter-expected-returns", "sortino": 1.7401, "title": "Kalman-Filtered Expected Returns", "x_active_share": 0.511222, "x_expected_return": 0.054823, "x_sharpe_uplift": 0.393249, "x_steady_state_gain": 0.439236}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.03%     8.50%    0.945
    11       8.13%     8.47%    0.960
    23       8.00%     8.47%    0.945
    41       8.09%     8.50%    0.952
    97       8.15%     8.48%    0.960
mean +/- sd      : 8.08% +/- 0.06%   Sharpe 0.952 +/- 0.008

[sensitivity] signal_snr sweep (n_paths=4000)
    signal_snr   ann yield   ann vol   Sharpe
           0.5       7.03%     8.15%    0.863
             1       7.75%     8.41%    0.922
           1.5       8.03%     8.50%    0.945
             2       8.18%     8.55%    0.957
             3       8.32%     8.59%    0.969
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
8.12% with a Sharpe ratio of 0.96, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.39 Sharpe points.**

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

The Kalman filter is the Bayesian-optimal linear filter for a Gaussian linear state-space model, so it is the natural benchmark for every other forecasting device in this collection.  Here the model knows the state-space parameters; with unknown parameters one would estimate them by maximum likelihood and run the same recursion.  Extensions: a multivariate state with correlated drifts, a time-varying signal-to-noise ratio, and the Kalman filter combined with the GARCH covariance of model 75.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
