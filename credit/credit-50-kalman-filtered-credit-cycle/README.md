# Kalman-Filtered Credit Cycle

**Model 50 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Runs a high-yield bond book that is rebalanced every month against a
latent credit cycle. Every name's default intensity rises and falls with
a common unobserved cycle, an Ornstein-Uhlenbeck process that the model
never observes directly; what it sees is the monthly default count of a
large rated panel, a Poisson signal whose mean moves with the cycle,
and it nowcasts the cycle with a Kalman filter. Ratings, and therefore
spreads, are reviewed once a year on a staggered calendar, so at any
time some quotes are fresh and others are up to eleven months stale.
Each month the long-only mean-variance book is rebuilt from the quotes
and the filtered default probabilities: it leans towards the names whose
stale quotes still pay for a risk that has since faded and away from
those whose quotes have fallen behind a deteriorating cycle. The
benchmark is the equal-weighted book on the same quotes and defaults.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Cycle and defaults.** The latent cycle follows $c_{t+1} = c_t(1-\kappa h) + \sigma_c\sqrt{2\kappa}\,\sqrt{h}\,\xi_t$
with stationary variance $\sigma_c^2$. Name $k$'s intensity is $\lambda_k(c) = \lambda_k(0)\,e^{\beta c}$ with
$\lambda_k(0)$ the Merton intensity at a neutral cycle, and its period probability is $p_k(c) = 1 - e^{-\lambda_k(c) h}$.
Defaults follow a one-factor Gaussian copula with correlation $\rho$ on those probabilities.

**Observation and filter.** The panel of $N$ rated names publishes $y_t \sim \mathrm{Poisson}(N\,\bar p(c_t))$ with
$\bar p$ the cross-sectional average period probability. The filter predicts $c_{t|t-1} = \hat c_{t-1}(1-\kappa h)$,
$P_{t|t-1} = P_{t-1}(1-\kappa h)^2 + 2\kappa\sigma_c^2 h$ and updates with the local slope $m'(\hat c)$ of the
expected count and the Poisson variance: $K_t = P_{t|t-1} m' / (m'^2 P_{t|t-1} + m)$,
$\hat c_t = \hat c_{t|t-1} + K_t (y_t - m(\hat c_{t|t-1}))$.

**Quotes.** Name $k$ is reviewed in month $r_k$ of every year; its quote is frozen at
$s_k = \delta\,(1+\pi)\,P_k(c_{\text{review}})$ with $P_k(c) = 1 - e^{-\lambda_k(c)}$ until the next review.

**Allocation.** Every period the long-only mean-variance problem
$\max_w w^\top\mu - \tfrac{\gamma}{2} w^\top\Sigma w$, $\sum w = 1$, $0 \le w_k \le \bar w$, is solved for every
scenario with $\mu_k = s_k h - \delta\,\hat p_k$ and $\Sigma = \rho\, vv^\top + (1-\rho)\,\mathrm{diag}(v^2) + s^2 I$,
$v_k = \delta\sqrt{\hat p_k(1-\hat p_k)}$, $\hat p_k = p_k(\hat c_t)$, by accelerated projected gradient onto the
capped simplex. The benchmark is the equal-weighted book on the same quotes and defaults.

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
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Horizon of the Merton spot default probability at a neutral cycle, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion of the per-period allocation (higher = closer to equal weight). |
| `max_weight` | `0.35` | Long-only position cap per name in every period. |
| `cycle_kappa` | `3.0` | Mean reversion of the latent credit cycle, per year. |
| `cycle_sd` | `0.8` | Stationary standard deviation of the credit cycle (the cycle enters the hazard as exp(beta c)). |
| `cycle_beta` | `1.5` | Sensitivity of every name's log default intensity to the cycle. |
| `pool_size` | `10000` | Number of rated names in the panel whose monthly default count is published (the filter's observation). |
| `review_month` | `(0, 1, 2, 3, 4, 5, 6, 7, 8, 9)` | Month of the year in which each name's rating (and therefore its quote) is reviewed. |
| `risk_premium` | `0.5` | Risk premium the market adds to the expected loss at the review date. |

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
Kalman-Filtered Credit Cycle  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.47%    +6.81%    1.244    1.613     -1.19%    -11.31%
benchmark (equal wt)       +0.45%    +6.19%    0.073    0.079     -7.57%    -14.97%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +1.171   yield +8.01 bps   vol +0.61 bps
vs benchmark          : alpha +7.99% p.a.   beta 0.611
model diagnostics     : avg_turnover=1.26353, cycle_sd=0.8, filter_corr=0.9226, filter_rmse=0.439593, max_weight_hit=0.142529
hit rate (positive yr): 96.7%
BENCHMARK_JSON {"alpha": 0.079855, "ann_vol": 0.06806, "ann_yield": 0.08466, "benchmark_ann_vol": 0.061911, "benchmark_ann_yield": 0.004529, "benchmark_cvar95": -0.07568, "benchmark_sharpe": 0.0731, "beta": 0.6108, "cvar95": -0.011947, "family": "credit", "hit_rate": 0.9668, "index": 50, "max_drawdown": -0.113076, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 1.2439, "sharpe_uplift": 1.1708, "slug": "credit-50-kalman-filtered-credit-cycle", "sortino": 1.613, "title": "Kalman-Filtered Credit Cycle", "x_avg_turnover": 1.263526, "x_cycle_sd": 0.8, "x_filter_corr": 0.9226, "x_filter_rmse": 0.439593, "x_max_weight_hit": 0.142529}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.53%     6.79%    1.257
    11       8.61%     6.81%    1.266
    23       8.50%     6.71%    1.268
    41       8.67%     6.80%    1.275
    97       8.55%     6.80%    1.256
mean +/- sd      : 8.57% +/- 0.07%   Sharpe 1.264 +/- 0.008

[sensitivity] cycle_sd sweep (n_paths=4000)
      cycle_sd   ann yield   ann vol   Sharpe
           0.4       4.40%     5.59%    0.788
           0.6       6.32%     6.24%    1.013
           0.8       8.53%     6.79%    1.257
           1.2      10.74%     9.87%    1.088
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
8.47% with a Sharpe ratio of 1.24, against
0.45% and 0.07 for the benchmark — a
risk-adjusted uplift of +1.17 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`cycle_sd`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `12` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

The filter is an extended Kalman filter because the default count is a
non-linear function of the cycle; the Poisson variance is the observation
noise. Each Monte-Carlo path is its own world with its own cycle, panel
count and filtered estimate, and the book is re-solved path by path, so
the reported weights are time and scenario averages. The rating calendar
is staggered across the ten names, which is what turns a common cycle
into relative mispricing between names.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
