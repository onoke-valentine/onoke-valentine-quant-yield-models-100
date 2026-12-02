# Signal-Updated Means with GARCH Covariance

**Model 75 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Two information channels at once: the predictor of expected returns from the signal-filtered model, and a GARCH(1,1) filter of the common factor's variance for the covariance matrix.  The book is re-solved every period with a scenario-specific covariance whose factor block scales with the filtered variance, so the model both forecasts returns and times risk.  The volatility channel lowers the book's factor exposure exactly when the market is least rewarding per unit of risk.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The covariance at the start of period $t$ is

$$ \Sigma_t = q_t\,\sigma_F^{2}\,\beta\beta^{\top} + D, $$

with $q_t$ the GARCH(1,1) factor variance multiplier and $D$ the idiosyncratic variances, and
the expected return is $\hat\mu_t = \mu + s_t$.  The book solves, row by row,

$$ w_{t,n} = \arg\max_{w \in \mathcal{W}}\; h\,\hat\mu_{t,n}^{\top}w - \frac{\gamma}{2}\,h\, w^{\top}\Sigma_{t,n} w , $$

with the projected-gradient iteration using the row-specific matrix product
$\Sigma_{t,n} w = q_{t,n}\sigma_F^{2}\beta(\beta^{\top}w) + D w$, which is $O(K)$ per row instead
of $O(K^{2})$.  The equal-weight benchmark uses neither channel.  Because $q_t$ multiplies the
factor block only, a high $q_t$ lowers every asset's factor-driven variance share and the book "
"rotates away from high-beta assets and towards the low-beta ones, not uniformly towards cash.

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
| `garch_alpha` | `0.06` | ARCH coefficient of the factor variance recursion (reaction to last period's squared factor shock). |
| `garch_beta` | `0.88` | GARCH coefficient (persistence of the factor variance). |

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
Signal-Updated Means with GARCH Covariance  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.79%    +4.67%    0.812    1.412     -2.60%     -5.37%
benchmark (equal wt)       +6.18%   +11.10%    0.556    0.914     -7.77%    -13.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.255   yield -2.38 bps   vol -6.43 bps
vs benchmark          : alpha +1.54% p.a.   beta 0.351
model diagnostics     : active_share=1.21597, expected_return=0.0364326, factor_variance_sd=0.166092, mean_factor_variance=0.998807, sharpe_uplift=0.255206
hit rate (positive yr): 88.9%
BENCHMARK_JSON {"alpha": 0.01537, "ann_vol": 0.046745, "ann_yield": 0.037938, "benchmark_ann_vol": 0.111035, "benchmark_ann_yield": 0.061779, "benchmark_cvar95": -0.077735, "benchmark_sharpe": 0.5564, "beta": 0.3513, "cvar95": -0.026016, "family": "portfolio", "hit_rate": 0.889, "index": 75, "max_drawdown": -0.053719, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.8116, "sharpe_uplift": 0.2552, "slug": "portfolio-75-signal-and-garch-covariance", "sortino": 1.4119, "title": "Signal-Updated Means with GARCH Covariance", "x_active_share": 1.215973, "x_expected_return": 0.036433, "x_factor_variance_sd": 0.166092, "x_mean_factor_variance": 0.998807, "x_sharpe_uplift": 0.255206}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.84%     4.67%    0.822
    11       3.85%     4.68%    0.823
    23       3.79%     4.68%    0.812
    41       3.82%     4.68%    0.815
    97       3.84%     4.69%    0.820
mean +/- sd      : 3.83% +/- 0.02%   Sharpe 0.818 +/- 0.005

[sensitivity] garch_beta sweep (n_paths=4000)
    garch_beta   ann yield   ann vol   Sharpe
             0       3.83%     4.68%    0.818
           0.5       3.83%     4.68%    0.818
           0.8       3.83%     4.68%    0.820
           0.9       3.84%     4.67%    0.823
          0.95       3.86%     4.66%    0.827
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
3.79% with a Sharpe ratio of 0.81, against
6.18% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.26 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`garch_beta`) to show how the yield/risk trade-off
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

Row-specific covariances are what make volatility timing compatible with a fully vectorised optimiser: the factor structure reduces each row's matrix product to two vector operations.  The GARCH parameters are illustrative; in practice the filter would be estimated on realised factor returns and would be noisy, which is why the volatility channel adds less than the signal channel.  Extensions: GARCH on each asset's idiosyncratic variance, a multivariate DCC-GARCH, and the Kalman-filtered signal of model 73 as the mean channel.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
