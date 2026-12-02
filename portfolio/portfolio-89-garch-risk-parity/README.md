# Risk Parity with a GARCH-Updated Covariance

**Model 89 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Equal-risk-contribution allocation re-solved every month on a covariance whose common-factor variance follows a GARCH(1,1) process known at the start of each period.  When the factor variance is high, the risk contribution of every high-beta asset rises and the risk-parity solver shifts weight towards low-beta names - the rule therefore times factor volatility without any return forecast and without the corner solutions of a minimum-variance optimiser.  The cyclical-coordinate solver runs on all scenarios at once and converges to equal risk contributions to machine precision.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With the factor variance $q_{t,n}$ of scenario $n$, the covariance is $\Sigma_{t,n} = q_{t,n} \sigma_F^2 \beta\beta^{\top} + D$ "
"and the risk-parity book $w_{t,n}$ solves

$$ w_k (\Sigma_{t,n} w)_k = \frac{1}{K} w^{\top} \Sigma_{t,n} w \quad \text{for every } k, \qquad \mathbf{1}^{\top} w = 1, $$

solved row by row with the cyclical-coordinate method: holding the other weights fixed, the condition for $w_i$ is the quadratic "
"$\Sigma_{ii} w_i^2 + w_i \sum_{j \ne i} \Sigma_{ij} w_j - (w^{\top}\Sigma w)/K = 0$, whose positive root is the update; sweeps stop at a "
"tolerance of $10^{-10}$ and the capped-simplex projection of the simulator enforces $w \le c$.  Since $\Sigma_{ii}$ of a high-beta asset "
"grows with $q_{t,n}$ while that of a low-beta asset does not, the equal-risk solution rotates towards low beta as $q$ rises."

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
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `drift_persistence` | `0.9` | AR(1) persistence of the latent deviation of each asset's expected return from its long-run value. |
| `drift_sd` | `0.04` | Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal). |
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor of the latent drift. |
| `garch_alpha` | `0.06` | ARCH coefficient of the factor variance recursion. |
| `garch_beta` | `0.88` | GARCH coefficient (persistence of the factor variance). |
| `cost_bps` | `0.0` | Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book). |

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
Risk Parity with a GARCH-Updated Covariance  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.70%    +6.98%    0.673    1.133     -4.28%     -8.25%
benchmark (equal wt)       +6.18%   +11.10%    0.556    0.914     -7.77%    -13.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.116   yield -1.48 bps   vol -4.12 bps
vs benchmark          : alpha +0.82% p.a.   beta 0.613
model diagnostics     : active_share=0.626642, expected_return=0.0484351, factor_exposure=0.442156, mean_factor_variance=0.998807, risk_contribution_spread=1.11609e-12, sharpe_uplift=0.116287
hit rate (positive yr): 86.4%
BENCHMARK_JSON {"alpha": 0.008207, "ann_vol": 0.069813, "ann_yield": 0.046962, "benchmark_ann_vol": 0.111035, "benchmark_ann_yield": 0.061779, "benchmark_cvar95": -0.077735, "benchmark_sharpe": 0.5564, "beta": 0.6126, "cvar95": -0.042841, "family": "portfolio", "hit_rate": 0.864, "index": 89, "max_drawdown": -0.08253, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.6727, "sharpe_uplift": 0.1163, "slug": "portfolio-89-garch-risk-parity", "sortino": 1.1329, "title": "Risk Parity with a GARCH-Updated Covariance", "x_active_share": 0.626642, "x_expected_return": 0.048435, "x_factor_exposure": 0.442156, "x_mean_factor_variance": 0.998807, "x_risk_contribution_spread": 0.0, "x_sharpe_uplift": 0.116287}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       4.70%     6.98%    0.673
    11       4.84%     6.97%    0.693
    23       5.07%     6.99%    0.725
    41       4.74%     6.97%    0.680
    97       4.72%     6.96%    0.679
mean +/- sd      : 4.81% +/- 0.15%   Sharpe 0.690 +/- 0.021

[sensitivity] garch_beta sweep (n_paths=2000)
    garch_beta   ann yield   ann vol   Sharpe
             0       4.78%     7.01%    0.681
           0.5       4.78%     7.01%    0.682
           0.8       4.77%     6.99%    0.683
          0.88       4.77%     6.98%    0.684
          0.95       4.77%     6.95%    0.687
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
4.70% with a Sharpe ratio of 0.67, against
6.18% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.12 Sharpe points.**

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

Risk parity is usually sold as forecast-free, but it still needs a covariance, and a GARCH-updated one turns it into a volatility-timing rule with a smooth, non-corner response: the book's beta falls as the factor variance rises.  The sweep over the GARCH persistence shows how much of the realised Sharpe ratio comes from that timing compared with the static risk-parity book of model 53.  Extensions: risk budgets other than equal (the same solver with a budget vector), a correlation dynamics (DCC) in addition to the factor variance, and the EWMA covariance of model 92 as the estimator.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
