# Dynamic Maximum-Sharpe Rebalancing under a GARCH Covariance

**Model 87 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Re-solves the capped tangency portfolio every month on the signal-updated forecast *and* a GARCH(1,1) covariance in which the common factor's variance is scenario-specific: when the factor variance is high every scenario's covariance is inflated along the factor direction, so the Sharpe-maximising book rotates towards low-beta assets and the implied risk aversion rises.  The model combines the two dynamic edges of this collection - a filtered return forecast and volatility timing - inside a single objective.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $\hat\mu_{t,n} = \mu + s_{t,n}$ be the signal-updated annual forecast and $q_{t,n}$ the factor variance of
scenario $n$ at date $t$ (known before the period's shock, $\mathbb{E}[q] = 1$).  The scenario covariance is

$$ \Sigma_{t,n} = q_{t,n}\,\sigma_F^{2}\,\beta\beta^{\top} + D , $$

and the capped tangency portfolio is the capped mean-variance solution at the risk aversion that maximises the
forecast Sharpe ratio:

$$ \gamma_t^{\ast} = \arg\max_{\gamma}\; \frac{1}{N}\sum_{n} \frac{\hat\mu_{t,n}^{\top} w_n(\gamma)}{\sqrt{w_n(\gamma)^{\top} \Sigma_{t,n} w_n(\gamma)}}, \qquad
w_n(\gamma) = \arg\max_{\mathbf{1}^{\top} w = 1,\; 0 \le w \le c}\; \hat\mu_{t,n}^{\top} w - \tfrac{\gamma}{2} w^{\top} \Sigma_{t,n} w . $$

The one-dimensional search is a golden section on $\log\gamma$; each inner solve is a warm-started FISTA
iteration with the capped-simplex projection.  For a given $\gamma$, a larger $q_{t,n}$ raises the
variance of every high-beta asset, so the optimal book shifts towards low-beta names - the covariance
channel of volatility timing - while $\gamma_t^{\ast}$ itself moves with the strength of the forecast.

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
Dynamic Maximum-Sharpe Rebalancing under a GARCH Covariance  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.72%    +6.93%    0.969    1.767     -2.43%     -7.06%
benchmark (equal wt)       +6.18%   +11.10%    0.556    0.914     -7.77%    -13.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.413   yield +0.54 bps   vol -4.17 bps
vs benchmark          : alpha +3.12% p.a.   beta 0.553
model diagnostics     : active_share=0.732275, expected_return=0.0473161, factor_exposure=0.415206, implied_risk_aversion=1.23493, mean_factor_variance=0.998807, sharpe_uplift=0.41274
hit rate (positive yr): 93.5%
BENCHMARK_JSON {"alpha": 0.031189, "ann_vol": 0.069303, "ann_yield": 0.067164, "benchmark_ann_vol": 0.111035, "benchmark_ann_yield": 0.061779, "benchmark_cvar95": -0.077735, "benchmark_sharpe": 0.5564, "beta": 0.5528, "cvar95": -0.024266, "family": "portfolio", "hit_rate": 0.935, "index": 87, "max_drawdown": -0.070621, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9691, "sharpe_uplift": 0.4127, "slug": "portfolio-87-garch-dynamic-maximum-sharpe", "sortino": 1.7674, "title": "Dynamic Maximum-Sharpe Rebalancing under a GARCH Covariance", "x_active_share": 0.732275, "x_expected_return": 0.047316, "x_factor_exposure": 0.415206, "x_implied_risk_aversion": 1.234929, "x_mean_factor_variance": 0.998807, "x_sharpe_uplift": 0.41274}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       6.72%     6.93%    0.969
    11       6.91%     6.98%    0.989
    23       7.05%     6.93%    1.016
    41       6.76%     6.94%    0.973
    97       6.74%     6.91%    0.975
mean +/- sd      : 6.83% +/- 0.14%   Sharpe 0.985 +/- 0.019

[sensitivity] garch_beta sweep (n_paths=2000)
    garch_beta   ann yield   ann vol   Sharpe
             0       6.70%     6.93%    0.967
           0.5       6.71%     6.93%    0.967
           0.8       6.71%     6.93%    0.969
          0.88       6.72%     6.93%    0.970
          0.95       6.74%     6.91%    0.975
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
6.72% with a Sharpe ratio of 0.97, against
6.18% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.41 Sharpe points.**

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

Model 77 times the *forecast*; model 81 times the *covariance*; this model does both inside one objective.  In this data-generating process the two edges do not stack: the Sharpe ratio is essentially the one model 77 already achieves, because a capped tangency rule that re-optimises on the forecast every month already adapts to most of what the GARCH variance tells it, and with a single factor the extra information only changes *which* low-beta names are held when the factor variance is high (the test shows the book's beta falling from about 0.5 to 0.2 between a calm and a wild scenario).  The sweep over the GARCH persistence shows how little the realised Sharpe moves with it.  Extensions: a cash leg so the rule can de-lever instead of rotating, a DCC-style correlation dynamics, and a multi-step-ahead variance forecast q_{t+k} = 1 + (a+b)^{k-1}(q_t - 1).

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
