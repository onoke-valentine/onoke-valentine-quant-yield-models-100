# Volatility-Managed Signal Book

**Model 76 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Scales the signal-driven mean-variance book by a function of its current GARCH-filtered volatility and holds the balance in cash-like instruments.  The exponent of the scaling rule is the model's knob: zero never scales, one is classic volatility targeting, two is the Merton inverse-variance rule.  When expected returns do not rise one-for-one with variance, every positive exponent raises the Sharpe ratio by overweighting calm periods, and the sweep shows how far that goes before the cash drag dominates.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $w^{R}_t$ be the risky signal-driven book and $\sigma_t(w^{R}_t)$ its ex-ante volatility from
the GARCH factor variance $q_t$ (model 68).  The exposure and the overall book are

$$ e_t = \min\Big\{1,\;\Big(\frac{\sigma^{\ast}}{\sigma_t(w^R_t)}\Big)^{\theta}\Big\}, \qquad
w_t = e_t\, w^R_t + (1 - e_t)\, e_{\text{cash}} , $$

with $\theta$ the scaling exponent and $\sigma^{\ast}$ the volatility at which the book is held
unscaled.  Moreira & Muir (2017) show that if expected returns are constant while variance varies,
the Sharpe ratio of the managed portfolio is increasing in the managed fund's covariance with
$1/\sigma_t^{2}$, i.e. in $\theta$; the cost is the drag from holding cash, which grows with $\theta$ "
"and with the gap between the risky book's yield and the cash yield.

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
| `vol_target` | `0.08` | Annualised volatility at which the risky book is held at full exposure. |
| `vol_sensitivity` | `1.0` | Exponent of the volatility-scaling rule: 0 = never scale, 1 = target volatility, 2 = Merton (inverse-variance) scaling. |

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
Volatility-Managed Signal Book  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.29%    +8.04%    0.906    1.622     -3.23%     -8.38%
benchmark (equal wt)       +6.18%   +11.10%    0.556    0.914     -7.77%    -13.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.350   yield +1.11 bps   vol -3.06 bps
vs benchmark          : alpha +3.02% p.a.   beta 0.661
model diagnostics     : active_share=0.520334, avg_exposure=0.696642, expected_return=0.0527996, mean_factor_variance=0.998807, sharpe_uplift=0.349982
hit rate (positive yr): 92.2%
BENCHMARK_JSON {"alpha": 0.03016, "ann_vol": 0.0804, "ann_yield": 0.072872, "benchmark_ann_vol": 0.111035, "benchmark_ann_yield": 0.061779, "benchmark_cvar95": -0.077735, "benchmark_sharpe": 0.5564, "beta": 0.6611, "cvar95": -0.032333, "family": "portfolio", "hit_rate": 0.9225, "index": 76, "max_drawdown": -0.083837, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9064, "sharpe_uplift": 0.35, "slug": "portfolio-76-volatility-managed-signal-book", "sortino": 1.6217, "title": "Volatility-Managed Signal Book", "x_active_share": 0.520334, "x_avg_exposure": 0.696642, "x_expected_return": 0.0528, "x_mean_factor_variance": 0.998807, "x_sharpe_uplift": 0.349982}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.31%     8.04%    0.909
    11       7.39%     8.05%    0.918
    23       7.32%     8.03%    0.911
    41       7.34%     8.07%    0.909
    97       7.26%     8.06%    0.901
mean +/- sd      : 7.32% +/- 0.05%   Sharpe 0.910 +/- 0.006

[sensitivity] vol_sensitivity sweep (n_paths=4000)
vol_sensitivity   ann yield   ann vol   Sharpe
             0       8.10%     8.88%    0.912
           0.5       7.66%     8.39%    0.913
             1       7.31%     8.04%    0.909
           1.5       7.04%     7.82%    0.901
             2       6.86%     7.71%    0.891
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
7.29% with a Sharpe ratio of 0.91, against
6.18% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.35 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`vol_sensitivity`) to show how the yield/risk trade-off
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

Volatility management is one of the most robust findings in empirical asset pricing and needs no forecasting skill, which makes it a natural companion to the signal book: the two channels are additive because one times the *mean* and the other the *variance*.  The cash-like asset plays the role of the risk-free asset; with a leverage cap of one the rule can only de-risk, never leverage up.  Extensions: an estimated (noisy) volatility filter, a managed version of the Hamilton and Kalman models, and a target that depends on the signal strength.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
