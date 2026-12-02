# Volatility-Targeted Tangency Book with a Cash Leg

**Model 94 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Holds the capped maximum-Sharpe (tangency) book of model 54 and scales it to a target volatility using the GARCH forecast of its own ex-ante variance, with the balance in cash and the exposure capped at one.  Unlike the long-only volatility targeting of model 68, which can only rotate the book inside the simplex, this rule de-levers when the forecast variance rises and restores the full position when it falls, so the strategy's realised volatility tracks the target.  The Sharpe ratio is essentially unchanged - the tangency book has a low beta, so its variance reacts little to the factor state - and the model reports the average and minimum exposure and the volatility of the unscaled tangency book, which is what the target has to be set against.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $w^{\ast}$ be the capped tangency book and $\hat\sigma_t = \sqrt{q_t\, \sigma_F^2 (\beta^{\top} w^{\ast})^2 + \sum_k (w_k^{\ast} d_k)^2}$ its ex-ante volatility when the factor variance multiplier is $q_t$.  The exposure and the book are

$$ e_t = \min\Big\{1, \frac{\sigma^{\ast}}{\hat\sigma_t}\Big\}, \qquad w_t = e_t\, w^{\ast} + (1 - e_t)\, e_{\text{cash}}, $$

with $\sigma^{\ast}$ the target volatility; the cap at one forbids leverage, so the rule only ever de-risks.  Under the one-factor model the forecast volatility scales with $\sqrt{q_t}$, which is known at the start of the period and persistent (GARCH persistence $a + b = 0.94$), so the exposure falls *before* the high-variance period is realised - the leading-indicator property that distinguishes volatility targeting from drawdown control (model 82).  The strategy return is $r_t = e_t (w^{\ast})^{\top} R_t$ and its Sharpe ratio is that of the tangency book plus the covariance between $e_t$ and the book's future return."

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
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `risk_aversion` | `8.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `garch_alpha` | `0.06` | ARCH coefficient of the factor variance recursion. |
| `garch_beta` | `0.88` | GARCH coefficient (persistence of the factor variance). |
| `target_vol` | `0.035` | Annualised volatility the strategy tries to hold; the exposure is capped at one, so it can de-lever but not leverage. |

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
Volatility-Targeted Tangency Book with a Cash Leg  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.76%    +3.49%    0.793    1.371     -0.49%     -4.74%
benchmark (equal wt)       +6.22%   +11.15%    0.558    0.916     -4.47%    -16.52%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.235   yield -3.46 bps   vol -7.66 bps
vs benchmark          : alpha +1.01% p.a.   beta 0.270
model diagnostics     : active_share=0.923724, avg_exposure=0.706207, expected_return=0.0277284, exposure_min=0.483222, mean_factor_variance=0.999724, sharpe_uplift=0.234601, tangency_book_vol=0.0498668
hit rate (positive yr): 95.9%
BENCHMARK_JSON {"alpha": 0.010105, "ann_vol": 0.034879, "ann_yield": 0.027643, "benchmark_ann_vol": 0.1115, "benchmark_ann_yield": 0.062211, "benchmark_cvar95": -0.044689, "benchmark_sharpe": 0.5579, "beta": 0.2698, "cvar95": -0.004852, "family": "portfolio", "hit_rate": 0.959, "index": 94, "max_drawdown": -0.047403, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7925, "sharpe_uplift": 0.2346, "slug": "portfolio-94-volatility-targeted-tangency-cash-leg", "sortino": 1.3707, "title": "Volatility-Targeted Tangency Book with a Cash Leg", "x_active_share": 0.923724, "x_avg_exposure": 0.706207, "x_expected_return": 0.027728, "x_exposure_min": 0.483222, "x_mean_factor_variance": 0.999724, "x_sharpe_uplift": 0.234601, "x_tangency_book_vol": 0.049867}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.75%     3.49%    0.790
    11       2.79%     3.48%    0.801
    23       2.77%     3.49%    0.795
    41       2.74%     3.48%    0.787
    97       2.78%     3.48%    0.799
mean +/- sd      : 2.77% +/- 0.02%   Sharpe 0.794 +/- 0.006

[sensitivity] target_vol sweep (n_paths=4000)
    target_vol   ann yield   ann vol   Sharpe
          0.02       1.58%     1.99%    0.792
          0.03       2.36%     2.99%    0.791
         0.035       2.75%     3.49%    0.790
         0.045       3.53%     4.48%    0.789
          0.06       3.89%     4.95%    0.785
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
2.76% with a Sharpe ratio of 0.79, against
6.22% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.23 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`target_vol`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `11` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

Volatility targeting comes in two flavours: the long-only one (model 68) that reshuffles weights inside the simplex and the one here that scales the whole book against cash.  Only the second can deliver what the rule promises - a stable realised volatility - because the first cannot reduce total exposure.  The cost is a lower average exposure and hence a lower expected return; the benefit is the volatility-managed Sharpe gain, which exists when high variance coincides with lower risk-adjusted returns, as it does under GARCH.  Here the gain is negligible because the capped tangency book holds mostly low-beta names whose variance is idiosyncratic and barely moves with q; a high-beta risky leg would show it.  The sweep over the target shows the trade-off: a low target holds the volatility at the target with a small average exposure; a high target leaves the book almost always fully invested and the rule converges to the plain tangency book.  Extensions: a leverage cap above one with a borrowing cost, a target on the *drawdown* rather than the volatility, and the same rule applied to the signal-updated tangency of model 87.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
