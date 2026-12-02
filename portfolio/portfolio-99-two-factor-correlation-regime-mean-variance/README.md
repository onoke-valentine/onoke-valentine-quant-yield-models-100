# Two-Factor Correlation-Regime Mean-Variance Allocation

**Model 99 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Adds a second common factor - a growth/credit cycle factor loaded by EM equity, high yield, commodities and REITs - with its own GARCH(1,1) variance, so that the correlations *between* groups of assets move over time instead of only the overall level of risk.  The signal-updated mean-variance book is re-solved every month on each scenario's two-factor covariance: when the second factor's variance is high the four sensitive assets become more correlated with each other and the optimiser diversifies away from them, lowering the book's exposure to that factor.  The model reports the exposure to each factor and both variance paths.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With loadings $\beta$ on the market factor and $\eta$ on the second factor, asset returns are $r_k = h(\mu_k + x_k) + \beta_k F_1 + \eta_k F_2 + \varepsilon_k$, "
"$F_i = \sigma_i \sqrt{q_i h}\, z_i$, and each $q_i$ follows its own GARCH(1,1) recursion.  The scenario covariance is

$$ \Sigma_{t,n} = q_{1,t,n}\, \sigma_1^2\, \beta\beta^{\top} + q_{2,t,n}\, \sigma_2^2\, \eta\eta^{\top} + D , $$

whose off-diagonal entries $\beta_i\beta_j q_1 \sigma_1^2 + \eta_i\eta_j q_2 \sigma_2^2$ between two second-factor names rise with $q_2$ while the entries between a second-factor name and a "
"market-only name do not: this is a *correlation* regime, not only a variance regime.  The book is the capped long-only mean-variance solution on $(\hat\mu_{t,n}, \Sigma_{t,n})$ "
"row by row, solved with a FISTA iteration whose step uses the largest eigenvalue across scenarios; idiosyncratic volatilities are backed out of the asset volatilities as $d_k^2 = \sigma_k^2 - \beta_k^2\sigma_1^2 - \eta_k^2\sigma_2^2$."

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
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor of the latent drift. |
| `garch_alpha` | `0.06` | ARCH coefficient of the factor variance recursion. |
| `garch_beta` | `0.88` | GARCH coefficient (persistence of the factor variance). |
| `second_factor_vol` | `0.08` | Annual volatility of the second common factor (a growth / credit cycle factor loaded by EM equity, high yield, commodities and REITs). |
| `betas_second` | `(0.0, 0.6, 0.7, 0.3, 0.5, 0.4, 0.0, 0.0)` | Loadings of the eight asset classes on the second factor. |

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
Two-Factor Correlation-Regime Mean-Variance Allocation  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.11%    +8.93%    0.908    1.627     -3.45%     -9.22%
benchmark (equal wt)       +6.20%   +11.33%    0.547    0.897     -7.99%    -13.80%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.361   yield +1.91 bps   vol -2.40 bps
vs benchmark          : alpha +3.45% p.a.   beta 0.717
model diagnostics     : active_share=0.461223, expected_return=0.0556413, first_factor_exposure=0.52913, mean_first_factor_variance=0.998807, mean_second_factor_variance=1.00159, second_factor_exposure=0.250629, sharpe_uplift=0.360995
hit rate (positive yr): 92.5%
BENCHMARK_JSON {"alpha": 0.034518, "ann_vol": 0.089299, "ann_yield": 0.081102, "benchmark_ann_vol": 0.113308, "benchmark_ann_yield": 0.062004, "benchmark_cvar95": -0.079948, "benchmark_sharpe": 0.5472, "beta": 0.7173, "cvar95": -0.034539, "family": "portfolio", "hit_rate": 0.9255, "index": 99, "max_drawdown": -0.092199, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9082, "sharpe_uplift": 0.361, "slug": "portfolio-99-two-factor-correlation-regime-mean-variance", "sortino": 1.6274, "title": "Two-Factor Correlation-Regime Mean-Variance Allocation", "x_active_share": 0.461223, "x_expected_return": 0.055641, "x_first_factor_exposure": 0.52913, "x_mean_first_factor_variance": 0.998807, "x_mean_second_factor_variance": 1.001593, "x_second_factor_exposure": 0.250629, "x_sharpe_uplift": 0.360995}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       8.11%     8.93%    0.908
    11       8.28%     8.95%    0.925
    23       8.51%     8.93%    0.952
    41       8.04%     8.92%    0.901
    97       8.05%     8.86%    0.909
mean +/- sd      : 8.20% +/- 0.20%   Sharpe 0.919 +/- 0.021

[sensitivity] second_factor_vol sweep (n_paths=2000)
second_factor_vol   ann yield   ann vol   Sharpe
          0.02       8.08%     8.89%    0.908
          0.05       8.06%     8.91%    0.905
          0.08       8.03%     8.92%    0.900
          0.12       7.97%     8.94%    0.892
          0.16       7.84%     9.04%    0.867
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
8.11% with a Sharpe ratio of 0.91, against
6.20% and 0.55 for the benchmark — a
risk-adjusted uplift of +0.36 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`second_factor_vol`) to show how the yield/risk trade-off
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

A one-factor GARCH model can only move the level of risk; the correlations between assets are fixed functions of the factor variance.  With a second factor the covariance matrix changes *shape* - the assets that share the second loading converge when its variance rises - and a mean-variance optimiser responds by diversifying across the two factor groups.  The sweep over the second factor's unconditional volatility shows the exposure shifting as the factor becomes a material share of asset risk.  Extensions: a DCC model with correlations driven by a single persistent factor, three or more factors estimated by principal components, and the two-factor covariance inside the tangency rule of model 87.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
