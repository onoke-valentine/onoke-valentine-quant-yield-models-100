# Tail-Risk Put Overlay with Variance-Risk-Premium Timing

**Model 90 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

A signal-driven equity book plus an at-the-money put on the equal-weighted benchmark, bought only when the GARCH forecast of benchmark volatility exceeds the constant implied volatility at which the put is priced.  The overlay is the discrete version of a variance-risk-premium trade: when realised variance is predictably above implied, insurance has positive expected value *and* pays off in exactly the states in which the book loses; when implied is above forecast, the premium is a certain loss and no put is bought.  The model reports the overlay's P&L in the worst five percent of benchmark months.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $\sigma_b = \sqrt{w_b^{\top} \Sigma w_b}$ be the unconditional benchmark volatility and $\sigma_{\text{impl}} = (1 + \pi) \sigma_b$ the "
"constant implied volatility ($\pi$ the variance risk premium).  The forecast volatility for the coming month is "
"$\hat\sigma_t = \sigma_b \sqrt{q_t}$, and the put notional per unit of wealth is

$$ h_t = h_{\max} \, \mathrm{clip}\Big( \frac{\hat\sigma_t / \sigma_{\text{impl}} - 1}{\kappa},\; 0,\; 1 \Big) \times s , $$

with $\kappa$ the trigger excess and $s$ the scale.  The put is priced on the forward $F = 1 + \mu_b h$ with the Black formula, "
"$P = N(-d_2) - F N(-d_1)$, $d_1 = [\ln F + \tfrac12 \sigma_{\text{impl}}^2 h] / (\sigma_{\text{impl}} \sqrt h)$, $d_2 = d_1 - \sigma_{\text{impl}} \sqrt h$, and the overlay P&L is "
"$h_t \, (\max(-r_{b,t}, 0) - P)$.  Pricing on the forward removes the benchmark's expected return from the comparison, so with "
"$r_{b,t} \sim \mathcal{N}(\mu_b h, \hat\sigma_t^2 h)$ the overlay's expected P&L is positive exactly when $\hat\sigma_t > \sigma_{\text{impl}}$ and zero when they are equal; "
"the put also pays off precisely in the left tail, so the hedging and timing motives point the same way."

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
| `cost_bps` | `0.0` | Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book). |
| `implied_vol_premium` | `0.05` | Implied volatility of the benchmark put as a multiple of its unconditional volatility (the variance risk premium). |
| `hedge_scale` | `1.0` | Notional of the put per unit of wealth when the forecast volatility is ``hedge_trigger`` above implied. |
| `hedge_trigger` | `0.25` | Excess of forecast over implied volatility at which the hedge reaches ``hedge_scale`` notional. |
| `max_hedge` | `1.0` | Largest put notional per unit of wealth. |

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
Tail-Risk Put Overlay with Variance-Risk-Premium Timing  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.22%    +8.66%    0.949    1.741     -2.93%     -8.69%
benchmark (equal wt)       +6.18%   +11.10%    0.556    0.914     -7.77%    -13.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.392   yield +2.04 bps   vol -2.44 bps
vs benchmark          : alpha +3.70% p.a.   beta 0.695
model diagnostics     : active_share=0.466121, expected_return=0.0558675, mean_factor_variance=1.00227, mean_hedge_notional=0.0526632, overlay_pnl_annual=0.000786224, overlay_pnl_in_worst_benchmark_months=0.0496864, sharpe_uplift=0.392217
hit rate (positive yr): 93.2%
BENCHMARK_JSON {"alpha": 0.037043, "ann_vol": 0.086639, "ann_yield": 0.082186, "benchmark_ann_vol": 0.111035, "benchmark_ann_yield": 0.061779, "benchmark_cvar95": -0.077735, "benchmark_sharpe": 0.5564, "beta": 0.6947, "cvar95": -0.029275, "family": "portfolio", "hit_rate": 0.9315, "index": 90, "max_drawdown": -0.086882, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9486, "sharpe_uplift": 0.3922, "slug": "portfolio-90-variance-risk-premium-put-overlay", "sortino": 1.741, "title": "Tail-Risk Put Overlay with Variance-Risk-Premium Timing", "x_active_share": 0.466121, "x_expected_return": 0.055868, "x_mean_factor_variance": 1.002273, "x_mean_hedge_notional": 0.052663, "x_overlay_pnl_annual": 0.000786, "x_overlay_pnl_in_worst_benchmark_months": 0.049686, "x_sharpe_uplift": 0.392217}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       8.22%     8.66%    0.949
    11       8.47%     8.73%    0.971
    23       8.62%     8.68%    0.993
    41       8.27%     8.66%    0.954
    97       8.19%     8.63%    0.949
mean +/- sd      : 8.35% +/- 0.18%   Sharpe 0.963 +/- 0.019

[sensitivity] implied_vol_premium sweep (n_paths=2000)
implied_vol_premium   ann yield   ann vol   Sharpe
             0       8.35%     8.40%    0.994
          0.05       8.20%     8.65%    0.948
           0.1       8.14%     8.78%    0.927
          0.15       8.11%     8.84%    0.917
          0.25       8.10%     8.88%    0.912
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
8.22% with a Sharpe ratio of 0.95, against
6.18% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.39 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`implied_vol_premium`) to show how the yield/risk trade-off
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

Protective puts normally cost Sharpe ratio because implied volatility is above realised; this model makes the purchase conditional on a GARCH forecast that is above implied, which in a world of constant implied volatility is a genuine timing signal.  The overlay's P&L in the worst benchmark months is the number to watch: it is the insurance benefit, while the annualised overlay P&L shows whether the timing beat the premium.  The sweep over the implied-volatility premium shows the edge shrinking as puts get more expensive.  Extensions: puts priced on a smile (OTM puts richer), a VIX-like hedge asset instead of a synthetic put, and a notional cap relative to the book's beta.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
