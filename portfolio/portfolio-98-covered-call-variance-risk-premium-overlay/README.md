# Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing

**Model 98 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The mirror image of model 90: a signal-driven book that *sells* at-the-money calls on the equal-weighted benchmark when the GARCH forecast of benchmark volatility is below the constant implied volatility, collecting the premium and paying max(r_b, 0).  Selling insurance when it is expensive earns the variance risk premium in calm periods and gives it back in rallies; the short call is also a short-delta position that hedges part of the book's benchmark exposure, so the overlay adds the premium to the expected return and lowers the volatility, and the Sharpe ratio rises sharply - the benchmark is Gaussian and implied volatility is constant, so the short calls are never surprised by a fat tail - at the price of a negatively skewed return distribution.  The model reports the overlay P&L in the best five percent of benchmark months, where the short calls hurt most.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With $\sigma_b$ the unconditional benchmark volatility, $\sigma_{\text{impl}} = (1 + \pi)\sigma_b$ the implied volatility and $\hat\sigma_t = \sigma_b \sqrt{q_t}$ the forecast, the notional sold is

$$ h_t = h_{\max} \, \mathrm{clip}\Big( \frac{\sigma_{\text{impl}} / \hat\sigma_t - 1}{\kappa},\; 0,\; 1 \Big) \times s , $$

the option is priced on the forward $F = 1 + \mu_b h$ with the Black formula, $C = F N(d_1) - N(d_2)$, $d_1 = [\ln F + \tfrac12 \sigma_{\text{impl}}^2 h] / (\sigma_{\text{impl}} \sqrt h)$, $d_2 = d_1 - \sigma_{\text{impl}} \sqrt h$, and the overlay P&L is "
"$h_t\,(C - \max(r_{b,t}, 0))$.  Pricing on the forward removes the benchmark's expected return from the comparison, so the implied volatility is the only difference between the price and the expected payoff: with $r_{b,t} \sim \mathcal{N}(\mu_b h, \hat\sigma_t^2 h)$ the sale has positive expected value exactly when "
"$\hat\sigma_t < \sigma_{\text{impl}}$ and zero when they are equal.  The overlay is also a short-delta position (an at-the-forward call has a delta near one half), so it hedges part of the book's benchmark exposure as well as collecting the premium; it adds income in most months and gives it back in the best months of the benchmark, the opposite sign of the skewness the protective put of model 90 produces."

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
| `implied_vol_premium` | `0.1` | Implied volatility of the benchmark call as a multiple of its unconditional volatility (the variance risk premium). |
| `hedge_scale` | `1.0` | Notional of the calls sold per unit of wealth when the forecast volatility is ``hedge_trigger`` below implied. |
| `hedge_trigger` | `0.25` | Shortfall of forecast below implied volatility at which the sale reaches ``hedge_scale`` notional. |
| `max_hedge` | `1.0` | Largest call notional sold per unit of wealth. |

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
Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +9.39%    +6.97%    1.346    2.441     -0.97%     -6.94%
benchmark (equal wt)       +6.18%   +11.10%    0.556    0.914     -7.77%    -13.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.789   yield +3.21 bps   vol -4.13 bps
vs benchmark          : alpha +6.03% p.a.   beta 0.488
model diagnostics     : active_share=0.466121, expected_return=0.0558675, mean_call_notional=0.458167, mean_factor_variance=1.00227, overlay_pnl_annual=0.010746, overlay_pnl_in_best_benchmark_months=-0.250734, sharpe_uplift=0.789333
hit rate (positive yr): 97.0%
BENCHMARK_JSON {"alpha": 0.060269, "ann_vol": 0.069748, "ann_yield": 0.093861, "benchmark_ann_vol": 0.111035, "benchmark_ann_yield": 0.061779, "benchmark_cvar95": -0.077735, "benchmark_sharpe": 0.5564, "beta": 0.4884, "cvar95": -0.009696, "family": "portfolio", "hit_rate": 0.9695, "index": 98, "max_drawdown": -0.06937, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 1.3457, "sharpe_uplift": 0.7893, "slug": "portfolio-98-covered-call-variance-risk-premium-overlay", "sortino": 2.4414, "title": "Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing", "x_active_share": 0.466121, "x_expected_return": 0.055868, "x_mean_call_notional": 0.458167, "x_mean_factor_variance": 1.002273, "x_overlay_pnl_annual": 0.010746, "x_overlay_pnl_in_best_benchmark_months": -0.250734, "x_sharpe_uplift": 0.789333}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       9.39%     6.97%    1.346
    11       9.58%     7.02%    1.365
    23       9.75%     6.98%    1.397
    41       9.43%     6.98%    1.351
    97       9.45%     6.93%    1.364
mean +/- sd      : 9.52% +/- 0.15%   Sharpe 1.364 +/- 0.020

[sensitivity] implied_vol_premium sweep (n_paths=2000)
implied_vol_premium   ann yield   ann vol   Sharpe
             0       8.33%     8.23%    1.012
          0.05       8.71%     7.61%    1.144
           0.1       9.34%     6.96%    1.342
           0.2      11.21%     5.95%    1.884
           0.3      13.26%     5.51%    2.407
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
9.39% with a Sharpe ratio of 1.35, against
6.18% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.79 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`implied_vol_premium`) to show how the yield/risk trade-off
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

Buy-write funds are sold on the back of the variance risk premium, and this model shows both sides of the trade: the premium is collected in most months, and the short calls give it back when the benchmark rallies.  The timing rule only sells when the forecast volatility is below implied, which in a world of constant implied volatility makes the expected P&L of every sale positive; the sweep over the implied-volatility premium shows how fast the edge disappears as implied volatility falls towards the forecast.  Extensions: out-of-the-money calls on a smile, a delta cap, and a joint put-and-call overlay (a collar or an iron butterfly) sized by the sign of the variance risk premium.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
