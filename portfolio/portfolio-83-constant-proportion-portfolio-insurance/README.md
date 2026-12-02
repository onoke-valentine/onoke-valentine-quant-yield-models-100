# Constant-Proportion Portfolio Insurance (CPPI)

**Model 83 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Classic CPPI: a floor is set at a fraction of the running peak wealth, the cushion above it is multiplied by a leverage factor and invested in the risky signal book, and the rest is held in cash.  The rule guarantees the floor as long as the multiplier is not breached by a single-period jump, and it systematically sells after losses and buys after gains.  In this model the risky leg has a genuine forecasting edge, so the insured book still beats the equal-weighted benchmark while carrying smaller drawdowns.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With peak $P_t$, floor $F_t = \alpha P_t$, cushion $C_t = W_t - F_t$ and multiplier $m$, the exposure is

$$ e_t = \min\Big\{1,\; m\,\frac{C_t}{W_t}\Big\}, \qquad w_t = e_t\, w^R_t + (1 - e_t)\, e_{\text{cash}} . $$

Between rebalances the risky leg evolves as $dC_t = e_t W_t\, dR_t = m C_t\, dR_t$, so the cushion "
"follows $dC/C = m\,dR$ and, with continuous rebalancing, $C_t = C_0 \exp(m R_t - \tfrac12 m^2 \sigma^2 t)$ "
"can never reach zero in a diffusion; with discrete rebalancing a single-period loss larger than "
"$1/m$ breaches the floor (the *cash-lock* risk), which is why $m$ is chosen so that $1/m$ exceeds "
"any plausible one-period loss.  The strategy is *convex* in the risky asset: it holds more of it "
"after gains, which is the opposite of the drawdown rule's *concave* response.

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
| `cost_bps` | `5.0` | Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book). |
| `floor_fraction` | `0.8` | Floor as a fraction of the running peak wealth (the guaranteed fraction of the high-water mark). |
| `multiplier` | `3.0` | CPPI multiplier: the risky exposure is multiplier * cushion / wealth, capped at one. |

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
Constant-Proportion Portfolio Insurance (CPPI)  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.43%    +4.99%    0.888    1.578     -1.82%     -5.20%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.324   yield -1.87 bps   vol -6.17 bps
vs benchmark          : alpha +1.78% p.a.   beta 0.404
model diagnostics     : active_share=0.447259, annual_turnover=2.54141, avg_exposure=0.557689, expected_return=0.0311646, max_drawdown_mean=0.0519625, mean_drawdown=0.0167149, sharpe_uplift=0.323657
hit rate (positive yr): 92.4%
BENCHMARK_JSON {"alpha": 0.017837, "ann_vol": 0.049943, "ann_yield": 0.044349, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.4038, "cvar95": -0.018242, "family": "portfolio", "hit_rate": 0.924, "index": 83, "max_drawdown": -0.051963, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.888, "sharpe_uplift": 0.3237, "slug": "portfolio-83-constant-proportion-portfolio-insurance", "sortino": 1.578, "title": "Constant-Proportion Portfolio Insurance (CPPI)", "x_active_share": 0.447259, "x_annual_turnover": 2.541408, "x_avg_exposure": 0.557689, "x_expected_return": 0.031165, "x_max_drawdown_mean": 0.051963, "x_mean_drawdown": 0.016715, "x_sharpe_uplift": 0.323657}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       4.43%     4.99%    0.888
    11       4.44%     4.98%    0.891
    23       4.42%     5.00%    0.883
    41       4.34%     5.00%    0.868
    97       4.51%     4.99%    0.903
mean +/- sd      : 4.43% +/- 0.06%   Sharpe 0.887 +/- 0.013

[sensitivity] multiplier sweep (n_paths=2000)
    multiplier   ann yield   ann vol   Sharpe
             1       1.53%     1.75%    0.872
             2       2.99%     3.42%    0.874
             3       4.38%     5.01%    0.874
             5       6.90%     7.93%    0.870
             8       7.63%     8.74%    0.872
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
4.43% with a Sharpe ratio of 0.89, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.32 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`multiplier`) to show how the yield/risk trade-off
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

The floor guarantee holds only for the *running peak* with continuous rebalancing; with monthly rebalancing a loss beyond 1/m in one month breaches it, so the sweep over the multiplier doubles as a lesson in gap risk.  CPPI's convexity makes it a *momentum* rule in disguise - it sells after losses - which costs Sharpe ratio when returns mean-revert, as the sweep shows.  Extensions: a time-varying multiplier tied to volatility (ratchet CPPI), a floor that only ratchets up, and a risky leg with the Hamilton filter of model 74.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
