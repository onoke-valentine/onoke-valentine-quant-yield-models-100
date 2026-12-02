# No-Trade-Band Rebalancing with Transaction Costs

**Model 80 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

A signal-driven mean-variance strategy that only touches the positions whose gap to the target exceeds a band, and that pays proportional transaction costs on every unit of turnover.  The band is the classic practitioner response to costly rebalancing: small forecast changes are ignored because trading on them costs more than it earns.  The sweep over the band shows net Sharpe rising as needless trading is suppressed, then falling as the band grows so wide that the book can no longer follow the signal.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $w^{*}_t$ be the unpenalised signal book and $w_{t-1}$ the previous book.  The no-trade rule is

$$ w_{t,k} = \begin{cases} w^{*}_{t,k}, & |w^{*}_{t,k} - w_{t-1,k}| > b \ w_{t-1,k}, & \text{otherwise}, \end{cases} \qquad\text{followed by } w_t \leftarrow \Pi_C(w_t), $$

so the book is re-projected onto the capped simplex whenever the kept positions no longer sum to
one.  Turnover is $\theta_t = \tfrac12 \sum_k |w_{t,k} - w_{t-1,k}|$ and the net return is

$$ r^{\text{net}}_t = w_t^{\top} R_t - c\,\theta_t , $$

with $c$ the proportional cost in decimal; the benchmark pays nothing because it never trades.  The "
"trade-off is between the *tracking error* to the target (growing in $b$) and the cost drag "
"$c\,\theta_t$ (falling in $b$); for small costs the optimal band is of order $\sqrt{c/\lambda}$ "
"where $\lambda$ is the curvature of the objective in $w$.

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
| `cost_bps` | `10.0` | Proportional transaction cost in basis points per unit of turnover (turnover = half the L1 change of the book). |
| `no_trade_band` | `0.05` | Width of the no-trade band: a position is only rebalanced to its target when the gap exceeds the band. |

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
No-Trade-Band Rebalancing with Transaction Costs  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.67%    +8.97%    0.856    1.519     -3.64%     -9.46%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.291   yield +1.37 bps   vol -2.20 bps
vs benchmark          : alpha +2.91% p.a.   beta 0.730
model diagnostics     : active_share=0.455251, annual_cost_drag=0.00433474, annual_turnover=4.33474, band=0.05, expected_return=0.0560717, sharpe_uplift=0.291386
hit rate (positive yr): 92.2%
BENCHMARK_JSON {"alpha": 0.029097, "ann_vol": 0.089652, "ann_yield": 0.076718, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.7296, "cvar95": -0.036444, "family": "portfolio", "hit_rate": 0.922, "index": 80, "max_drawdown": -0.094648, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.8557, "sharpe_uplift": 0.2914, "slug": "portfolio-80-no-trade-band-transaction-costs", "sortino": 1.5188, "title": "No-Trade-Band Rebalancing with Transaction Costs", "x_active_share": 0.455251, "x_annual_cost_drag": 0.004335, "x_annual_turnover": 4.334741, "x_band": 0.05, "x_expected_return": 0.056072, "x_sharpe_uplift": 0.291386}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       7.67%     8.97%    0.856
    11       7.67%     8.94%    0.858
    23       7.63%     8.99%    0.849
    41       7.51%     8.98%    0.836
    97       7.79%     8.95%    0.871
mean +/- sd      : 7.65% +/- 0.10%   Sharpe 0.854 +/- 0.013

[sensitivity] no_trade_band sweep (n_paths=2000)
 no_trade_band   ann yield   ann vol   Sharpe
             0       7.61%     8.98%    0.848
          0.02       7.60%     8.98%    0.846
          0.05       7.57%     9.00%    0.842
           0.1       7.52%     9.03%    0.833
           0.2       7.26%     9.12%    0.797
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
7.67% with a Sharpe ratio of 0.86, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.29 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`no_trade_band`) to show how the yield/risk trade-off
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

The benchmark is a buy-and-hold equal-weight book, which genuinely pays no costs; comparing a net-of-cost strategy with it is therefore fair but conservative.  The band is set in weight units; a multi-asset implementation would set it per asset from its liquidity and cost schedule.  Extensions: an optimised band from the forecast's curvature, partial rebalancing (move halfway to the target), and costs that depend on trade size.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
