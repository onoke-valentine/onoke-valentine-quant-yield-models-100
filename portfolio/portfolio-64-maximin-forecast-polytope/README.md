# Maximin Allocation over a Forecast Polytope (Wald)

**Model 64 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Several plausible expected-return forecasts disagree.  Instead of betting on one of them, the Wald maximin book maximises the worst-case mean-variance value over the convex hull of the forecasts.  The least-favourable forecast depends on the book itself, so the problem is a genuine saddle-point programme; its solution is the most defensive book that still exploits the forecasts the candidates agree on, and it beats the equal-weighted benchmark on every candidate forecast.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $\mathcal{M} = \mathrm{conv}\{\mu^{(1)},\dots,\mu^{(m)}\}$ be the forecast polytope and
$V_\mu(w) = \mu^{\top}w - \tfrac{\gamma}{2} w^{\top}\Sigma w$.  The maximin problem is

$$ \max_{w \in \mathcal{W}}\; \min_{\mu \in \mathcal{M}}\; V_\mu(w) . $$

$V_\mu(w)$ is linear in $\mu$, so the inner minimum is attained at a vertex $\mu^{(j(w))}$; the
function $w \mapsto \min_j V_j(w)$ is concave (a minimum of concave quadratics), hence the
epigraph programme

$$ \min_{w,t}\; t \quad\text{s.t.}\quad t - V_j(w) \le 0\ \ \forall j,\qquad \mathbf{1}^{\top}w = 1,\quad 0 \le w \le c $$

is convex and is solved with SLSQP.  By minimax theory the maximin value equals the minimax
value $\min_{\lambda \in \Delta_m} \max_{w} V_{\bar\mu(\lambda)}(w)$ over the worst-case
mixture of forecasts, so the robust book is the mean-variance book for the least-favourable
*blend* of the candidates.  The sweep over the forecast spread shows the book rotating towards
the minimum-variance corner as disagreement grows.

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
| `n_forecasts` | `6` | Number of candidate expected-return vectors (vertices of the forecast polytope). |
| `forecast_spread` | `0.03` | Cross-sectional dispersion of the candidate forecasts around the long-run means (annual, decimal). |
| `forecast_seed` | `3` | Seed of the candidate-forecast draw. |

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
Maximin Allocation over a Forecast Polytope (Wald)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.22%    +7.59%    0.688    1.163     -1.89%    -10.57%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.131   yield -1.02 bps   vol -3.61 bps
vs benchmark          : alpha +1.12% p.a.   beta 0.640
model diagnostics     : active_share=0.930276, effective_n=3.76509, expected_return=0.0529713, mean_value=0.0323885, portfolio_vol=0.0762167, sharpe_uplift=0.130579, value_spread=0.0165864, worst_case_value=0.0218763
hit rate (positive yr): 93.1%
BENCHMARK_JSON {"alpha": 0.011227, "ann_vol": 0.075867, "ann_yield": 0.052219, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.6399, "cvar95": -0.018897, "family": "portfolio", "hit_rate": 0.931, "index": 64, "max_drawdown": -0.105688, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6883, "sharpe_uplift": 0.1306, "slug": "portfolio-64-maximin-forecast-polytope", "sortino": 1.1625, "title": "Maximin Allocation over a Forecast Polytope (Wald)", "x_active_share": 0.930276, "x_effective_n": 3.765093, "x_expected_return": 0.052971, "x_mean_value": 0.032389, "x_portfolio_vol": 0.076217, "x_sharpe_uplift": 0.130579, "x_value_spread": 0.016586, "x_worst_case_value": 0.021876}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.20%     7.59%    0.685
    11       5.13%     7.58%    0.676
    23       5.15%     7.59%    0.678
    41       5.11%     7.59%    0.673
    97       5.25%     7.59%    0.691
mean +/- sd      : 5.17% +/- 0.06%   Sharpe 0.681 +/- 0.008

[sensitivity] forecast_spread sweep (n_paths=4000)
forecast_spread   ann yield   ann vol   Sharpe
             0       5.06%     6.87%    0.737
         0.015       5.16%     7.46%    0.691
          0.03       5.20%     7.59%    0.685
          0.06       5.30%     8.50%    0.623
          0.12       5.64%     9.83%    0.574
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
5.22% with a Sharpe ratio of 0.69, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.13 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`forecast_spread`) to show how the yield/risk trade-off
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

The maximin criterion is conservative - it ignores how likely each forecast is - and that is the point: it is the right rule when the decision-maker cannot or will not put probabilities on the candidates.  The duality with the minimax mixture of forecasts gives the solution a readable interpretation (mean-variance on the least-favourable blend).  Extensions: regret instead of value, a Bayesian prior that interpolates between maximin and expectation, and polytopes that also contain covariance forecasts.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
