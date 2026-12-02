# Rebalancing-Bands Portfolio

**Model 91 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Executes the mean-variance target through a no-trade band:
weights are held while they drift within the band around the target and
reset only when a position breaches it, paying proportional transaction costs
on every reset.  Bands are the practical answer to continuous
rebalancing's cost drag, and the path-wise simulation charges every trade —
the reported yield is net of costs.  Benchmarked against the equal-weighted
naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Dynamics.**  With target weights $\mathbf{w}^{\ast}$, current weights
$\mathbf{c}_t$ and band half-width $b$, each period the book earns
$r_t = \mathbf{c}_t^{\top}\mathbf{R}_t$, then drifts with the asset returns,

$$
\mathbf{c}_t^{+} \;=\;
\frac{\mathbf{c}_t \circ (\mathbf{1} + \mathbf{R}_t)}{1 + r_t},
$$

and trades back to target only if the largest absolute deviation breaches
the band:

$$
\max_k \big|c^{+}_{t,k} - w^{\ast}_k\big| > b
\quad\Longrightarrow\quad
\mathbf{c}_{t+1} = \mathbf{w}^{\ast},\qquad
r_t \;\mapsto\; r_t - \kappa\,\big\|\mathbf{c}^{+}_t - \mathbf{w}^{\ast}\big\|_1,
$$

with $\kappa$ the proportional cost per unit of turnover; otherwise
$\mathbf{c}_{t+1} = \mathbf{c}^{+}_t$ and no cost is paid.

**Trade-off.**  A wide band keeps trading costs near zero but lets the book
drift away from the optimum; a zero band reproduces monthly rebalancing to
target with its full cost drag.  The sensitivity sweep over $b$ traces the
net-of-cost yield curve between the two extremes.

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
| `risk_aversion` | `4.0` | Mean-variance risk aversion of the target book. |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `band` | `0.05` | No-trade band half-width around the target weights. |
| `rebalance_cost` | `0.002` | Proportional cost per unit of turnover on each reset. |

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
Rebalancing-Bands Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.36%   +11.89%    0.619    1.029     -3.99%    -16.71%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.061   yield +1.11 bps   vol +0.69 bps
vs benchmark          : alpha +1.08% p.a.   beta 1.005
model diagnostics     : trades_per_path=1.8091, turnover_total=0.218021
hit rate (positive yr): 90.4%
BENCHMARK_JSON {"alpha": 0.010751, "ann_vol": 0.118861, "ann_yield": 0.073561, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 1.0045, "cvar95": -0.039922, "family": "portfolio", "hit_rate": 0.9038, "index": 91, "max_drawdown": -0.167053, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6189, "sharpe_uplift": 0.0612, "slug": "portfolio-91-rebalancing-bands", "sortino": 1.0294, "title": "Rebalancing-Bands Portfolio", "x_trades_per_path": 1.8091, "x_turnover_total": 0.218021}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.31%    11.88%    0.616
    11       7.21%    11.89%    0.607
    23       7.27%    11.88%    0.612
    41       7.15%    11.89%    0.601
    97       7.38%    11.88%    0.621
mean +/- sd      : 7.26% +/- 0.09%   Sharpe 0.611 +/- 0.008

[sensitivity] band sweep (n_paths=4000)
          band   ann yield   ann vol   Sharpe
          0.02       7.28%    11.82%    0.616
          0.05       7.31%    11.88%    0.616
           0.1       7.38%    12.03%    0.614
           0.2       7.42%    12.12%    0.612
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
7.36% with a Sharpe ratio of 0.62, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.06 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`band`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `6` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
