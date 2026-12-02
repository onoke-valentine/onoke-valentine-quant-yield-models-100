# Stop-Loss Drawdown-Control Overlay

**Model 85 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Wraps the mean-variance book in a stop-loss rule that acts on
realised path drawdowns: whenever a scenario's wealth falls more than the
stop threshold below its running peak, the book exits to the cash-like asset
for a cooldown window and then re-enters.  The overlay truncates the deepest
loss paths at the cost of whipsaw, and its path-wise risk-adjusted yield is
benchmarked against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**State variable.**  For each simulated path, track wealth $V_t$, running
peak $M_t = \max_{s \le t} V_s$ and drawdown
$\mathrm{dd}_t = V_t / M_t - 1$.

**Rule.**  The path is *in market* from period $t$ whenever
$t \ge \tau_t^{\mathrm{out}}$ (initially 0).  While in market the book earns
the mean-variance return $\mathbf{w}_{\mathrm{MV}}^{\top}\mathbf{R}_t$; if
the drawdown breaches the stop,

$$
\mathrm{dd}_t \;<\; -s
\quad\Longrightarrow\quad
\tau^{\mathrm{out}} \;=\; t + c + 1,
$$

the path parks in cash for the $c$-period cooldown and then re-enters.
Period returns are therefore

$$
r_t \;=\;
\begin{cases}
\mathbf{w}_{\mathrm{MV}}^{\top}\mathbf{R}_t, & \text{in market},\\[2pt]
R_{t,\mathrm{cash}}, & \text{in cooldown},
\end{cases}
\qquad V_t = V_{t-1}(1 + r_t).
$$

**Trade-off.**  A tight stop truncates left-tail paths but converts
recoverable dips into realised losses (whipsaw); a loose stop behaves like
the underlying book.  The sensitivity sweep over $s$ exhibits exactly that
trade-off in yield, volatility and Sharpe ratio.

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
| `risk_aversion` | `4.0` | Mean-variance risk aversion of the underlying book. |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `stop_loss` | `0.1` | Drawdown below the running peak that triggers the exit. |
| `cooldown` | `6` | Periods spent in cash after a stop is triggered. |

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
Stop-Loss Drawdown-Control Overlay  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.98%   +10.13%    0.590    0.971     -3.31%    -14.33%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.032   yield -0.27 bps   vol -1.07 bps
vs benchmark          : alpha +1.29% p.a.   beta 0.746
model diagnostics     : time_in_market=0.706428
hit rate (positive yr): 84.6%
BENCHMARK_JSON {"alpha": 0.012918, "ann_vol": 0.101327, "ann_yield": 0.059751, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.7462, "cvar95": -0.033116, "family": "portfolio", "hit_rate": 0.8463, "index": 85, "max_drawdown": -0.143343, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5897, "sharpe_uplift": 0.032, "slug": "portfolio-85-stop-loss-drawdown-control", "sortino": 0.9708, "title": "Stop-Loss Drawdown-Control Overlay", "x_time_in_market": 0.706428}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.94%    10.12%    0.587
    11       5.84%    10.12%    0.577
    23       6.00%    10.13%    0.592
    41       5.79%    10.12%    0.572
    97       6.00%    10.13%    0.592
mean +/- sd      : 5.91% +/- 0.09%   Sharpe 0.584 +/- 0.009

[sensitivity] stop_loss sweep (n_paths=4000)
     stop_loss   ann yield   ann vol   Sharpe
          0.05       4.86%     8.68%    0.560
          0.08       5.54%     9.62%    0.576
           0.1       5.94%    10.12%    0.587
          0.15       6.69%    11.01%    0.608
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
5.98% with a Sharpe ratio of 0.59, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.03 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`stop_loss`) to show how the yield/risk trade-off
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
