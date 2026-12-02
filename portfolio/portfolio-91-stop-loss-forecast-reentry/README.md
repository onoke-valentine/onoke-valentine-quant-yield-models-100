# Stop-Loss Rule with Forecast-Based Re-Entry

**Model 91 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

A signal-driven book protected by a stop-loss: when the strategy's drawdown from its running peak reaches the stop level it moves entirely to cash, and it re-enters only once the drawdown is back below the level and the forecast score of the risky book (the signal projected on the book it would hold) has turned positive.  In a world where expected-return deviations are persistent, a loss on the book is itself evidence that the assets held are in a bad state, so stopping out has forecast value - unlike the drawdown rule of model 82, which only scales exposure.  The price is transaction costs at both ends and the possibility of missing the rebound.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With $W_t$ the strategy wealth, $P_t = \max_{s \le t} W_s$ and $D_t = 1 - W_t / P_t$, the stop state $\sigma_t \in \{0, 1\}$ follows

$$ \sigma_t = \begin{cases} 1 & \text{if } D_t \ge s \quad \text{(stop out)}, \\
0 & \text{if } \sigma_{t-1} = 1,\; D_t < s \text{ and } g_t > 0 \quad \text{(re-enter)}, \\
\sigma_{t-1} & \text{otherwise}, \end{cases} $$

where $g_t = \sum_k s_{t,k} \hat w_{t,k}$ is the signal projected on the risky book $\hat w_t$ the model would hold.  The exposure is "
"$e_t = 1 - \sigma_t$ and the book $w_t = e_t \hat w_t$ with the balance in cash; turnover costs $c \, \|w_t - w_{t-1}\|_1 / 2$ are paid "
"on the stop-out and on the re-entry.  A stop-loss is *not* a free option: it realises the loss $s$ and then holds cash, so it only "
"adds value if returns are negatively persistent at the stop horizon - here through the AR(1) drift, which makes a drawdown informative about the drift of the held assets."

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
| `cost_bps` | `5.0` | Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book). |
| `stop_level` | `0.08` | Drawdown of the strategy from its running peak that triggers the stop-out (fraction of the peak). |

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
Stop-Loss Rule with Forecast-Based Re-Entry  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.59%    +7.25%    0.772    1.325     -3.50%     -7.64%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.208   yield -0.71 bps   vol -3.92 bps
vs benchmark          : alpha +2.21% p.a.   beta 0.510
model diagnostics     : active_share=0.392021, benchmark_max_drawdown_mean=0.134233, expected_return=0.0395395, fraction_invested=0.710736, max_drawdown_mean=0.0763926, mean_drawdown=0.0377287, sharpe_uplift=0.207707
hit rate (positive yr): 72.3%
BENCHMARK_JSON {"alpha": 0.022089, "ann_vol": 0.07246, "ann_yield": 0.055942, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.5104, "cvar95": -0.035047, "family": "portfolio", "hit_rate": 0.723, "index": 91, "max_drawdown": -0.076393, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.772, "sharpe_uplift": 0.2077, "slug": "portfolio-91-stop-loss-forecast-reentry", "sortino": 1.325, "title": "Stop-Loss Rule with Forecast-Based Re-Entry", "x_active_share": 0.392021, "x_benchmark_max_drawdown_mean": 0.134233, "x_expected_return": 0.039539, "x_fraction_invested": 0.710736, "x_max_drawdown_mean": 0.076393, "x_mean_drawdown": 0.037729, "x_sharpe_uplift": 0.207707}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       5.59%     7.25%    0.772
    11       5.63%     7.26%    0.776
    23       5.57%     7.27%    0.766
    41       5.50%     7.29%    0.755
    97       5.79%     7.30%    0.793
mean +/- sd      : 5.62% +/- 0.11%   Sharpe 0.772 +/- 0.014

[sensitivity] stop_level sweep (n_paths=2000)
    stop_level   ann yield   ann vol   Sharpe
          0.04       2.48%     4.73%    0.524
          0.06       4.22%     6.22%    0.678
          0.08       5.61%     7.30%    0.769
          0.12       7.10%     8.42%    0.843
           0.2       7.79%     8.93%    0.872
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
5.59% with a Sharpe ratio of 0.77, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.21 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`stop_level`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `9` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

Stop-losses are the most popular and most misunderstood risk rule: with independent returns they only add cost, because the stop realises a loss that the subsequent recovery would otherwise have repaired.  They earn their keep when losses are informative about the near future - momentum crashes, regime persistence, or, as here, a persistent deviation in expected returns.  The forecast-based re-entry is what separates this rule from a trailing stop that re-enters on a calendar schedule.  The sweep over the stop level shows the trade-off between the protection and the cost of being stopped out too often.  Extensions: a trailing stop on the benchmark rather than the strategy, a partial stop (half to cash), and a re-entry smoothed over several periods.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
