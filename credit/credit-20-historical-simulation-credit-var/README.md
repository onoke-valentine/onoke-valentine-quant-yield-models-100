# Age-Weighted Historical-Simulation Credit VaR

**Model 20 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Replaces the Monte-Carlo copula with a historical simulation: a fixed panel
of realised credit scenarios (spread moves, migrations and defaults) is
re-weighted with exponentially decaying age weights so that recent stress
matters more, and the portfolio is chosen to maximise the weighted expected
return subject to a limit on the historical 95% expected shortfall.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Age-weighted historical scenarios.** With scenario dates $t_1 < \dots < t_N$
and decay factor $\lambda \in (0,1)$ the weight of scenario $i$ is

$$
\omega_i = \frac{\lambda^{\,N-i}}{\sum_{j}\lambda^{\,N-j}},
\qquad
\hat\mu_k = \sum_i \omega_i\, r_{k,i},
$$

so the estimator is the exponentially weighted mean of the historical period
returns — the same recursion as an EWMA volatility forecast, applied to the
whole panel.

**Weighted expected shortfall.** The weighted $\alpha$-quantile $q_\alpha$ solves
$\sum_i \omega_i \mathbf 1\{r_{p,i} \le q_\alpha\} \ge \alpha$ and the expected
shortfall of the portfolio $r_{p,i} = \mathbf w^\top\mathbf r_i$ is

$$
\mathrm{ES}_\alpha(\mathbf w) = \frac{\sum_i \omega_i\, r_{p,i}\,\mathbf 1\{r_{p,i} \le q_\alpha\}}
{\sum_i \omega_i\,\mathbf 1\{r_{p,i} \le q_\alpha\}} .
$$

**Allocation.** Weights solve

$$
\max_{\mathbf w}\ \hat{\boldsymbol\mu}^{\top}\mathbf w
\quad\text{s.t.}\quad
\mathrm{ES}_{95}(\mathbf w) \ge -L,\;\; \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

i.e. yield is maximised subject to a hard limit $L$ on the weighted historical
expected shortfall. The reported benchmark statistics are computed by
re-sampling the historical panel with the age weights.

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
| `spreads` | `(11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)` | Annual credit spread of each obligor, in percent (11.0 = 11%). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `decay` | `0.97` | Exponential age-decay factor of the historical scenarios. |
| `scenario_spread_vol` | `0.55` | Annual volatility of the historical spread moves. |
| `scenario_drift` | `0.1` | Annual drift of the historical spread moves. |
| `es_limit` | `0.06` | Maximum weighted 95% expected shortfall of a one-year loss, as a fraction. |
| `es_alpha` | `0.95` | Confidence level of the expected-shortfall constraint. |
| `shock_scale` | `0.05` | Duration used to translate a spread move into a bond return. |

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
Age-Weighted Historical-Simulation Credit VaR  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.97%    +0.91%    3.252    6.733     +2.06%     -0.72%
benchmark (equal wt)       +2.21%    +0.94%    2.341    5.749     +1.30%     -0.69%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.911   yield +0.75 bps   vol -0.03 bps
vs benchmark          : alpha +1.20% p.a.   beta 0.788
model diagnostics     : effective_scenarios=65.6667, historical_ES95=-0.0597016, weighted_yield=0.0292772
hit rate (positive yr): 100.0%
BENCHMARK_JSON {"alpha": 0.012002, "ann_vol": 0.009118, "ann_yield": 0.029651, "benchmark_ann_vol": 0.009448, "benchmark_ann_yield": 0.022119, "benchmark_cvar95": 0.01304, "benchmark_sharpe": 2.3411, "beta": 0.7882, "cvar95": 0.020621, "family": "credit", "hit_rate": 1.0, "index": 20, "max_drawdown": -0.007239, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 3.2519, "sharpe_uplift": 0.9108, "slug": "credit-20-historical-simulation-credit-var", "sortino": 6.7334, "title": "Age-Weighted Historical-Simulation Credit VaR", "x_effective_scenarios": 65.666665, "x_historical_ES95": -0.059702, "x_weighted_yield": 0.029277}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.97%     0.91%    3.255
    11       2.97%     0.91%    3.266
    23       2.97%     0.91%    3.264
    41       2.96%     0.91%    3.247
    97       2.98%     0.91%    3.287
mean +/- sd      : 2.97% +/- 0.01%   Sharpe 3.264 +/- 0.015

[sensitivity] decay sweep (n_paths=4000)
         decay   ann yield   ann vol   Sharpe
           0.9       6.18%     0.98%    6.332
          0.97       2.97%     0.91%    3.255
          0.99       1.42%     0.86%    1.650
             1       2.01%     1.11%    1.815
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
2.97% with a Sharpe ratio of 3.25, against
2.21% and 2.34 for the benchmark — a
risk-adjusted uplift of +0.91 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`decay`) to show how the yield/risk trade-off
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
